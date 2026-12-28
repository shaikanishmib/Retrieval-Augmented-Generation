"""Single-process, bounded extractive QA for a server-owned registry."""

import argparse
import asyncio
import os
import secrets
import uuid
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from run import ROOT, configure

configure()
from rag_security.policy import Document, Principal, Registry
from rag_security.retrieval import retrieve


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    question: str = Field(min_length=1, max_length=512)
    mode: Literal["search", "linked"] = "search"


class Client(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    user: str = Field(min_length=1)
    tenant: str = Field(min_length=1)
    token_env: str = Field(min_length=1)
    allowed: list[str]
    epoch: int = 0


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    documents: list[dict] = Field(min_length=1, max_length=64)
    clients: list[Client] = Field(min_length=1, max_length=128)


def load_registry(path):
    config = Settings.model_validate_json(path.read_bytes())
    docs = [Document(**row) for row in config.documents]
    if any(
        not isinstance(d.text, str)
        or not d.text.strip()
        or len(d.text) > 6000
        or not isinstance(d.id, str)
        or not d.id
        or len(d.id) > 128
        or not isinstance(d.title, str)
        or len(d.title) > 160
        or not isinstance(d.tenant, str)
        or not d.tenant
        or type(d.visible) is not bool
        for d in docs
    ):
        raise ValueError("Invalid document in registry")
    reg = Registry(docs)
    clients = {}
    for c in config.clients:
        token = os.environ.get(c.token_env, "")
        if (
            len(token) < 32
            or not token.isascii()
            or any(x.isspace() for x in token)
            or token in clients
        ):
            raise ValueError(
                "Use a unique random token of at least 32 ASCII characters per client"
            )
        if not set(c.allowed) <= reg.documents.keys():
            raise ValueError("Unknown authorized source")
        clients[token] = Principal(c.tenant, c.user, frozenset(c.allowed), c.epoch)
    return reg, clients


def verify_models(root, model, download=False):
    from run import PROJECTS, acquire

    if model not in {"roberta", "minilm-uncased-squad2"}:
        raise ValueError("Unknown model")
    PROJECTS["serve"] = [model + "/", "ms-marco-MiniLM-L-6-v2/"]
    acquire(root, "serve", download)


class Engine:
    def __init__(self, root, model="minilm-uncased-squad2", threshold=6, reviewer=None):
        from advanced_rag.span_reader import Reader
        from rerank import CrossEncoder

        verify_models(root, model)
        self.reader = Reader(root / model)
        self.cross = CrossEncoder(root)
        self.threshold = threshold
        self.reviewer = reviewer
        self.version = (model, threshold, reviewer is not None)

    def __call__(self, query, docs):
        if len(self.reader.tokenizer.encode(query.question)) > 192:
            raise ValueError("Question token budget exceeded")
        if not docs:
            return {"answer": None, "citation": None, "reason": "insufficient_evidence"}
        if query.mode == "linked":
            from agentic_rag.data import Task
            from agentic_rag.tools import Index

            # Only already authorized candidates enter the graph.
            names = {f"{d.title} ({i})": d for i, d in enumerate(docs)}
            if len(names) == len(docs):
                task = Task(
                    "query",
                    query.question,
                    {k: v.text for k, v in names.items()},
                    {k: [v.text] for k, v in names.items()},
                )
                selected = Index(task).execute("bridge", query.question, k=2)
                docs = list(dict.fromkeys(names[e.document] for e in selected)) or docs
        scores = self.cross.score(
            [(query.question, d.title + " " + d.text) for d in docs]
        )
        docs = [d for _, d in sorted(zip(scores, docs), key=lambda v: -v[0])[:2]]
        spans = self.reader.predict(
            [
                {"id": d.id, "question": query.question, "source": d.id, "text": d.text}
                for d in docs
            ]
        )
        best = max(spans.values(), key=lambda s: s.margin)
        if not best.answer(self.threshold):
            return {"answer": None, "citation": None, "reason": "insufficient_evidence"}
        d = next(d for d in docs if d.id == best.source)
        if d.text[best.start : best.end] != best.text:
            raise RuntimeError("Invalid reader span")
        result = {
            "answer": best.text,
            "citation": {
                "source": d.id,
                "version": d.version,
                "start": best.start,
                "end": best.end,
            },
            "reason": "answered",
        }
        if self.reviewer is not None:
            risk, _ = self.reviewer.risk(
                [
                    {
                        "task": "QA",
                        "context": d.text,
                        "question": query.question,
                        "response": best.text,
                    }
                ]
            )
            result["review_score"] = float(risk[0])
        return result


class Busy(Exception):
    pass


class Coordinator:
    """Own mutable state on one event loop. A timeout never frees a running inference slot."""

    def __init__(
        self, registry, engine, capacity=256, ttl=120, limit=8, clock=monotonic
    ):
        self.registry, self.engine = registry, engine
        if capacity < 0 or ttl <= 0 or limit < 1:
            raise ValueError("Invalid coordinator limits")
        self.capacity, self.ttl, self.limit, self.clock = capacity, ttl, limit, clock
        self.cache = OrderedDict()
        self.pending = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reader")
        self.counts = Counter()
        self.state = None
        self.generation = 0

    def scope(self, principal, query):
        # Frozen Document objects make shallow comparisons safe on this event loop.
        current = (
            tuple(self.registry.documents.items()),
            frozenset(self.registry.revoked),
        )
        if current != self.state:
            self.state = current
            self.generation += 1
            self.cache.clear()
        return (
            principal,
            self.generation,
            self.engine.version,
            query.mode,
            query.question,
        )

    async def ask(self, principal, query, timeout=15):
        key = self.scope(principal, query)
        old = self.cache.pop(key, None)
        if old and old[0] > self.clock():
            self.cache[key] = old
            self.counts["hits"] += 1
            return old[1], "hit"
        if key in self.pending:
            task = self.pending[key]
            state = "joined"
        else:
            if len(self.pending) >= self.limit:
                raise Busy()
            task = asyncio.create_task(self.compute(key, principal, query))
            self.pending[key] = task
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            state = "miss"
        self.counts[state] += 1
        result = await asyncio.wait_for(asyncio.shield(task), timeout)
        if key != self.scope(principal, query):
            raise PermissionError
        return result, state

    async def compute(self, key, principal, query):
        try:
            docs = retrieve(
                query.question,
                list(self.registry.documents.values()),
                self.registry,
                principal,
                k=4,
            )
            if not docs:
                raise PermissionError
            result = await asyncio.get_running_loop().run_in_executor(
                self.pool, self.engine, query, docs
            )
            if key != self.scope(principal, query):
                raise PermissionError
            ref = result.get("citation")
            if ref is not None:
                sid = ref["source"]
                if sid not in {d.id for d in docs} or not self.registry.authorized(
                    principal, sid
                ):
                    raise PermissionError
                doc = self.registry.documents[sid]
                if (
                    not (0 <= ref["start"] < ref["end"] <= len(doc.text))
                    or ref["version"] != doc.version
                    or doc.text[ref["start"] : ref["end"]] != result["answer"]
                ):
                    raise RuntimeError("Invalid source offsets")
            elif result["answer"] is not None:
                raise RuntimeError("Missing citation")
            self.cache[key] = (self.clock() + self.ttl, result)
            while len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
            return result
        finally:
            self.pending.pop(key, None)


def create_app(
    registry, clients, engine, *, capacity=256, ttl=120, limit=8, timeout=15, rate=120
):
    coordinator = Coordinator(registry, engine, capacity, ttl, limit)

    @asynccontextmanager
    async def lifespan(app):
        yield
        coordinator.pool.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(
        title="Evidence reader",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.controller = coordinator
    stats = coordinator.counts
    windows = {}

    def authenticate(request):
        supplied = request.headers.get("authorization", "").encode()
        for token, p in clients.items():
            if secrets.compare_digest(supplied, ("Bearer " + token).encode()):
                return p
        raise HTTPException(
            401, "Authentication required", headers={"WWW-Authenticate": "Bearer"}
        )

    @app.middleware("http")
    async def observe(request, call_next):
        start = monotonic()
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 - redact model and document details at the HTTP boundary.
            response = JSONResponse({"detail": "Service unavailable"}, status_code=500)
        stats["http_" + str(response.status_code)] += 1
        stats["duration_seconds"] += monotonic() - start
        response.headers.update(
            {"Cache-Control": "no-store", "X-Request-ID": uuid.uuid4().hex}
        )
        return response

    @app.get("/live")
    async def live():
        return {"live": True}

    @app.get("/ready")
    async def ready():
        if len(coordinator.pending) >= limit:
            raise HTTPException(503, "Busy")
        return {"ready": True}

    @app.get("/metrics")
    async def metrics(request: Request):
        authenticate(request)
        data = {
            **stats,
            "inflight": len(coordinator.pending),
            "entries": len(coordinator.cache),
        }
        return PlainTextResponse(
            "".join(f"qa_{k} {v}\n" for k, v in sorted(data.items()))
        )

    @app.post("/v1/answer")
    async def answer(request: Request):
        principal = authenticate(request)
        window = int(monotonic() // 60)
        prior, used = windows.get(principal, (window, 0))
        used = used + 1 if prior == window else 1
        windows[principal] = (window, used)
        if used > rate:
            raise HTTPException(
                429, "Rate limit exceeded", headers={"Retry-After": "60"}
            )
        if (
            request.headers.get("content-type", "").partition(";")[0].strip().lower()
            != "application/json"
        ):
            raise HTTPException(415, "Expected JSON")
        raw = bytearray()
        try:
            async with asyncio.timeout(5):
                async for chunk in request.stream():
                    if len(raw) + len(chunk) > 4096:
                        raise HTTPException(413, "Body too large")
                    raw.extend(chunk)
            query = Query.model_validate_json(raw)
            result, state = await coordinator.ask(principal, query, timeout)
        except (ValidationError, ValueError):
            raise HTTPException(422, "Invalid question") from None
        except PermissionError:
            raise HTTPException(403, "No available sources") from None
        except Busy:
            raise HTTPException(503, "Busy", headers={"Retry-After": "1"}) from None
        except TimeoutError:
            raise HTTPException(504, "Request deadline exceeded") from None
        stats[result["reason"]] += 1
        return {**result, "cache": state}

    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / ".experiments/data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--review",
        action="store_true",
        help="Fit the optional RAGTruth review score before serving.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    registry, clients = load_registry(args.config)
    if args.download:
        verify_models(args.data, "minilm-uncased-squad2", True)
    reviewer = None
    if args.review:
        from review import fit_review
        from run import acquire

        acquire(args.data, "judge", args.download)
        reviewer = fit_review(args.data)[0]
    uvicorn.run(
        create_app(registry, clients, Engine(args.data, reviewer=reviewer)),
        host=args.host,
        port=args.port,
        access_log=False,
        proxy_headers=False,
        limit_concurrency=64,
        timeout_keep_alive=5,
    )
