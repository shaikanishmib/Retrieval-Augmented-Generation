"""Run real HTTP requests on loopback with a throwaway credential and an in-memory corpus."""

import asyncio
import secrets
import socket
from collections import Counter
from time import perf_counter

import httpx
import numpy as np
import uvicorn
from advanced_rag.span_reader import answer_scores, squad
from service import Document, Engine, Principal, Registry, create_app


async def run_load(root):
    rows = []
    documents = {}
    for r in squad(root)[1]:
        if r["source"] not in documents:
            rows.append(r)
            documents[r["source"]] = Document(
                r["source"], r["text"], title=r["group"].replace("_", " ")
            )
        if len(rows) == 64:
            break
    registry = Registry(list(documents.values()))
    key = secrets.token_urlsafe(32)
    user = Principal("study", "reader", frozenset(documents))
    from review import fit_review

    engine = Engine(root, reviewer=fit_review(root)[0])
    app = create_app(registry, {key: user}, engine, ttl=600, limit=8, rate=2000)
    config = uvicorn.Config(
        app,
        log_level="error",
        access_log=False,
        proxy_headers=False,
        loop="asyncio",
        http="h11",
    )
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        running = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(30):
                while not server.started:
                    if running.done():
                        raise RuntimeError("Server did not start")
                    await asyncio.sleep(0.01)
            url = "http://127.0.0.1:" + str(sock.getsockname()[1])
            async with httpx.AsyncClient(
                base_url=url,
                trust_env=False,
                timeout=25,
                headers={"Authorization": "Bearer " + key},
            ) as client:
                if (await client.get("/ready")).status_code != 200:
                    raise RuntimeError("Not ready")

                async def phase(items, mode):
                    sem = asyncio.Semaphore(4)

                    async def one(r):
                        async with sem:
                            start = perf_counter()
                            response = await client.post(
                                "/v1/answer",
                                json={"question": r["question"], "mode": mode},
                            )
                            latency = perf_counter() - start
                            response.raise_for_status()
                            body = response.json()
                            cite = body["citation"]
                            if cite:
                                if not 0 <= body["review_score"] <= 1:
                                    raise ValueError("Review failed")
                                doc = documents[cite["source"]]
                                if (
                                    body["answer"]
                                    != doc.text[cite["start"] : cite["end"]]
                                ):
                                    raise ValueError("Invalid citation")
                            elif body["answer"] is not None:
                                raise ValueError("Missing citation")
                            em, f1 = answer_scores(
                                body["answer"] or "", r["references"]
                            )
                            return latency, body, em, f1

                    start = perf_counter()
                    res = await asyncio.gather(*map(one, items))
                    elapsed = perf_counter() - start
                    latency, bodies, em, f1 = zip(*res)
                    answerable = [i for i, r in enumerate(items) if r["references"]]
                    no = [i for i, r in enumerate(items) if not r["references"]]
                    summary = {
                        "n": len(res),
                        "concurrency": 4,
                        "requests_per_second": len(res) / elapsed,
                        "latency_ms": {
                            f"p{x}": float(np.percentile(latency, x) * 1000)
                            for x in [50, 95, 99]
                        },
                        "http_errors": 0,
                        "answered": sum(bool(b["answer"]) for b in bodies),
                        "reviewed": sum("review_score" in b for b in bodies),
                        "validated_spans": sum(bool(b["citation"]) for b in bodies),
                        "cache": dict(Counter(b["cache"] for b in bodies)),
                        "f1": np.mean(f1),
                        "em": np.mean(em),
                        "answerable": len(answerable),
                        "answerable_f1": np.mean([f1[i] for i in answerable]),
                        "correct_abstentions": sum(
                            bodies[i]["answer"] is None for i in no
                        ),
                        "annotated_source": sum(
                            (bodies[i]["citation"] or {}).get("source")
                            == items[i]["source"]
                            for i in answerable
                        ),
                    }
                    return summary, [(b["answer"], b["citation"]) for b in bodies]

                cold, first = await phase(rows, "search")
                warm, replayed = await phase(rows * 3, "search")
                if first * 3 != replayed:
                    raise ValueError("Cached outputs changed")
                app.state.controller.cache.clear()
                # Each four-question wave includes two old and two fresh requests.
                await phase(rows[:32], "search")
                mixture = [
                    r
                    for i in range(0, 32, 2)
                    for r in (rows[i], rows[32 + i], rows[i + 1], rows[33 + i])
                ]
                mixed, _ = await phase(mixture, "search")
                if mixed["cache"].get("hit") != 32:
                    raise ValueError("Unexpected reuse in the controlled mix")
                linked, _ = await phase(rows, "linked")
                if linked["cache"].get("hit"):
                    raise ValueError("Policy isolation failed")
                return {
                    "documents": len(documents),
                    "search": cold,
                    "repeat": warm,
                    "linked": linked,
                    "mixed": mixed,
                    "identical_replays": len(replayed),
                }
        finally:
            server.should_exit = True
            await running
