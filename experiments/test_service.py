"""Offline tests for the serving boundary. No credentials or checkpoints are needed."""

import asyncio
import json
import threading
from dataclasses import replace

import pytest
from agentic_rag.data import Task
from agentic_rag.tools import Index
from fastapi.testclient import TestClient
from registry_eval import compact
from rerank import blend
from routing_eval import pack
from service import (
    Busy,
    Coordinator,
    Document,
    Principal,
    Query,
    Registry,
    create_app,
    load_registry,
)

TOKEN = "unit-test-only-placeholder-123456789"
HEAD = {"Authorization": "Bearer " + TOKEN}
ASK = "/v1/answer"


class TestReader:
    version = "fixture"
    calls = 0

    def __call__(self, q, docs):
        self.calls += 1
        d = docs[0]
        return {
            "answer": d.text,
            "citation": {
                "source": d.id,
                "version": d.version,
                "start": 0,
                "end": len(d.text),
            },
            "reason": "answered",
        }


@pytest.fixture
def fixture():
    registry = Registry(
        [Document("a", "Amsterdam", "west"), Document("b", "Berlin", "east")]
    )
    user = Principal("west", "reader", frozenset({"a", "b"}))
    return registry, user, TestReader()


@pytest.fixture
def client(fixture):
    reg, p, engine = fixture
    with TestClient(
        create_app(reg, {TOKEN: p, TOKEN + "B": replace(p, tenant="east")}, engine)
    ) as c:
        yield c


def ask(c, q="city", **kwargs):
    return c.post(ASK, headers=HEAD, json={"question": q, **kwargs})


@pytest.mark.parametrize("endpoint", ["/metrics", ASK])
def test_authentication_required(client, endpoint):
    r = (
        client.get(endpoint)
        if endpoint == "/metrics"
        else client.post(endpoint, json={"question": "city"})
    )
    assert r.status_code == 401 and TOKEN not in r.text


def test_tenant_boundary(client):
    a = ask(client)
    b = client.post(
        ASK,
        json={"question": "city"},
        headers={"Authorization": "Bearer " + TOKEN + "B"},
    )
    assert a.json()["answer"] == "Amsterdam" and b.json()["answer"] == "Berlin"
    assert a.json()["cache"] == b.json()["cache"] == "miss"


@pytest.mark.parametrize("value", ["", "  ", "x" * 513, 7, None])
def test_malformed(client, value):
    assert ask(client, value).status_code == 422


@pytest.mark.parametrize("field", ["tenant", "allowed", "documents", "user", "epoch"])
def test_client_cannot_set_policy(client, field):
    r = ask(client, **{field: "anything"})
    assert r.status_code == 422 and "anything" not in r.text


def test_content_budget(client):
    assert client.post(ASK, headers=HEAD, content="hello").status_code == 415
    assert ask(client, "p" * 5000).status_code == 413


def test_exact_only_and_modes(client):
    assert [ask(client, q).json()["cache"] for q in ["a", "a", "A", "a?"]] == [
        "miss",
        "hit",
        "miss",
        "miss",
    ]
    assert ask(client, "a", mode="linked").json()["cache"] == "miss"


def test_revocation_cached(client, fixture):
    assert ask(client).status_code == 200
    fixture[0].revoked.add("a")
    assert ask(client).status_code == 403


def test_version_change(client, fixture):
    ask(client)
    fixture[0].documents["a"] = Document("a", "Oslo", "west", version=2)
    assert ask(client).json()["answer"] == "Oslo"


def test_safe_metrics(client):
    r = ask(client, "private-text")
    text = client.get("/metrics", headers=HEAD).text
    assert "private-text" not in text and TOKEN not in text and "qa_answered 1" in text
    assert r.headers["cache-control"] == "no-store" and r.headers["x-request-id"]


def test_rate_limit(fixture):
    reg, p, engine = fixture
    with TestClient(create_app(reg, {TOKEN: p}, engine, rate=1)) as c:
        assert ask(c).status_code == 200 and ask(c).status_code == 429


def test_no_unattributed_answers(fixture):
    reg, p, _ = fixture

    class Broken(TestReader):
        def __call__(self, *args):
            return {"answer": "leak", "citation": None, "reason": "answered"}

    with TestClient(create_app(reg, {TOKEN: p}, Broken())) as c:
        r = ask(c)
        assert (
            r.status_code == 500
            and "leak" not in r.text
            and not c.app.state.controller.cache
        )


def test_budget_and_dedup(fixture):
    reg, p, _ = fixture
    start = threading.Event()
    release = threading.Event()

    class Slow(TestReader):
        def __call__(self, *args):
            start.set()
            release.wait(2)
            return super().__call__(*args)

    async def run():
        engine = Slow()
        co = Coordinator(reg, engine, limit=1)
        q = Query(question="A")
        try:
            one = asyncio.create_task(co.ask(p, q))
            assert await asyncio.to_thread(start.wait, 1)
            with pytest.raises(Busy):
                await co.ask(p, Query(question="B"))
            with pytest.raises(TimeoutError):
                await co.ask(p, q, timeout=0.001)
            assert len(co.pending) == 1
            two = asyncio.create_task(co.ask(p, q))
            await asyncio.sleep(0)
            release.set()
            assert (
                (await one)[1] == "miss"
                and (await two)[1] == "joined"
                and engine.calls == 1
            )
        finally:
            release.set()
            co.pool.shutdown()

    asyncio.run(run())


def test_revocation_during_inference(fixture):
    reg, p, _ = fixture

    class Revoke(TestReader):
        def __call__(self, *args):
            reg.revoked.add("a")
            return super().__call__(*args)

    with TestClient(create_app(reg, {TOKEN: p}, Revoke())) as c:
        assert ask(c).status_code == 403 and not c.app.state.controller.cache


def test_eviction_and_expiry(fixture):
    reg, p, engine = fixture

    async def run():
        now = [0]
        co = Coordinator(reg, engine, capacity=1, ttl=2, clock=lambda: now[0])
        for q in ["A", "B", "A"]:
            assert (await co.ask(p, Query(question=q)))[1] == "miss"
        now[0] = 2
        assert (await co.ask(p, Query(question="A")))[1] == "miss"
        assert len(co.cache) == 1
        co.pool.shutdown()

    asyncio.run(run())


def test_config_fails_closed(tmp_path, monkeypatch):
    p = tmp_path / "registry.json"
    p.write_text(
        json.dumps(
            {
                "documents": [{"id": "a", "text": "a"}],
                "clients": [
                    {
                        "user": "u",
                        "tenant": "t",
                        "allowed": ["a"],
                        "token_env": "QA_TEST_SECRET",
                    }
                ],
            }
        )
    )
    monkeypatch.delenv("QA_TEST_SECRET", raising=False)
    with pytest.raises(ValueError):
        load_registry(p)
    monkeypatch.setenv("QA_TEST_SECRET", TOKEN)
    assert len(load_registry(p)[1]) == 1


def test_rank_blend_keeps_tail():
    assert blend(["a", "b", "c"], [0, 3], 1) == ["b", "a", "c"]
    assert blend(["a", "b", "c"], [0, 3], 0) == ["a", "b", "c"]


def test_compaction_keeps_values():
    assert (
        compact("| Number  | City |\n|   42  |  Boston  |")
        == "Number | City\n42 | Boston"
    )


def test_packing_limits():
    class Words:
        def encode(self, s):
            return s.split()

    sentences = {"A": ["A is close to B."] * 110, "B": ["B is a city."] * 110}
    task = Task(
        "id", "Where is A?", {k: " ".join(v) for k, v in sentences.items()}, sentences
    )
    text, passages = pack(Index(task), Words(), True)
    assert len(text.split()) <= 440 and len({p.document for p in passages}) <= 2
