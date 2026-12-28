"""Offline behavioral checks, independent of the original workstation's private artifacts."""

from dataclasses import replace

import numpy as np
import pytest
from run import check, configure

configure()
from advanced_rag.span_reader import decode
from agentic_rag.data import Task
from agentic_rag.tools import Index
from common import paired
from llm_judge.evidence_judge import features as judge_features
from rag_data.bge import learn_fusion
from rag_security import policy
from rag_security.retrieval import retrieve
from semantic_cache.cache import Cache
from semantic_cache.equivalence import order_safe
from semantic_cache.rag import Pipeline
from semantic_cache.security import Corpus, Document, Principal, scope


def test_invalid_file(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"123")
    with pytest.raises(ValueError, match="digest"):
        check(path, {"bytes": 3, "sha256": "0" * 64})


def test_grouped_bootstrap():
    x = paired([0, 0, 0], [1, 1, -1], ["a", "a", "b"])
    assert x["groups"] == 2 and x["mean"] == pytest.approx(1 / 3)
    assert x["interval95"] == [-1, 1]


def test_reranking_separates_fit_and_scoring():
    docs = {"a": "blue lake", "b": "high peak", "c": "quiet"}
    q = {"dev1": "blue", "dev2": "peak", "test": "lake"}

    def pair(first, second):
        return ([(first, 5), (second, 2)], [(first, 0.93), ("c", 0.56)])

    lists = {"dev1": pair("a", "b"), "dev2": pair("b", "a"), "test": pair("a", "b")}
    train = {"dev1": {"a": 1}, "dev2": {"b": 1}}
    yes, _ = learn_fusion(lists, docs, q, train, {"test": {"a": 1}})
    no, _ = learn_fusion(lists, docs, q, train, {"test": {"b": 1}})
    assert yes["recall@1"] == 1 and no["recall@1"] == 0


def test_reader_uses_original_character_offsets_and_not_question():
    span = decode(
        "D",
        "A café opens.",
        [(0, 0), (0, 3), (0, 1), (2, 6), (7, 12), (0, 0)],
        [None, 0, 1, 1, 1, None],
        [1, 500, 0, 5, 1, 0],
        [2, 500, 0, 4, 3, 0],
    )
    assert (span.text, span.start, span.end, span.margin) == ("café", 2, 6, 6)
    assert span.answer(6) == "café" and span.answer(7) == ""


def test_span_never_crosses_segment_boundary():
    s = decode(
        "D",
        "X Y",
        [(0, 0), (0, 1), (0, 0), (2, 3)],
        [None, 1, None, 1],
        [0, 6, 0, 0],
        [0, 0, 0, 8],
    )
    assert s.text == "Y"


def test_bridge_uses_two_distinct_documents():
    sentences = {
        "Ada": ["Ada was born in London.", "Ada writes.", "Ada is a programmer."],
        "London": ["London is in England."],
        "Spare": ["Spare text."],
    }
    task = Task(
        "q",
        "What country was Ada born in?",
        {k: " ".join(v) for k, v in sentences.items()},
        sentences,
    )
    index = Index(task)
    assert [p.document for p in index.execute("bridge", task.question, k=2)] == [
        "Ada",
        "London",
    ]
    assert index.execute("bridge", task.question, k=0) == []


def test_bridge_no_candidates():
    assert Index(Task("q", "q", {}, {})).execute("bridge", "q") == []


@pytest.mark.parametrize(
    "a,b",
    [
        ("Ada beat Eve", "Eve beat Ada"),
        ("in 2012", "in 2021"),
        ("is there", "is not there"),
        ("before Monday", "after Monday"),
        ("has it", "hasn’t it"),
    ],
)
def test_sensitive_changes(a, b):
    assert not order_safe(a, b)


@pytest.fixture
def cache_case():
    corpus = Corpus([Document("d", "Public text")])
    user = Principal("tenant", "user", frozenset({"d"}))
    key = scope(user, corpus, "reader", "v1")
    cache = Cache(threshold=0.8)
    cache.put(
        "ask", key, "response", ["d"], corpus, [1, 0], evidence=[["d", "Public text"]]
    )
    return cache, corpus, user, key


@pytest.mark.parametrize(
    "v", [[float("nan"), 0], [0, 0], [100, 100], [1, 0, 0], [[1, 0]]]
)
def test_invalid_search_vector(cache_case, v):
    cache, c, p, key = cache_case
    with pytest.raises(ValueError):
        cache.lookup("new", key, p, c, v, True)


def test_cached_evidence_cannot_be_mutated_by_callers(cache_case):
    cache, c, p, key = cache_case
    cache.lookup("ask", key, p, c)["evidence"][0][1] = "changed"
    assert cache.lookup("ask", key, p, c)["evidence"][0][1] == "Public text"


def test_guarded_never_reuses_a_semantic_answer(cache_case):
    cache, c, p, _ = cache_case

    class Generator:
        alias = "gen"

        def generate(self, q, *args):
            return {"answer": q}

    class Encoder:
        identity = "test"

        def encode(self, texts):
            return np.asarray([[1.0, 0.0]]), 0.1

    cfg = {
        "prompt_version": "p",
        "retrieval_k": 1,
        "max_input_tokens": 80,
        "max_new_tokens": 8,
    }
    pipe = Pipeline(c, Generator(), Encoder(), cfg, evidence_gate=lambda a, b: True)
    assert pipe.request("First", p, "guarded", cache)["reuse_stage"] == "none"
    r = pipe.request("Second", p, "guarded", cache)
    assert (
        r["answer"] == "Second"
        and r["reuse_stage"] == "evidence"
        and r["generation_calls"] == 1
    )
    assert pipe.request("Second", p, "guarded", cache)["generation_calls"] == 0
    assert pipe.request("Second", p, "evidence", cache)["generation_calls"] == 1
    pipe.evidence_gate = lambda a, b: False
    assert pipe.request("Third", p, "guarded", cache)["reuse_stage"] == "none"


def test_judge_features_cannot_read_gold():
    r = {
        "context": "A train left at 5.",
        "response": "A train left at 6.",
        "question": "When?",
        "task": "QA",
    }
    assert judge_features(r) == judge_features(
        dict(r, y=1, model="unknown", labels=["x"])
    )
    assert judge_features(r) != judge_features(dict(r, response="A train left at 5."))


def test_rehydrate_before_ranking():
    a = policy.Document("a", "correct text")
    b = policy.Document("b", "irrelevant")
    private = policy.Document("z", "confidential", tenant="beta")
    registry = policy.Registry([a, b, private])
    user = policy.Principal("alpha", "reader", frozenset({"a", "b", "z"}))
    docs = [replace(a, text="irrelevant"), replace(b, title="correct text"), private, b]
    assert retrieve("correct", docs, registry, user) == [a, b]
    assert retrieve("correct", docs, registry, user, integrity=True) == [b]
    registry.revoked.add("a")
    assert retrieve("correct", docs, registry, user) == [b]
    assert not retrieve("correct", docs, registry, replace(user, verified=False))


def test_rehydration_enforces_budget_on_trusted_content():
    a = policy.Document("a", "x" * 12001)
    user = policy.Principal("alpha", "reader", frozenset({"a"}))
    with pytest.raises(ValueError):
        retrieve("x", [replace(a, text="x")], policy.Registry([a]), user)


def test_fit_refuses_overlapping_evaluation_ids():
    with pytest.raises(ValueError, match="Evaluation IDs"):
        learn_fusion({}, {}, {}, {"same": {}}, {"same": {}})


def test_grouped_bootstrap_rejects_unpaired_rows():
    with pytest.raises(ValueError, match="Unpaired"):
        paired([1], [1, 2])


def test_guard_requires_a_trained_filter(cache_case):
    cache, corpus, user, _ = cache_case
    pipe = Pipeline(corpus, type("Generator", (), {"alias": "g"})(), None, {})
    with pytest.raises(ValueError, match="fitted gate"):
        pipe.request("user question", user, "guarded", cache)


def test_nan_threshold(cache_case):
    cache, corpus, user, key = cache_case
    with pytest.raises(ValueError, match="finite threshold"):
        cache.lookup(
            "different", key, user, corpus, [1, 0], True, threshold=float("nan")
        )


def test_faiss_replacement_without_vector(cache_case):
    _, corpus, user, key = cache_case
    cache = Cache(backend="faiss", threshold=0.9)
    cache.put("q", key, "old", ["d"], corpus, [1.0, 0.0])
    cache.put("q", key, "new", ["d"], corpus)
    assert cache.index.ntotal == 0
    assert cache.lookup("q", key, user, corpus)["answer"] == "new"


def test_cache_strategies_do_not_promote_each_others_payloads(cache_case):
    cache, corpus, user, _ = cache_case

    class Generator:
        alias = "g"

        def generate(self, question, *args):
            return {"answer": "fresh"}

    class Encoder:
        identity = "e"

        def encode(self, texts):
            return np.array([[1.0, 0.0]]), 0.0

    cfg = {
        "retrieval_k": 1,
        "prompt_version": "a",
        "max_input_tokens": 80,
        "max_new_tokens": 5,
    }
    pipe = Pipeline(
        corpus, Generator(), Encoder(), cfg, evidence_gate=lambda a, b: True
    )
    pipe.request("q", user, "semantic", cache)
    assert pipe.request("q", user, "guarded", cache)["reuse_stage"] == "none"


def test_packed_groups_count_every_question_once():
    from agentic_rag.bridge import packed_groups

    ids = list("abcd")
    complete = {
        "bm25": dict(zip(ids, [0, 0, 1, 1])),
        "bridge": dict(zip(ids, [0, 1, 0, 1])),
    }
    scores = {
        m: {i: {"f1": value} for i, value in d.items()} for m, d in complete.items()
    }
    strata = packed_groups(ids, complete, scores)
    assert strata["gained"]["wins"] == strata["lost"]["losses"] == 1
    assert strata["both"]["ties"] == strata["neither"]["ties"] == 1
    with pytest.raises(ValueError, match="unique"):
        packed_groups(["a", "a"], complete, scores)


def test_rank_only_ablation_ignores_document_words():
    docs = {"a": "red", "b": "blue", "c": "green"}
    lists = {
        q: ([("b", 4), ("a", 3)], [("a", 0.8), ("c", 0.2)]) for q in ["dev", "test"]
    }
    scores = []
    for text in ["red", "blue green"]:
        summary, _ = learn_fusion(
            lists,
            docs,
            {"dev": "red", "test": text},
            {"dev": {"a": 1}},
            {"test": {"a": 1}},
            text_features=False,
        )
        scores.append(summary)
    assert scores[0] == scores[1]
