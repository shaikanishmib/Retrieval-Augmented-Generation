"""Check the published measurements or set RAG_RESULTS to a full benchmark output directory."""

import json
import math
import os
from pathlib import Path

import pytest


def load():
    path = os.environ.get("RAG_RESULTS")
    if path:
        return {
            k: json.loads((Path(path).resolve() / f"{k}.json").read_text())
            for k in ("rank", "read", "route", "reuse", "registry", "review", "http")
        }
    return json.loads(Path(__file__).with_name("release.json").read_text())


def check_change(change, before, after, size):
    assert math.isclose(change["mean"], after - before, abs_tol=1e-10)
    lo, hi = change["interval95"]
    assert math.isfinite(lo) and math.isfinite(hi) and lo <= hi
    assert change["groups"] == size


@pytest.mark.parametrize("name,count", [("fiqa", 648), ("scifact", 300)])
def test_development_selection(name, count):
    r = load()["rank"][name]
    assert r["queries"] == count
    best = r["dev_ndcg"].index(max(r["dev_ndcg"]))
    assert r["chosen_weight"] == r["weights"][best]
    assert r["base"]["recall@20"] == r["selected"]["recall@20"]
    check_change(r["delta"], r["base"]["ndcg@10"], r["selected"]["ndcg@10"], count)


def test_reader():
    r = load()["read"]
    for arm in ("given", "search"):
        a = r[arm]
        assert a["n"] == 512 and a["unanswerable"] == 257
        assert a["valid_offsets"] == a["answered"] > 0
        assert a["same_paragraph"] <= a["answered"]
    check_change(r["search_vs_given"], r["given"]["f1"], r["search"]["f1"], 24)


def test_paired_panels():
    data = load()["route"]
    for metric in ("em", "f1", "tokens", "complete", "sentence_recall"):
        both = data["pooled"][metric]
        for arm in ("bridge", "expanded"):
            avg = sum(data[k][metric][arm] for k in ("old", "additional")) / 2
            assert both[arm] == pytest.approx(avg)
        check_change(both["delta"], both["bridge"], both["expanded"], 256)


def test_ambiguous_matches_stay_in_denominator():
    r = load()["reuse"]
    for rule in ("cosine", "guarded", "separated"):
        row = r[rule]
        assert row["accepted"] == row["true"] + row["false"] + row["unjudged"]
        assert row["accepted"] + r["exact"] <= r["queries"] == 8000
        assert row["precision_floor"] == row["true"] / row["accepted"]


def test_judge():
    r = load()["review"]
    for arm in ["base", "calibrated", *r["operating_points"]]:
        item = r.get(arm) or r["operating_points"][arm]
        (tn, fp), (fn, tp) = item["confusion"]
        assert tn + fp + fn + tp == r["counts"]["test"] == 2700
        assert item["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))
    check_change(r["brier_change"], r["base"]["brier"], r["calibrated"]["brier"], 450)


def test_registry_boundaries():
    r = load()["registry"]
    assert r["restored"] == r["other_tenant_denied"] == r["revoked_denied"] == 100
    for mode in ("original", "compact"):
        assert r["all_tables"][mode]["em"] == sum(
            r[k][mode]["em"] for k in ("original_slice", "additional")
        )


def test_replay_isolation():
    h = load()["http"]
    assert h["documents"] == 64
    assert h["repeat"]["n"] == h["identical_replays"] == 192
    assert h["repeat"]["cache"] == {"hit": 192}
    assert h["mixed"]["cache"] == {"miss": 32, "hit": 32}
    assert h["linked"]["cache"] == h["search"]["cache"] == {"miss": 64}
    for phase in ("search", "repeat", "mixed", "linked"):
        r = h[phase]
        assert r["answered"] == r["validated_spans"] == r["reviewed"] > 0
        assert r["http_errors"] == 0
        ms = r["latency_ms"]
        assert 0 < ms["p50"] <= ms["p95"] <= ms["p99"]
