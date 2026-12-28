"""Calibrate response risk on separate source groups, then choose a review threshold."""

import numpy as np
from common import paired
from llm_judge.artifacts import ROOT, digest, read
from llm_judge.data import assert_disjoint, load_raw, partition
from llm_judge.evidence_judge import Judge
from llm_judge.metrics import evaluate
from sklearn.linear_model import LogisticRegression


def fit_review(root):
    rows = load_raw(root)
    _parts, dup = partition(rows, read(ROOT / "configs/study.json"))
    test = [r for r in rows if r["split"] == "test" and r["source_id"] not in dup]
    if len(test) != 2700 or len({r["source_id"] for r in test}) != 450:
        raise ValueError("Unexpected test set")
    blocked = {r["response"] for r in test}
    eligible = [
        r
        for r in rows
        if r["split"] == "train"
        and r["source_id"] not in dup
        and r["response"] not in blocked
    ]

    def bucket(row):
        return int(digest(row["source_id"])[:8], 16) % 5

    dev = [r for r in eligible if not bucket(r)]
    reserved = {r["response"] for r in dev}
    train = [r for r in eligible if bucket(r) and r["response"] not in reserved]
    assert_disjoint({"train": train, "dev": dev, "test": test})

    def calibration_source(r):
        return int(digest(r["source_id"])[8:16], 16) % 2 == 0

    calibration = [r for r in dev if calibration_source(r)]
    repeats = {r["response"] for r in calibration}
    select = [
        r for r in dev if not calibration_source(r) and r["response"] not in repeats
    ]
    assert_disjoint(
        {"train": train, "calibration": calibration, "selection": select, "test": test}
    )
    judge = Judge(train, dev)

    class Policy:
        def __init__(self):
            self.rules = {}
            cv = self.design(calibration)
            sv = self.design(select)
            for task in sorted({r["task"] for r in dev}):
                ix = np.array([r["task"] == task for r in calibration])
                y = np.array([r["y"] for r in calibration])[ix]
                model = LogisticRegression(C=1, max_iter=500).fit(cv[ix], y)
                keep = np.array([r["task"] == task for r in select])
                gold = np.array([r["y"] for r in select])[keep]
                p = model.predict_proba(sv[keep])[:, 1]
                cut = max(
                    np.arange(10, 91, 2) / 100,
                    key=lambda t: (evaluate(gold, p, t)["macro_f1"], -abs(t - 0.5)),
                )
                self.rules[task] = (model, float(cut))

        @staticmethod
        def design(items):
            a, b = judge.components(items)
            odds = np.clip(np.stack([a, b], axis=1), 1e-5, 1 - 1e-5)
            return np.log(odds / (1 - odds))

        def risk(self, items):
            x = self.design(items)
            probabilities = np.zeros(len(items))
            cut = np.zeros(len(items))
            if any(r["task"] not in self.rules for r in items):
                raise ValueError("Unknown task")
            for task, (model, t) in self.rules.items():
                ix = np.array([r["task"] == task for r in items])
                if ix.any():
                    probabilities[ix] = model.predict_proba(x[ix])[:, 1]
                    cut[ix] = t
            return probabilities, cut

    return (
        Policy(),
        judge,
        test,
        {
            "train": len(train),
            "calibration": len(calibration),
            "selection": len(select),
            "test": len(test),
        },
    )


def evaluate_review(root):
    policy, judge, rows, counts = fit_review(root)
    p, cut = policy.risk(rows)
    before, old = judge.predict(rows)
    gold = np.array([r["y"] for r in rows])
    by_task = {}
    for task in policy.rules:
        ix = np.array([r["task"] == task for r in rows])
        by_task[task] = {
            "threshold": policy.rules[task][1],
            "base": evaluate(gold[ix], before[ix], old[ix]),
            "calibrated": evaluate(gold[ix], p[ix], cut[ix]),
        }
    return {
        "counts": counts,
        "base": evaluate(gold, before, old),
        "calibrated": evaluate(gold, p, cut),
        "brier_change": paired(
            (before - gold) ** 2, (p - gold) ** 2, [r["source_id"] for r in rows]
        ),
        "tasks": by_task,
        "operating_points": {
            str(c): evaluate(gold, p, c) for c in [0.25, 0.5, 0.75, 0.90]
        },
    }
