"""Task-aware response detection without model IDs, reference answers or span annotations at inference."""

import re
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from .artifacts import ROOT, digest, read
from .claims import claims, lexical_score, tokens
from .data import assert_disjoint, load_raw, partition
from .metrics import choose_threshold, evaluate, paired_interval


def grams(t, n):
    return set(zip(*(t[j:] for j in range(n))))


@lru_cache(maxsize=16)
def evidence_features(text):
    t = tokens(text)
    return [grams(t, n) for n in range(1, 5)]


def missing(seq, known):
    diff = seq - known
    return [len(diff), len(diff) / max(1, len(seq))]


def features(r):
    response = r["response"]
    context = r["context"] + " " + r["question"]
    base = evidence_features(context)
    t = tokens(response)
    x = [len(t), len(set(t)), len(base[0]), len(t) / max(1, len(base[0]))]
    for i, known in enumerate(base):
        x += missing(grams(t, i + 1), known)
    for pattern in [
        r"\d+(?:[.,]\d+)*",
        r"\b[A-Z][\w-]+",
        r"\b\w{6,}",
        r"\b(?:not|no|never|none|without|false)\b",
    ]:

        def extract(s):
            return {word.casefold() for word in re.findall(pattern, s)}

        x += missing(extract(response), extract(context))
    sentences = claims(response)
    x.append(len(sentences))
    for n in [1, 2]:
        values = [
            missing(grams(tokens(c["text"]), n), base[n - 1])[1] for c in sentences
        ] or [0]
        x.extend([max(values), min(values), np.mean(values), np.std(values)])
    return x + [int(r["task"] == name) for name in ["Data2txt", "QA", "Summary"]]


def fit(training):
    model = HistGradientBoostingClassifier(
        learning_rate=0.065,
        max_iter=140,
        max_leaf_nodes=15,
        l2_regularization=1,
        early_stopping=False,
        random_state=58021,
    )
    model.fit([features(r) for r in training], [r["y"] for r in training])
    return model


class Judge:
    """Blend count features with text features on a disjoint calibration fold."""

    def __init__(self, training, dev):
        self.tree = fit(training)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=40000, sublinear_tf=True
        )
        self.scaler = StandardScaler()
        x = self.design(training, True)
        self.linear = LogisticRegression(C=3, max_iter=1000, random_state=2712)
        self.linear.fit(x, [r["y"] for r in training])
        tree, linear = self.components(dev)
        self.rules = {}
        y = np.array([r["y"] for r in dev])
        for task in sorted({r["task"] for r in dev}):
            ix = np.array([r["task"] == task for r in dev])

            def candidates():
                for weight in [0, 0.25, 0.5, 0.75, 1]:
                    values = weight * tree[ix] + (1 - weight) * linear[ix]
                    for number in range(10, 91, 2):
                        cut = number / 100
                        yield (
                            f1_score(y[ix], values >= cut, average="macro"),
                            -abs(cut - 0.5),
                            weight,
                            cut,
                        )

            score, _, weight, cut = max(candidates())
            self.rules[task] = dict(
                tree_weight=weight, threshold=cut, development_macro_f1=score
            )

    def design(self, rows, fit=False):
        texts = []
        for r in rows:
            known = set(tokens(r["context"] + " " + r["question"]))
            novel = " ".join(
                "novel_" + w for w in tokens(r["response"]) if w not in known
            )
            texts.append(r["response"] + " " + novel)
        f = [features(r) for r in rows]
        a = (
            self.vectorizer.fit_transform(texts)
            if fit
            else self.vectorizer.transform(texts)
        )
        b = self.scaler.fit_transform(f) if fit else self.scaler.transform(f)
        return hstack([a, csr_matrix(b)]).tocsr()

    def components(self, rows):
        return self.tree.predict_proba([features(r) for r in rows])[
            :, 1
        ], self.linear.predict_proba(self.design(rows))[:, 1]

    def predict(self, rows):
        a, b = self.components(rows)
        weights = np.array([self.rules[r["task"]]["tree_weight"] for r in rows])
        cut = np.array([self.rules[r["task"]]["threshold"] for r in rows])
        return a * weights + b * (1 - weights), cut


def train_judge(root):
    rows = load_raw(root)
    parts, duplicates = partition(rows, read(ROOT / "configs/study.json"))
    test = parts["test"]
    if (
        digest(test)
        != read(ROOT / "reports/data-validation.json")["partitions"]["test"]["identity"]
    ):
        raise ValueError("Different test partition")
    seen = {r["source_id"] for r in test}
    rest = [
        r
        for r in rows
        if r["split"] == "test" and r["source_id"] not in seen | duplicates
    ]
    forbidden = {r["response"] for r in test + rest}
    eligible = [
        r
        for r in rows
        if r["split"] == "train"
        and r["source_id"] not in duplicates
        and r["response"] not in forbidden
    ]
    dev = [r for r in eligible if int(digest(r["source_id"])[:8], 16) % 5 == 0]
    dev_text = {r["response"] for r in dev}
    training = [
        r
        for r in eligible
        if int(digest(r["source_id"])[:8], 16) % 5 and r["response"] not in dev_text
    ]
    assert_disjoint(dict(train=training, dev=dev, test=test, rest=rest))
    judge = Judge(training, dev)
    lexical = choose_threshold(
        [r["y"] for r in dev], [lexical_score(r) for r in dev], np.arange(0, 1, 0.025)
    )
    return (
        judge,
        lexical,
        dict(training=len(training), development=len(dev)),
        test,
        rest,
    )


def compare(root):
    judge, lexical, counts, test, rest = train_judge(root)

    def report(rows):
        p, cut = judge.predict(rows)
        labels = np.array([r["y"] for r in rows])
        ref = np.array([lexical_score(r) for r in rows])

        def summary(mask):
            stats = evaluate(labels[mask], p[mask], cut[mask])
            return {
                k: stats[k]
                for k in [
                    "n",
                    "f1",
                    "macro_f1",
                    "precision",
                    "recall",
                    "confusion",
                    "pr_auc",
                ]
            }

        return dict(
            lexical=evaluate(labels, ref, lexical),
            selected=summary(np.ones(len(rows), bool)),
            by_task={
                task: summary(np.array([r["task"] == task for r in rows]))
                for task in judge.rules
            },
            improvement_over_lexical=paired_interval(rows, p - cut, ref, 0, lexical),
        )

    return dict(
        **counts,
        rules=judge.rules,
        lexical_cutoff=lexical,
        original=report(test),
        remaining=report(rest),
    )
