"""Conservative candidate filter for evidence reuse. Never authorize answer reuse here."""

import re
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .artifacts import ROOT, read
from .security import lexical_guard, normalize


def order_safe(a, b):
    def anchors(s):
        return re.findall(r"\b(?:[A-Z][\w'-]*|\d[\w.-]*)\b", s)

    def polarity(s):
        return re.findall(
            r"\b(?:never|no|not|none|without|neither|nor|except|before|after|less|more|over|under|\w+n['’]t)\b",
            s.casefold(),
        )

    return (
        lexical_guard(a, b) and anchors(a) == anchors(b) and polarity(a) == polarity(b)
    )


def features(a, b):
    x, y = [re.findall(r"\w+|[^\w\s]", s.casefold()) for s in (a, b)]
    matcher = SequenceMatcher(None, x, y, autojunk=False)
    blocks = matcher.get_matching_blocks()
    out = [
        len(x) + len(y),
        abs(len(x) - len(y)),
        matcher.ratio(),
        len(blocks),
        max(m.size for m in blocks),
    ]
    for n in range(1, 5):

        def bag(t):
            return Counter(zip(*(t[i:] for i in range(n))))

        left, right = bag(x), bag(y)
        common = sum((left & right).values())
        out.extend(
            [
                common / max(1, sum((left | right).values())),
                sum(left.values()) + sum(right.values()) - 2 * common,
            ]
        )
    for i in range(1, 4):
        out.extend([int(x[:i] == y[:i]), int(x[-i:] == y[-i:])])
    swaps = [
        (x[i:j], y[k:l]) for op, i, j, k, l in matcher.get_opcodes() if op != "equal"
    ]
    left = [z for pair, _ in swaps for z in pair]
    right = [z for _, pair in swaps for z in pair]
    out.extend(
        [
            len(swaps),
            len(left),
            len(right),
            sum((Counter(left) & Counter(right)).values()),
            len(set(left) & set(y)),
            len(set(right) & set(x)),
        ]
    )
    return out


class EvidenceGate:
    def __init__(self, model, threshold):
        self.model, self.threshold = model, threshold

    def __call__(self, a, b):
        if not order_safe(a, b):
            return False
        return self.model.predict_proba([features(a, b)])[0, 1] >= self.threshold


def fit(root):
    import pyarrow.parquet as pq

    train, dev, test = [
        pq.read_table(root / n).to_pylist() for n in ["train", "dev", "test"]
    ]

    def texts(row):
        return {normalize(row[k]).casefold() for k in ["sentence1", "sentence2"]}

    reserved = set().union(*(texts(r) for r in dev + test))
    train = [r for r in train if not texts(r) & reserved]
    used = set().union(*(texts(r) for r in dev))
    test = [r for r in test if not texts(r) & used]

    def pairs(rows):
        return [(r["sentence1"], r["sentence2"]) for r in rows]

    def design(rows):
        return [features(x, y) for x, y in pairs(rows)]

    model = HistGradientBoostingClassifier(
        max_iter=150, l2_regularization=1, random_state=2712, early_stopping=False
    )
    model.fit(design(train), [r["label"] for r in train])

    def score(rows):
        prob = model.predict_proba(design(rows))[:, 1]
        return np.where([order_safe(x, y) for x, y in pairs(rows)], prob, -1)

    validation = score(dev)
    labels = np.array([r["label"] for r in dev])
    threshold = 1.001
    # Screen for evidence candidates at >=97% empirical precision on development.
    for t in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99]:
        keep = validation >= t
        if keep.sum() >= 100 and labels[keep].mean() >= 0.97:
            threshold = t
            break

    def summarize(rows, scores):
        positive = [r["label"] for r, p in zip(rows, scores) if p >= threshold]
        return dict(
            pairs=len(rows),
            accepted=len(positive),
            false_matches=len(positive) - sum(positive),
            precision=sum(positive) / len(positive) if positive else None,
            coverage=len(positive) / len(rows),
        )

    selected = read(ROOT / "reports/data-validation.json")["datasets"][
        "paws-evaluation"
    ]["ids"]
    values = score(test)
    saved = {r["id"]: i for i, r in enumerate(test)}
    ix = [saved[i] for i in selected]
    report = dict(
        training=len(train),
        threshold=threshold,
        development=summarize(dev, validation),
        test=summarize(test, values),
        original_1024=summarize([test[i] for i in ix], values[ix]),
    )
    return EvidenceGate(model, threshold), report


def replay(root, gate):
    """One known candidate per test pair. This is a lookup test, not a QA workload."""
    import pyarrow.parquet as pq
    from rag_data.bge import Encoder

    from .cache import Cache
    from .security import Corpus, Document, Principal, scope

    rows = pq.read_table(root / "test").to_pylist()
    texts = sorted({r[key] for r in rows for key in ["sentence1", "sentence2"]})
    vectors = dict(
        zip(texts, Encoder(root / "bge-small-en-v1.5", threads=2).encode(texts))
    )
    corpus = Corpus([Document("d", "Evidence placeholder")])
    principal = Principal("public", "reader", frozenset({"d"}))
    key = scope(principal, corpus, "bge-small-en-v1.5", "p")
    hits = []
    for i, r in enumerate(rows):
        cache = Cache(capacity=1, threshold=0.95)
        a, b = r["sentence1"], r["sentence2"]
        cache.put(
            a,
            key,
            "",
            ["d"],
            corpus,
            vectors[a],
            evidence=[("d", "Evidence placeholder")],
        )
        hit = cache.lookup(b, key, principal, corpus, vectors[b], True)
        if hit and hit["hit_kind"] == "semantic":
            hits.append(i)

    def metrics(indices):
        correct = sum(rows[i]["label"] for i in indices)
        return dict(
            accepted=len(indices),
            false_matches=len(indices) - correct,
            precision=correct / len(indices) if indices else None,
        )

    if not hits:
        return dict(n=len(rows), cosine_lexical=metrics([]), guarded=metrics([]))
    pairs = [(rows[i]["sentence2"], rows[i]["sentence1"]) for i in hits]
    values = gate.model.predict_proba([features(a, b) for a, b in pairs])[:, 1]
    guarded = [
        i
        for i, (a, b), score in zip(hits, pairs, values)
        if order_safe(a, b) and score >= gate.threshold
    ]
    return dict(n=len(rows), cosine_lexical=metrics(hits), guarded=metrics(guarded))
