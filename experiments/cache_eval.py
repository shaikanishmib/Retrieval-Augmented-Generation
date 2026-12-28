"""Compare one-candidate PAWS lookup with a shared index of all candidate strings."""

import numpy as np
from rag_data.bge import Encoder
from semantic_cache.equivalence import features, fit, order_safe
from semantic_cache.security import lexical_guard, normalize


def evaluate_cache(root):
    import faiss
    import pyarrow.parquet as pq

    gate, _ = fit(root)
    rows = pq.read_table(root / "test").to_pylist()
    texts = sorted({r[k] for r in rows for k in ["sentence1", "sentence2"]})
    vectors = dict(
        zip(texts, Encoder(root / "bge-small-en-v1.5", threads=2).encode(texts))
    )
    keys = sorted({r["sentence1"] for r in rows})
    index = faiss.IndexFlatIP(384)
    index.add(np.stack([vectors[k] for k in keys]))
    scores, indices = index.search(np.stack([vectors[r["sentence2"]] for r in rows]), 2)
    labels = {}
    for r in rows:
        pair = tuple(sorted((r["sentence1"], r["sentence2"])))
        labels.setdefault(pair, set()).add(r["label"])
    exact = 0
    candidates = []
    for r, (a, b), (i, _) in zip(rows, scores, indices):
        q, k = r["sentence2"], keys[i]
        if normalize(q) == normalize(k):
            exact += 1
            continue
        if a < 0.95 or not lexical_guard(q, k):
            continue
        label = labels.get(tuple(sorted((q, k))), set())
        candidates.append(
            (q, k, float(a - b), next(iter(label)) if len(label) == 1 else None)
        )
    if not candidates:
        raise ValueError("No eligible PAWS candidates")
    conf = gate.model.predict_proba([features(q, k) for q, k, _, _ in candidates])[:, 1]

    def summarize(subset):
        neg = sum(x == 0 for x in subset)
        pos = sum(x == 1 for x in subset)
        return {
            "accepted": len(subset),
            "true": pos,
            "false": neg,
            "unjudged": len(subset) - pos - neg,
            "coverage": len(subset) / len(rows),
            "judged_precision": pos / (pos + neg) if pos + neg else None,
            "precision_floor": pos / len(subset) if subset else None,
        }

    def filter_at(margin):
        return summarize(
            [
                y
                for (q, k, gap, y), prob in zip(candidates, conf)
                if gap >= margin and prob >= gate.threshold and order_safe(q, k)
            ]
        )

    return {
        "queries": len(rows),
        "keys": len(keys),
        "exact": exact,
        "threshold": gate.threshold,
        "cosine": summarize([r[-1] for r in candidates]),
        "guarded": filter_at(0),
        "separated": filter_at(0.01),
    }
