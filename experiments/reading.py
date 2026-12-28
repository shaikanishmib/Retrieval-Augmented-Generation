"""Compare paragraph retrieval and reading on the original article-disjoint split."""

import json

import numpy as np
from advanced_rag.pipeline import BM25
from advanced_rag.span_reader import Reader, answer_scores, rate, squad
from common import paired
from rerank import CrossEncoder


def evaluate_reader(root):
    dev, test = squad(root)
    data = json.loads((root / "squad").read_text(encoding="utf-8"))["data"]
    corpus = {
        a["title"]: {
            a["title"] + ":" + str(i): p["context"]
            for i, p in enumerate(a["paragraphs"])
        }
        for a in data
    }
    indexes = {title: BM25(docs) for title, docs in corpus.items()}
    scorer = CrossEncoder(root)
    model = Reader(root / "roberta")

    def read(rows):
        candidates = [
            (r, doc)
            for r in rows
            for doc, _ in indexes[r["group"]].search(r["question"])[:6]
        ]
        values = scorer.score(
            [(r["question"], corpus[r["group"]][doc]) for r, doc in candidates]
        )
        ranked = {r["id"]: [] for r in rows}
        for (row, doc), v in zip(candidates, values):
            ranked[row["id"]].append((doc, float(v)))
        inputs = []
        for row in rows:
            uid = row["id"]
            slots = sorted(ranked[uid], key=lambda z: -z[1])[:2]
            for doc in sorted({row["source"], *(d for d, _ in slots)}):
                inputs.append(
                    {
                        "id": (uid, doc),
                        "source": doc,
                        "text": corpus[row["group"]][doc],
                        "question": row["question"],
                    }
                )
            ranked[uid] = slots
        spans = {}
        for i in range(0, len(inputs), 96):
            spans.update(model.predict(inputs[i : i + 96]))
            print("Read", min(i + 96, len(inputs)), len(inputs), flush=True)
        oracle = {r["id"]: spans[r["id"], r["source"]] for r in rows}
        picked = {
            i: max([spans[i, d] for d, _ in slots], key=lambda s: s.margin)
            for i, slots in ranked.items()
        }
        return {"given": oracle, "search": picked}, ranked

    calibration, _ = read(dev)
    thresholds = {
        k: max(range(-10, 13), key=lambda t: (rate(dev, p, t)["f1"], -abs(t)))
        for k, p in calibration.items()
    }
    outputs, ranks = read(test)
    result = {"dev": len(dev), "articles": len({r["group"] for r in test})}
    for name, pred in outputs.items():
        t = thresholds[name]
        metrics = rate(test, pred, t)
        answers = [r for r in test if pred[r["id"]].answer(t)]
        metrics["same_paragraph"] = metrics.pop("exact_source_spans")
        metrics["valid_offsets"] = sum(
            corpus[r["group"]][s.source][s.start : s.end] == s.text
            for r in answers
            for s in [pred[r["id"]]]
        )
        metrics["threshold"] = t
        metrics["answerable_f1"] = rate([r for r in test if r["references"]], pred, t)[
            "f1"
        ]
        result[name] = metrics
    result["recall_at_two"] = np.mean(
        [r["source"] in {d for d, _ in ranks[r["id"]]} for r in test if r["references"]]
    )
    result["search_vs_given"] = paired(
        *[
            [
                answer_scores(
                    outputs[k][r["id"]].answer(thresholds[k]), r["references"]
                )[1]
                for r in test
            ]
            for k in ["given", "search"]
        ],
        [r["group"] for r in test],
    )
    return result
