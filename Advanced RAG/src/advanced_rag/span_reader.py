"""Extractive alternative for single-passage QA. All offsets refer to original text."""

import json
from dataclasses import dataclass

import numpy as np

from .data import key
from .pipeline import answer_scores


@dataclass(frozen=True)
class Span:
    source: str
    start: int
    end: int
    text: str
    margin: float

    def answer(self, threshold):
        return self.text if self.margin >= threshold else ""


def decode(source, text, offsets, sequence, start, end, limit=30):
    null = start[0] + end[0]
    best = Span(source, 0, 0, "", float("-inf"))
    for i, segment in enumerate(sequence):
        if segment != 1:
            continue
        for j in range(i, min(i + limit, len(sequence))):
            if sequence[j] != 1:
                break
            score = float(start[i] + end[j] - null)
            if np.isfinite(score) and score > best.margin:
                a, b = offsets[i][0], offsets[j][1]
                if 0 <= a < b <= len(text):
                    best = Span(source, a, b, text[a:b], score)
    return best


class Reader:
    def __init__(self, folder):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        torch.set_num_threads(2)
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            folder, local_files_only=True, use_safetensors=True
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, use_fast=True
        )

    def predict(self, rows):
        import torch

        output = {}
        rows = sorted(rows, key=lambda r: len(r["text"]))
        with torch.inference_mode():
            for at in range(0, len(rows), 12):
                batch = rows[at : at + 12]
                tokens = self.tokenizer(
                    [x["question"] for x in batch],
                    [x["text"] for x in batch],
                    max_length=384,
                    stride=96,
                    truncation="only_second",
                    padding=True,
                    return_overflowing_tokens=True,
                    return_offsets_mapping=True,
                    return_tensors="pt",
                )
                mapping = tokens.pop("overflow_to_sample_mapping").tolist()
                offsets = tokens.pop("offset_mapping").tolist()
                result = self.model(**tokens)
                for i, index in enumerate(mapping):
                    row = batch[index]
                    span = decode(
                        row["source"],
                        row["text"],
                        offsets[i],
                        tokens.sequence_ids(i),
                        result.start_logits[i].numpy(),
                        result.end_logits[i].numpy(),
                    )
                    uid = row["id"]
                    if uid not in output or output[uid].margin < span.margin:
                        output[uid] = span
        return output


def squad(root):
    articles = json.loads((root / "squad").read_text(encoding="utf-8"))["data"]
    groups = sorted({a["title"] for a in articles}, key=key)
    dev = set(groups[: len(groups) // 3])
    partitions = [[], []]
    for a in articles:
        for i, p in enumerate(a["paragraphs"]):
            for q in p["qas"]:
                partitions[int(a["title"] not in dev)].append(
                    dict(
                        id=q["id"],
                        group=a["title"],
                        source=a["title"] + ":" + str(i),
                        question=q["question"],
                        text=p["context"],
                        references=[v["text"] for v in q["answers"]],
                    )
                )
    train, test = [
        sorted(part, key=lambda r: key(r["id"]))[:n]
        for part, n in zip(partitions, [192, 512])
    ]
    held = {x["question"].strip().casefold() for x in test}
    return [x for x in train if x["question"].strip().casefold() not in held], test


def rate(rows, pred, threshold):
    scores = [
        answer_scores(pred[r["id"]].answer(threshold), r["references"]) for r in rows
    ]
    answered = [r for r in rows if pred[r["id"]].answer(threshold)]
    missing = [r for r in rows if not r["references"]]
    hits = sum(not pred[r["id"]].answer(threshold) for r in missing)
    return dict(
        n=len(rows),
        em=np.mean([s[0] for s in scores]),
        f1=np.mean([s[1] for s in scores]),
        answered=len(answered),
        unanswerable=len(missing),
        correct_abstentions=hits,
        exact_source_spans=sum(
            pred[x["id"]].source == x["source"]
            and x["text"][pred[x["id"]].start : pred[x["id"]].end] == pred[x["id"]].text
            for x in answered
        ),
    )


def compare(root, paired):
    dev, test = squad(root)
    reader = Reader(root / "minilm-uncased-squad2")
    pred = reader.predict(dev)
    threshold = max(range(-10, 11), key=lambda t: (rate(dev, pred, t)["f1"], -abs(t)))
    pred = reader.predict(test)

    def f1(t):
        return [
            answer_scores(pred[r["id"]].answer(t), r["references"])[1] for r in test
        ]

    return dict(
        development=len(dev),
        threshold=threshold,
        always_answer=rate(test, pred, -np.inf),
        zero_margin=rate(test, pred, 0),
        selected=rate(test, pred, threshold),
        original_64=rate(test[:64], pred, threshold),
        original_upgrade_256=rate(test[64:320], pred, threshold),
        additional_192=rate(test[320:], pred, threshold),
        delta_vs_always=paired(f1(-np.inf), f1(threshold), [r["group"] for r in test]),
        delta_vs_zero=paired(f1(0), f1(threshold), [r["group"] for r in test]),
    )


def article_comparison(root, paired):
    """Use only the article title as routing metadata. Do not give the reader the annotated paragraph."""
    from .pipeline import BM25

    articles = json.loads((root / "squad").read_text(encoding="utf-8"))["data"]
    corpora = {
        a["title"]: {
            a["title"] + ":" + str(i): p["context"]
            for i, p in enumerate(a["paragraphs"])
        }
        for a in articles
    }
    indexes = {title: BM25(docs) for title, docs in corpora.items()}
    dev, test = squad(root)
    reader = Reader(root / "minilm-uncased-squad2")

    def retrieve(rows):
        inputs = []
        for row in rows:
            group = row["group"]
            for rank, (doc, _) in enumerate(indexes[group].search(row["question"])[:3]):
                inputs.append(
                    dict(
                        id=(row["id"], rank),
                        source=doc,
                        text=corpora[group][doc],
                        question=row["question"],
                    )
                )
        spans = reader.predict(inputs)
        predictions = {}
        for k in (1, 3):
            predictions[k] = {
                r["id"]: max(
                    (spans[(r["id"], i)] for i in range(k) if (r["id"], i) in spans),
                    key=lambda s: s.margin,
                )
                for r in rows
            }
        return predictions, spans

    calibration, _ = retrieve(dev)
    cutoffs = {
        k: max(range(-10, 11), key=lambda t: (rate(dev, pred, t)["f1"], -abs(t)))
        for k, pred in calibration.items()
    }
    predictions, spans = retrieve(test)
    results = {}
    scores = {}
    for k, pred in predictions.items():
        t = cutoffs[k]

        def answer(r):
            return pred[r["id"]].answer(t)

        scores[k] = [answer_scores(answer(r), r["references"])[1] for r in test]
        answered = [r for r in test if answer(r)]
        answerable = [r for r in test if r["references"]]
        results[str(k)] = dict(
            threshold=t,
            f1=np.mean(scores[k]),
            n=len(test),
            answered=len(answered),
            answerable=len(answerable),
            correct_abstentions=sum(
                not answer(r) and not r["references"] for r in test
            ),
            reference_paragraph_recall=np.mean(
                [
                    any(
                        spans[(r["id"], i)].source == r["source"]
                        for i in range(k)
                        if (r["id"], i) in spans
                    )
                    for r in answerable
                ]
            ),
            cited_reference_paragraph=sum(
                pred[r["id"]].source == r["source"] for r in answered
            ),
            exact_source_spans=sum(
                corpora[r["group"]][s.source][s.start : s.end] == s.text
                for r in answered
                for s in [pred[r["id"]]]
            ),
        )
    results["delta"] = paired(scores[1], scores[3], [r["group"] for r in test])
    return results
