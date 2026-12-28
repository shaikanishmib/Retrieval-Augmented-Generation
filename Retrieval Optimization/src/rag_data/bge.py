"""Quantized BGE retrieval with length-bucketed batches and dev-only rank fusion."""

import csv
import io
import json
import zipfile

import numpy as np

from .retrieval import BM25, evaluate
from .transforms import rrf, validation_ids


def dataset(root, name):
    with zipfile.ZipFile(root / name) as archive:

        def records(stem):
            entries = (
                json.loads(line) for line in archive.open(f"{name}/{stem}.jsonl")
            )
            return {r["_id"]: r for r in entries}

        def labels(split):
            out = {}
            for row in csv.DictReader(
                io.TextIOWrapper(
                    archive.open(f"{name}/qrels/{split}.tsv"), encoding="utf8"
                ),
                delimiter="\t",
            ):
                out.setdefault(row["query-id"], {})[row["corpus-id"]] = int(
                    row["score"]
                )
            return out

        docs = {
            i: (r["title"] + " " + r["text"]).strip()
            for i, r in records("corpus").items()
        }
        questions = records("queries")
        test = labels("test")
        pool = labels("train" if name == "scifact" else "dev")
        dev = {i: pool[i] for i in validation_ids(pool, test, questions)}
        return (
            docs,
            {i: questions[i]["text"] for i in sorted(dev.keys() | test.keys())},
            dev,
            test,
        )


class Encoder:
    def __init__(self, folder, threads=5):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=192)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.model = ort.InferenceSession(
            str(folder / "model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(texts), 384), dtype="float32")
        for start in range(0, len(order), 32):
            indices = order[start : start + 32]
            batch = self.tokenizer.encode_batch([texts[i] for i in indices])
            feed = {
                name: np.asarray([getattr(x, key) for x in batch], dtype=np.int64)
                for name, key in [
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                ]
            }
            hidden = self.model.run(
                None, {x.name: feed[x.name] for x in self.model.get_inputs()}
            )[0]
            cls = hidden[:, 0, :]
            vectors[indices] = cls / np.maximum(
                np.linalg.norm(cls, axis=1, keepdims=True), 1e-12
            )
            if start % 1024 == 0:
                print("Encoded", start + len(indices), "of", len(order), flush=True)
        return vectors


def encode_dataset(root, name):
    docs, questions, _, _ = dataset(root, name)
    encoder = Encoder(root / "bge-small-en-v1.5")
    q = encoder.encode(
        [
            "Represent this sentence for searching relevant passages: " + x
            for x in questions.values()
        ]
    )
    d = encoder.encode([docs[i] for i in sorted(docs)])
    return q, d


def compare(root, name, paired):
    docs, questions, dev, test = dataset(root, name)
    q, d = encode_dataset(root, name)
    sparse = BM25(docs)
    rankings = {}
    for i, (qid, question) in enumerate(questions.items()):
        scores = d @ q[i]
        dense = [
            (sparse.ids[j], float(scores[j]))
            for j in np.argsort(-scores, kind="stable")[:100]
        ]
        lexical = sparse.search(question, k=100)
        rankings[qid] = (lexical, dense)

    def score(weight, constant, labels):
        def rank(pair):
            if weight in (0, 1):
                return pair[int(weight)]
            return rrf(pair, constant=constant, weights=[1 - weight, weight], k=20)

        return evaluate(
            labels,
            {i: [doc for doc, _ in rank(rankings[i])[:20]] for i in labels},
            set(docs),
        )

    grid = [
        (score(w, c, dev)[0]["ndcg@10"], w, c)
        for w in [0, 0.25, 0.5, 0.75, 1]
        for c in [10, 60]
    ]
    value, weight, constant = max(grid)
    base, b = score(0, 10, test)
    result, r = score(weight, constant, test)
    learned, lr = learn_fusion(rankings, docs, questions, dev, test)
    scores_only, so = learn_fusion(
        rankings, docs, questions, dev, test, text_features=False
    )
    return dict(
        scores_only=scores_only,
        full_vs_scores_only=paired(
            [so[i]["ndcg@10"] for i in test], [lr[i]["ndcg@10"] for i in test]
        ),
        learned=learned,
        learned_vs_rrf=paired(
            [r[i]["ndcg@10"] for i in test], [lr[i]["ndcg@10"] for i in test]
        ),
        test_queries=len(test),
        development_queries=len(dev),
        dense_weight=weight,
        rrf_constant=constant,
        development_ndcg=value,
        bm25=base,
        selected=result,
        dense=score(1, 10, test)[0],
        ndcg_delta=paired(
            [b[i]["ndcg@10"] for i in test], [r[i]["ndcg@10"] for i in test]
        ),
    )


def fit_fusion(rankings, docs, questions, dev, *, text_features=True):
    """Fit on pooled development candidates. Unjudged candidates are treated as negatives."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .retrieval import tokenize
    from .transforms import STOP

    def design(text, streams):
        sparse, dense = streams
        if not sparse or not dense:
            raise ValueError("Both ranked lists must contain candidates")
        question = [t for t in tokenize(text) if t not in STOP]
        terms = set(question)
        pairs = set(zip(question, question[1:]))
        streams = [
            {doc: (i, s) for i, (doc, s) in enumerate(rank, 1)}
            for rank in (sparse, dense)
        ]
        ids = sorted(set(streams[0]) | set(streams[1]))
        features = []
        for doc in ids:
            v = []
            if text_features:
                toks = tokenize(docs[doc])
                body = [t for t in toks if t not in STOP]
                v = [
                    np.log1p(len(toks)),
                    len(terms.intersection(body)) / max(1, len(terms)),
                    len(terms.intersection(body[:20])) / max(1, len(terms)),
                    len(pairs.intersection(zip(body, body[1:]))) / max(1, len(pairs)),
                ]
            for rank, lookup in zip([sparse, dense], streams):
                pos, score = lookup.get(doc, (len(rank) + 1, rank[-1][1]))
                v.extend(
                    [
                        score,
                        (score - rank[-1][1]) / max(1e-6, rank[0][1] - rank[-1][1]),
                        np.log(pos),
                        1 / (pos + 10),
                    ]
                )
            features.append(v)
        return ids, features

    x, y = [], []
    for qid, labels in dev.items():
        ids, data = design(questions[qid], rankings[qid])
        x.extend(data)
        y.extend(int(labels.get(doc, 0) > 0) for doc in ids)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))
    model.fit(x, y)

    def rank(text, sparse, dense, k=20):
        """Return document IDs for a new query from two descending score lists."""
        if k < 1:
            raise ValueError("k must be positive")
        ids, data = design(text, (sparse, dense))
        order = np.argsort(-model.decision_function(data), kind="stable")
        return [ids[i] for i in order[:k]]

    return rank


def learn_fusion(rankings, docs, questions, dev, test, *, text_features=True):
    if set(dev) & set(test):
        raise ValueError("Evaluation IDs cannot be used to fit fusion")
    rank = fit_fusion(rankings, docs, questions, dev, text_features=text_features)
    predicted = {qid: rank(questions[qid], *rankings[qid]) for qid in test}
    return evaluate(test, predicted, set(docs))
