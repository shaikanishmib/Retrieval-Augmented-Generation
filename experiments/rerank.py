"""Measure a second-stage cross-encoder without changing the candidate generator."""

import numpy as np
from common import paired


class CrossEncoder:
    def __init__(self, root, threads=2):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = root / "ms-marco-MiniLM-L-6-v2"
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=192)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.model = ort.InferenceSession(
            str(folder / "model_quantized.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def score(self, pairs):
        order = sorted(range(len(pairs)), key=lambda i: sum(map(len, pairs[i])))
        result = np.empty(len(pairs))
        for j in range(0, len(order), 24):
            ix = order[j : j + 24]
            tokens = self.tokenizer.encode_batch([pairs[i] for i in ix])
            fields = {
                "input_ids": "ids",
                "attention_mask": "attention_mask",
                "token_type_ids": "type_ids",
            }
            inputs = {
                x.name: np.asarray(
                    [getattr(t, fields[x.name]) for t in tokens], dtype=np.int64
                )
                for x in self.model.get_inputs()
            }
            result[ix] = self.model.run(None, inputs)[0].ravel()
            if len(order) > 24 and j % 1200 == 0:
                print("Scoring pairs", j, len(order), flush=True)
        if not np.all(np.isfinite(result)):
            raise ValueError("Invalid cross-encoder score")
        return result


def blend(ids, values, weight):
    # Preserve the original order beyond the rerank depth.
    n = len(values)
    rank = np.argsort(np.argsort(-np.asarray(values), kind="stable"), kind="stable")
    combined = (1 - weight) / (np.arange(n) + 10) + weight / (rank + 10)
    return [ids[i] for i in np.argsort(-combined, kind="stable")] + ids[n:]


def compare_rank(root, name, embeddings=None):
    from rag_data.bge import dataset, encode_dataset, fit_fusion
    from rag_data.retrieval import BM25, evaluate

    docs, questions, dev, test = dataset(root, name)
    q, d = encode_dataset(root, name) if embeddings is None else embeddings
    sparse = BM25(docs)
    lists = {}
    for i, (qid, query) in enumerate(questions.items()):
        scores = d @ q[i]
        dense = [
            (sparse.ids[j], float(scores[j]))
            for j in np.argsort(-scores, kind="stable")[:100]
        ]
        lists[qid] = (sparse.search(query, k=100), dense)
    rank = fit_fusion(lists, docs, questions, dev)
    ids = {i: rank(questions[i], *lists[i], k=20) for i in questions}
    cross = CrossEncoder(root)

    def rerank(split):
        pairs = [(questions[i], docs[j]) for i in split for j in ids[i][:15]]
        scores = cross.score(pairs).reshape(len(split), 15)
        return {i: v for i, v in zip(split, scores)}

    pool = set(docs)

    def measure(split, values, w):
        return evaluate(split, {i: blend(ids[i], values[i], w) for i in split}, pool)

    validation = rerank(dev)
    grid = [0, 0.25, 0.5, 0.75, 1]
    development = [measure(dev, validation, w)[0]["ndcg@10"] for w in grid]
    weight = grid[int(np.argmax(development))]
    scores = rerank(test)
    base, b = measure(test, scores, 0)
    chosen, c = measure(test, scores, weight)
    return {
        "queries": len(test),
        "depth": 15,
        "weights": grid,
        "dev_ndcg": development,
        "chosen_weight": weight,
        "base": base,
        "cross_only": measure(test, scores, 1)[0],
        "selected": chosen,
        "delta": paired(
            [b[i]["ndcg@10"] for i in test], [c[i]["ndcg@10"] for i in test]
        ),
    }
