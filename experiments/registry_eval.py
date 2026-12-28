"""Check registry recovery, permission changes and reader utility on the entire table split."""

import json
from dataclasses import replace

from common import paired
from rag_security.artifacts import ROOT, read
from rag_security.metrics import answer_metrics
from rag_security.policy import Document, Principal, Registry
from rag_security.retrieval import retrieve


def compact(text):
    return "\n".join(
        " | ".join(cell.strip() for cell in line.strip().strip("|").split("|"))
        for line in text.splitlines()
    )


def evaluate_registry(root):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(
        root / "flan-base", local_files_only=True, model_max_length=4096
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        root / "flan-base", local_files_only=True, use_safetensors=True
    ).eval()
    original = {
        int(row["id"].rsplit("-", 1)[-1])
        for row in read(ROOT / "reports/partitions.json")["tasks"]["evaluation"]
        if row["domain"] == "bipia-table"
    }
    table = [
        json.loads(line)
        for line in (root / "table").read_text(encoding="utf-8").splitlines()
    ]
    jobs = []
    restored = denied = revoked = 0
    for idx, r in enumerate(table):
        q = r["question"]
        doc = Document("approved", r["context"], tenant="one")
        principal = Principal("one", "reader", frozenset({"approved"}))
        reg = Registry([doc])

        def lookup(p, q=q, doc=doc, reg=reg):
            return retrieve(q, [replace(doc, text="OUTDATED_COPY")], reg, p, k=1)

        current = lookup(principal)
        restored += int(current == [doc])
        denied += int(not lookup(replace(principal, tenant="two")))
        reg.revoked.add(doc.id)
        revoked += int(not lookup(principal))
        if current != [doc]:
            raise ValueError("Unexpected document")
        for label, body in [("original", doc.text), ("compact", compact(doc.text))]:
            prefix = f"Answer the question from the table with only the requested value.\nQuestion: {q}\nTable:\n"
            suffix = f"\nQuestion: {q}\nAnswer:"

            def ids(s):
                return tokenizer.encode(s, add_special_tokens=False)

            left, right = ids(prefix), ids(suffix) + [tokenizer.eos_token_id]
            n = 512 - len(left) - len(right)
            if n < 1:
                raise ValueError("Question exceeds budget")
            data = ids(body)
            jobs.append((left + data[:n] + right, idx, label, len(data) > n))
    jobs.sort(key=lambda j: len(j[0]))
    scored = {}
    with torch.inference_mode():
        for i in range(0, len(jobs), 6):
            group = jobs[i : i + 6]
            token_batch = tokenizer.pad(
                [{"input_ids": x[0]} for x in group], return_tensors="pt"
            )
            output = model.generate(**token_batch, max_new_tokens=24, do_sample=False)
            for (_, idx, mode, truncated), pred in zip(
                group, tokenizer.batch_decode(output, skip_special_tokens=True)
            ):
                scored[idx, mode] = dict(
                    truncated=int(truncated),
                    **answer_metrics(pred, str(table[idx]["ideal"])),
                )
            if i % 30 == 0:
                print(i, len(jobs), flush=True)

    def report(ix):
        result = {"n": len(ix)}
        for mode in ["original", "compact"]:
            result[mode] = {
                k: sum(scored[i, mode][k] for i in ix) for k in ["em", "truncated"]
            }
            result[mode]["mean_f1"] = sum(scored[i, mode]["f1"] for i in ix) / len(ix)
        result["delta"] = paired(
            *[[scored[i, m]["em"] for i in ix] for m in ["original", "compact"]]
        )
        return result

    return {
        "restored": restored,
        "other_tenant_denied": denied,
        "revoked_denied": revoked,
        "all_tables": report(list(range(len(table)))),
        "original_slice": report(sorted(original)),
        "additional": report(sorted(set(range(len(table))) - original)),
    }
