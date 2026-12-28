"""Optional data-only checks against the earlier published partition fingerprints."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from run import FILES, ROOT, acquire, configure


def save(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Won’t replace different data at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(content)


def save_json(path, data):
    save(path, json.dumps(data, ensure_ascii=False).encode("utf8"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def restore(data, download):
    import pyarrow.parquet as pq
    from agentic_rag import data as agent
    from llm_judge import data as judge
    from llm_judge.artifacts import digest as judge_hash
    from semantic_cache import data as cache

    retrieval = ROOT / "Retrieval Optimization"
    advanced = ROOT / "Advanced RAG"
    beir = read(retrieval / "sources.lock.json")
    train = read(agent.ROOT / "sources.lock.json")[1]
    # The experiment runner never needs these extra training and provenance inputs.
    from run import PROJECTS

    FILES["scifact-original"] = beir[1]
    FILES["squad-train"] = train
    PROJECTS["partitions"] = [
        "scifact",
        "fiqa",
        "scifact-original",
        "squad",
        "squad-train",
        "hotpot",
        "test",
        "dev",
        "source_info.jsonl",
        "response.jsonl",
    ]
    acquire(data, "partitions", download)
    sys.path.insert(0, str(retrieval / "scripts"))
    from acquire import safe_extract

    raw = retrieval / "data/raw"
    for item in beir:
        path = raw / item["filename"]
        save(path, (data / item["name"]).read_bytes())
        if item["name"] != "scifact-original" and not (raw / item["name"]).exists():
            safe_extract(path, raw, item["name"])

    rows = pq.read_table(data / "hotpot").to_pylist()
    for row in rows:
        row["_id"] = row.pop("id")
        row["context"] = list(zip(row["context"]["title"], row["context"]["sentences"]))
        row["supporting_facts"] = list(
            zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"])
        )
    hot = json.dumps(rows, ensure_ascii=False).encode("utf-8")
    if (
        hashlib.sha256(hot).hexdigest()
        != read(advanced / "sources.lock.json")[0]["sha256"]
    ):
        raise ValueError("HotpotQA conversion differs from published data")
    del rows
    save(advanced / "data/raw/squad.json", (data / "squad").read_bytes())
    save(advanced / "data/raw/hotpot.json", hot)
    for module, loader, field in [
        (agent, agent.load_rows, "hash"),
        (cache, cache.load_qa, "sha256"),
    ]:
        save(module.ROOT / "data/raw/hotpot.json", hot)
        save(
            module.ROOT / "data/raw/squad-train.json",
            (data / "squad-train").read_bytes(),
        )
        reports = read(module.ROOT / "reports/data-validation.json")
        reports = reports.get("datasets", reports)
        for name in ["hotpot", "squad"]:
            records = {r["id"]: r for r in loader(name)}
            out = {}
            for split, info in reports[name]["partitions"].items():
                out[split] = [records[i] for i in info["ids"]]
                if module.digest(out[split]) != info[field]:
                    raise ValueError(
                        f"Partition mismatch in {module.ROOT} {name} {split}"
                    )
            save_json(module.ROOT / f"data/partitions/{name}.json", out)
            del records
        print("Verified QA partitions for", module.ROOT.name)
    out = {}
    for split, source in [("development", "dev"), ("evaluation", "test")]:
        info = reports["paws-" + split]
        records = {r["id"]: r for r in pq.read_table(data / source).to_pylist()}
        out[split] = [records[i] for i in info["ids"]]
        if cache.digest(out[split]) != info["sha256"]:
            raise ValueError("PAWS split mismatch")
    save_json(cache.ROOT / "data/partitions/paws.json", out)
    parts, _ = judge.partition(
        judge.load_raw(data), read(judge.ROOT / "configs/study.json")
    )
    info = read(judge.ROOT / "reports/data-validation.json")
    for split, rows in parts.items():
        if judge_hash(rows) != info["partitions"][split]["identity"]:
            raise ValueError("Judge split mismatch")
        save_json(judge.ROOT / f"data/partitions/{split}.json", rows)
    print("Verified PAWS and RAGTruth partitions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / ".experiments" / "data")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    configure()
    restore(args.data, args.download)
