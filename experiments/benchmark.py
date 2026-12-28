"""Reproduce one release measurement or all of them, with isolated model processes."""

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path

from run import HERE, PROJECTS, ROOT, acquire, configure

configure()

STUDIES = {
    "rank": ["scifact", "fiqa", "bge-small-en-v1.5/", "ms-marco-MiniLM-L-6-v2/"],
    "read": ["squad", "roberta/", "ms-marco-MiniLM-L-6-v2/"],
    "route": PROJECTS["routing"],
    "reuse": PROJECTS["cache"],
    "review": PROJECTS["judge"],
    "registry": PROJECTS["security"],
    "http": [
        "squad",
        "minilm-uncased-squad2/",
        "ms-marco-MiniLM-L-6-v2/",
        *PROJECTS["judge"],
    ],
}


def run(root, name):
    if name == "rank":
        from rerank import compare_rank

        return {k: compare_rank(root, k) for k in ["fiqa", "scifact"]}
    if name == "read":
        from reading import evaluate_reader

        return evaluate_reader(root)
    if name == "route":
        from routing_eval import evaluate_routing

        return evaluate_routing(root)
    if name == "reuse":
        from cache_eval import evaluate_cache

        return evaluate_cache(root)
    if name == "review":
        from review import evaluate_review

        return evaluate_review(root)
    if name == "registry":
        from registry_eval import evaluate_registry

        return evaluate_registry(root)
    if name == "http":
        from load_check import run_load

        return asyncio.run(run_load(root))
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["all", *STUDIES])
    parser.add_argument("--data", type=Path, default=ROOT / ".experiments/data")
    parser.add_argument("--output", type=Path, default=ROOT / ".experiments/release")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.study == "all":
        for name in STUDIES:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                name,
                "--data",
                str(args.data),
                "--output",
                str(args.output),
            ]
            if args.download:
                cmd.append("--download")
            if args.check_inputs:
                cmd.append("--check-inputs")
            subprocess.run(cmd, check=True)
        return
    PROJECTS.update(STUDIES)
    acquire(args.data, args.study, args.download)
    if args.check_inputs:
        print("Verified inputs for", args.study)
        return
    if args.output.resolve().is_relative_to(HERE):
        parser.error("Keep reruns separate from published results")
    result = run(args.data, args.study)
    args.output.mkdir(exist_ok=True, parents=True)
    target = args.output / (args.study + ".json")
    temp = target.with_suffix(".tmp")
    temp.write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(target)
    print("Saved", target)


if __name__ == "__main__":
    main()
