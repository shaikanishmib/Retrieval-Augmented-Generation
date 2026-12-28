"""Run one or all six follow-up studies. Downloads must be explicitly requested."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FILES = json.loads((HERE / "inputs.json").read_text())
PROJECTS = {
    "retrieval": ["scifact", "fiqa", "bge-small-en-v1.5/"],
    "grounding": ["squad", "minilm-uncased-squad2/"],
    "routing": ["hotpot", "flan-base/"],
    "cache": ["dev", "test", "train", "bge-small-en-v1.5/"],
    "judge": ["source_info.jsonl", "response.jsonl"],
    "security": ["table", "flan-base/"],
}


def configure():
    for d in sorted(ROOT.glob("*/src")):
        sys.path.insert(0, str(d))
    os.environ.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        RAYON_NUM_THREADS="2",
    )


def check(path, record):
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Wrong size: {path}")
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Unexpected digest: {path}")


def acquire(root, study, download):
    for name, record in FILES.items():
        if not any(
            name == part or (part.endswith("/") and name.startswith(part))
            for part in PROJECTS[study]
        ):
            continue
        dest = root / name
        if not dest.is_file():
            if not download:
                raise FileNotFoundError(
                    f"{dest} is missing. Use --download to acquire the pinned inputs."
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            print("Downloading", name, flush=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                part = Path(tmp) / "download"
                with urlopen(record["url"], timeout=240) as src, part.open("wb") as out:
                    shutil.copyfileobj(src, out)
                check(part, record)
                part.replace(dest)
        check(dest, record)


def execute(root, study):
    from common import paired

    if study == "retrieval":
        from rag_data.bge import compare

        return {name: compare(root, name, paired) for name in ["scifact", "fiqa"]}
    if study == "grounding":
        from advanced_rag.span_reader import article_comparison, compare

        return {
            "passage": compare(root, paired),
            "article": article_comparison(root, paired),
        }
    if study == "routing":
        from agentic_rag.bridge import answer_comparison, compare

        return {
            "retrieval": compare(root, paired),
            "answers": answer_comparison(root, paired),
        }
    if study == "cache":
        from semantic_cache.equivalence import fit, replay

        gate, report = fit(root)
        report["lookup"] = replay(root, gate)
        return report
    if study == "judge":
        from llm_judge.evidence_judge import compare

        return compare(root)
    if study == "security":
        from rag_security.recovery import compare

        return compare(root)
    raise KeyError(study)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["all", *PROJECTS], nargs="?", default="all")
    parser.add_argument("--data", type=Path, default=ROOT / ".experiments" / "data")
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".experiments" / "results"
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.study == "all":
        for name in PROJECTS:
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
    configure()
    acquire(args.data, args.study, args.download)
    if args.check_inputs:
        print(args.study, "inputs verified")
        return
    result = execute(args.data, args.study)
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / (args.study + ".json")
    temp = path.with_suffix(".json.tmp")
    temp.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)
    print("Saved", path)


if __name__ == "__main__":
    main()
