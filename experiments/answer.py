"""Extract a short answer from one UTF-8 passage and print the original offsets."""

import argparse
import json
from pathlib import Path

from run import FILES, HERE, ROOT, acquire, check, configure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("passage", type=Path)
    parser.add_argument("question")
    parser.add_argument("--data", type=Path, default=ROOT / ".experiments" / "data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    configure()
    from advanced_rag.span_reader import Reader

    text = args.passage.read_bytes().decode("utf-8")
    if not text.strip() or not args.question.strip():
        parser.error("The passage and question must be nonempty.")
    if len(text) > 100000 or len(args.question) > 512:
        parser.error(
            "Use at most 100,000 passage characters and 512 question characters."
        )
    if args.download:
        acquire(args.data, "grounding", True)
    else:
        for name, record in FILES.items():
            if name.startswith("minilm-uncased-squad2/"):
                check(args.data / name, record)
    model = Reader(args.data / "minilm-uncased-squad2")
    if len(model.tokenizer.encode(args.question)) > 192:
        parser.error("The question exceeds the supported token budget.")
    row = {
        "id": "query",
        "source": args.passage.name,
        "question": args.question,
        "text": text,
    }
    span = model.predict([row])["query"]
    threshold = args.threshold
    if threshold is None:
        threshold = json.loads((HERE / "results" / "grounding.json").read_text())[
            "passage"
        ]["threshold"]
    answer = span.answer(threshold)
    print(
        json.dumps(
            {
                "answer": answer or None,
                "source": span.source if answer else None,
                "offsets": [span.start, span.end] if answer else None,
                "margin": span.margin,
                "threshold": threshold,
            },
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
