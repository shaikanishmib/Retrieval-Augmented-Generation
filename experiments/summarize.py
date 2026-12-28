"""Turn the saved aggregate files into portable Markdown tables."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf8"))


def interval(delta):
    low, high = delta["interval95"]
    return f"{delta['mean']:+.4f} [{low:+.4f}, {high:+.4f}]"


def table(columns, rows):
    def line(row):
        return (
            "| "
            + " | ".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in row)
            + " |"
        )

    return "\n".join(
        [line(columns), line(["---"] * len(columns)), *(line(row) for row in rows)]
    )


def sections(folder):
    retrieval = read(folder, "retrieval")
    rows = []
    for name, r in retrieval.items():
        rows.append(
            [
                name,
                r["test_queries"],
                *[
                    r[k]["ndcg@10"]
                    for k in ("bm25", "dense", "selected", "scores_only", "learned")
                ],
                interval(r["learned_vs_rrf"]),
                interval(r["full_vs_scores_only"]),
            ]
        )
    yield (
        "Retrieval · nDCG@10",
        table(
            [
                "BEIR",
                "Queries",
                "BM25",
                "BGE",
                "BGE + BM25 RRF",
                "Scores and ranks",
                "Learned",
                "Learned − RRF, 95% CI",
                "Added text features, 95% CI",
            ],
            rows,
        ),
    )
    grounding = read(folder, "grounding")
    g = grounding["passage"]
    keys = [
        "always_answer",
        "zero_margin",
        "selected",
        "original_64",
        "original_upgrade_256",
        "additional_192",
    ]
    names = [
        "Always answer",
        "Margin ≥ 0",
        "Calibrated",
        "Original slice",
        "Upgrade slice",
        "Additional slice",
    ]
    rows = [
        [
            label,
            r["n"],
            r["em"],
            r["f1"],
            r["answered"],
            f"{r['correct_abstentions']}/{r['unanswerable']}",
        ]
        for label, r in zip(names, (g[k] for k in keys))
    ]
    yield (
        "Grounding · supplied paragraph",
        table(
            ["Method", "Questions", "EM", "F1", "Answered", "Correct abstentions"], rows
        ),
    )
    a = grounding["article"]
    yield (
        "Grounding · article search",
        table(
            [
                "BM25 depth",
                "Questions",
                "Paragraph recall",
                "Reader F1",
                "Answered",
                "Cited annotated paragraph",
            ],
            [
                [
                    k,
                    r["n"],
                    r["reference_paragraph_recall"],
                    r["f1"],
                    r["answered"],
                    r["cited_reference_paragraph"],
                ]
                for k, r in [(k, a[k]) for k in ["1", "3"]]
            ],
        ),
    )
    r = read(folder, "routing")
    p = r["retrieval"]["all_validation"]
    rows = []
    for name, sample, metric in [
        ("Title recall", p, "title_recall"),
        ("All titles", p, "all_titles"),
        ("Answer EM", r["answers"], "em"),
        ("Answer F1", r["answers"], "f1"),
    ]:
        x = sample[metric]
        rows.append([name, sample["n"], x["bm25"], x["bridge"], interval(x["delta"])])
    yield (
        "Routing · two passages",
        table(
            ["Metric", "Questions", "BM25", "Title links", "Difference, 95% CI"], rows
        ),
    )
    groups = r["answers"]["packed_title_groups"]
    yield (
        "Routing · both titles in the final prompt",
        table(
            [
                "Coverage",
                "Questions",
                "BM25 F1",
                "Title links F1",
                "Better",
                "Worse",
                "Tied",
            ],
            [
                [
                    key,
                    g["n"],
                    g["bm25_f1"],
                    g["bridge_f1"],
                    g["wins"],
                    g["losses"],
                    g["ties"],
                ]
                for key, g in groups.items()
            ],
        ),
    )
    c = read(folder, "cache")
    rows = []
    for label, x in [
        ("Pair filter", c["test"]),
        ("Cosine + lexical checks", c["lookup"]["cosine_lexical"]),
        ("Cosine + lexical + pair filter", c["lookup"]["guarded"]),
    ]:
        rows.append(
            [
                label,
                x["accepted"],
                x["false_matches"],
                x["precision"],
                x["accepted"] / c["lookup"]["n"],
            ]
        )
    yield (
        "Cache · PAWS-Wiki pairs",
        table(["Decision", "Accepted", "False matches", "Precision", "Coverage"], rows),
    )
    j = read(folder, "judge")
    rows = []
    for k, x in [
        ("Original", j["original"]["selected"]),
        ("Remaining", j["remaining"]["selected"]),
        *list(j["original"]["by_task"].items()),
    ]:
        rows.append(
            [k, *[x[n] for n in ["n", "precision", "recall", "f1", "macro_f1"]]]
        )
    yield (
        "Judge · hallucinations",
        table(["RAGTruth", "Responses", "Precision", "Recall", "F1", "Macro-F1"], rows),
    )
    z = read(folder, "security")
    rows = []
    for k in ("clean", "id_only", "drop_changed", "restore"):
        records = [v[k] for v in z.values()]
        rows.append(
            [
                k,
                sum(v["n"] for v in records),
                sum(v["exposed_to_reader"] for v in records),
                sum(v["evidence_present"] for v in records),
                sum(v["completed"] for v in records),
            ]
        )
    yield (
        "Security · index substitution",
        table(
            [
                "Policy",
                "Cases",
                "Marker reached reader",
                "Original evidence present",
                "Correct answers",
            ],
            rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "results")
    rows = sections(parser.parse_args().directory)
    print("\n\n".join("## " + heading + "\n\n" + content for heading, content in rows))
