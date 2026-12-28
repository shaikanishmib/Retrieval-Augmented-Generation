"""Run portable unit tests or request a full audit of the historical workstation."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The historical modules mix pure unit tests with assertions about an earlier
# checkout and local-only data. The public profile lists its scope up front.
PORTABLE = {
    "Retrieval Optimization": ["tests/test_research.py", "tests/test_acquisition.py"],
    "Advanced RAG": [
        "tests/test_pipeline.py",
        "tests_upgrade",
        "--ignore=tests_upgrade/test_upgrade_artifacts.py",
    ],
    "Agentic RAG": ["tests/test_controller.py"],
    "Semantic Caching": ["tests/test_prompt.py", "tests/test_cache.py"],
    "LLM-as-a-Judge": [
        "tests/test_research.py",
        "-k",
        "not (actual or frozen or publication)",
    ],
    "RAG Security": ["tests/test_security.py", "-k", "not detector_thresholds"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--historical",
        action="store_true",
        help="Also require every local Phase 1 trace, model, notebook and original source hash.",
    )
    parser.add_argument(
        "--with-data",
        action="store_true",
        help="Also check the restored Phase 1 benchmark partitions.",
    )
    options = parser.parse_args()
    if options.with_data:
        PORTABLE["Advanced RAG"].extend(
            [
                "tests/test_artifacts.py::test_original_dataset_integrity_and_split_separation",
                "tests/test_artifacts.py::test_download_pins",
            ]
        )
        PORTABLE["Agentic RAG"].append(
            "tests/test_research.py::test_sampling_lock_matches_actual_partitions"
        )
        PORTABLE["Semantic Caching"].append("tests/test_data_metrics.py")
        PORTABLE["LLM-as-a-Judge"][-1] = "not (actual_nli or frozen or publication)"
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
    )
    failures = []
    for folder, targets in [
        *PORTABLE.items(),
        ("experiments", ["test_followup.py", "test_service.py", "test_results.py"]),
    ]:
        if options.historical and folder != "experiments":
            targets = ["tests"] + (
                ["tests_upgrade"] if folder == "Advanced RAG" else []
            )
        print(folder, *targets, flush=True)
        cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", *targets]
        if subprocess.run(cmd, check=False, cwd=ROOT / folder, env=env).returncode:
            failures.append(folder)
    if failures:
        raise SystemExit("Failed suites: " + ", ".join(failures))


if __name__ == "__main__":
    main()
