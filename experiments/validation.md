# What was verified

The comparison started from GitHub commit [56f77de](https://github.com/shaikanishmib/Retrieval-Augmented-Generation/commit/56f77de7bedbf55e22c8356355d98942b85308dc). The CPU run used Python 3.12.16 on Linux with PyTorch 2.10.0+cpu. The code and the JSON tables are included. Dataset text, model weights, local indexes and original private traces are excluded.

## Release verification

- A fresh export without local datasets passed **245 tests**, skipped four and deselected five under `python experiments/verify.py`. Restoring the public partitions raised the pass count to **257** with four deselected.
- The 65 experiment tests cover 30 earlier component checks, 27 API and service checks and eight measurement checks. [Measurement tests](test_results.py) verify denominators, selection rules, consistency of paired estimates, access decisions and cache isolation. They do not impose a universal accuracy threshold.
- All eight output-free notebooks passed format and source checks and ran in IPython with `python experiments/execute_books.py --in-process`. This executes the current analysis from saved aggregates. Model reruns and historical workstation cells are opt-in. The historical cells depend on original local files and may write reports.
- All seven benchmark commands passed the input check. The 384-request [HTTP test](REPORT.md#what-the-service-actually-ran) exercised the real server on loopback. A separate command-line launch using the example registry and review scorer rejected a missing credential and returned identical answers and offsets on a miss and a hit. Docker was unavailable, so the image build remains unverified.
- The historical profile passed **291 tests**, failed **22** and skipped **four**. The failures are retained below. Results from the three overlapping profiles must be read separately.

## Checks on the public data

Run from the repository root after installing the dependencies. The optional restoration step writes local files in ignored project data directories. It rejects different existing files and checks the original archive and partition fingerprints. It also downloads SQuAD training data and the original SciFact archive in addition to the study inputs it needs.

```bash
python experiments/restore_partitions.py --download
python experiments/verify.py --with-data
```

| Project | Public checks passed | Passes in full run | Historical failures | Skipped in full run |
| --- | ---: | ---: | ---: | ---: |
| Retrieval optimization | 31 | 34 | 0 | 0 |
| Advanced RAG | 42 | 50 | 12 | 2 |
| Agentic RAG | 40 | 55 | 3 | 0 |
| Semantic caching | 42 | 42 | 2 | 0 |
| Hallucination judge | 12 | 12 | 3 | 0 |
| RAG security | 25 | 33 | 2 | 2 |
| Component, API and measurement checks | 65 | 65 | 0 | 0 |
| Total | 257 | 291 | 22 | 4 |

The public checks are a subset of the full run. The counts must not be added together. The public profile includes the six new components and the listed portable Phase 1 tests. The offline version without restored inputs skips additional data checks. Inspect [verify.py](verify.py) for the exact selection. The original assertions and saved report hashes remain in place. A temporary-directory fix in the retrieval test configuration makes fresh checkouts usable.

## Historical audit

`python experiments/verify.py --historical` runs all original test modules, including the advanced upgrade suite, and the new regression tests. The full run remains red. The following conditions affect reproduction.

- **Advanced RAG** requires original experiment traces, review manifests, generated score files, model folders and executed notebooks. The older preservation hashes already differed from the published snapshot.
- **Agentic RAG** depends on the old Windows preservation paths, an executed notebook and generation manifests. Actual sampled rows passed the stored identity check.
- **Caching** expects an executed notebook and the original source and trace identity.
- **Judge** expects its earlier source fingerprint, an old local NLI checkpoint and an executed notebook. The source fingerprint changed with the new judge. The old check still detects that change.
- **Security** checks frozen source bytes and a locally trained detector. The published freeze also differed on this Linux checkout before the changes.

Fresh reruns use [inputs.json](inputs.json) and the new results directory. They never overwrite old freezes. Use a separate checkout of the original commit and the original workstation artifacts for an exact historical audit.

## Interpretation

- Confidence intervals are percentile intervals over 2,000 paired resamples. Units are queries for BEIR, questions for HotpotQA, articles for SQuAD and source IDs for RAGTruth. Intervals describe those samples, without adjustments for repeated comparisons.
- Repeated evaluation of public benchmarks makes these exploratory findings. An independent evaluation would be needed before claiming generalization to other data or models.
- SQuAD and HotpotQA use the repository's normalized answer scoring. The retrieval result is nDCG@10 under the original BEIR scoring function. Cache precision refers to accepted paraphrase labels. Security exposure means the marker reached the reader. These quantities answer different questions.
- The new judge was rerun using the command-line runner with identical aggregate results. Rechecking the SciFact ranker from the saved embeddings also reproduced the original follow-up output. The title-routing evaluation reproduced its full aggregate results after deterministic score ordering.
