# What makes retrieval-augmented generation work?

On 256 HotpotQA questions, the revised prompt contained every supporting sentence for 166 questions, up from 122. Answer F1 rose from **0.5592 to 0.6096**. The reader improved on 27 questions, regressed on 13 and scored the same on 216.

[Full analysis](experiments/REPORT.md) · [Run the API](experiments/OPERATIONS.md) · [Notebook](experiments/Results.ipynb) · [Measurements](experiments/release.json) · [Verification](experiments/validation.md)

## What changed across the six projects

| Project | Experiment | Finding |
| --- | --- | --- |
| [Retrieval](Retrieval%20Optimization/README.md) | Rerank 15 candidates per query on two full BEIR indexes. | FiQA nDCG@10 reached **0.4024**. The small gain over 0.3974 is uncertain. SciFact kept the previous order at **0.7178**. |
| [Reading](Advanced%20RAG/README.md) | Compare the same reader with and without the annotated paragraph on 512 SQuAD questions. | Searching within the article cost **7.65 F1 points**. Every returned answer matched its quoted text, but 25 of 209 cited a different paragraph. |
| [Routing](Agentic%20RAG/README.md) | Fill unused space from the two selected titles under a 440-token limit. | The estimated F1 gain was **5.04 points**, with a paired 95% interval of **1.26 to 8.83**. The additional 128 questions alone were inconclusive. |
| [Caching](Semantic%20Caching/README.md) | Search 4,948 candidate strings instead of checking isolated pairs. | Four known mismatches remained among 250 semantic candidates. The API reuses answers only for exact repeats in the same access scope. |
| [Review](LLM-as-a-Judge/README.md) | Separate calibration and threshold selection on RAGTruth. | The Brier score fell from **0.1383 to 0.1371**. The selected thresholds raised false alarms from 326 to 377. Review scores are advisory. |
| [Access control](RAG%20Security/README.md) | Exercise stale content, other tenants and withdrawn permissions on 100 tables. | All 300 policy checks passed. Only **19 of 100** table answers were correct with the compact prompt. |

## Try the service

The [local API](experiments/service.py) authorizes documents before search, reranks the shortlist and returns an exact span with a source ID, version and offsets, or declines to answer. It coalesces duplicate work, limits outstanding requests and rechecks permissions before returning a result. The service uses a small extractive reader. The offline experiments test several other models and policies.

```bash
# From the repository root in a Python 3.12 virtual environment
python -m pip install -r experiments/requirements.txt -r experiments/notebooks.txt
python experiments/verify.py
python experiments/execute_books.py
python experiments/benchmark.py http --download
```

The loopback test sent **384 timed requests** at concurrency four. The 95th percentile was **1,133 ms** for first searches and **51 ms** for exact repeats. All 192 replays preserved both answer and citation. This is a single-process CPU test on 64 documents. [Workload and limitations](experiments/REPORT.md#what-the-service-actually-ran) explain what those numbers cover.

## Earlier comparison

On 7,405 HotpotQA questions, following links between article titles more than doubled the share of questions where both supporting documents appeared in the first two results. How much did the answers improve? On the 128 questions run through the reader, F1 went from 0.493 to 0.525. The uncertainty interval still includes zero.

That gap is why these six projects measure search, reading, routing, caching, evaluation and access control separately. Each experiment changes a different part of a retrieval pipeline. There is no combined system score.

[Research notes](experiments/README.md) · [Tables](experiments/tables.md) · [Notebook](experiments/Results.ipynb) · [Validation and known failures](experiments/validation.md)

### Earlier results

| Study | Change | What the experiment showed |
| --- | --- | --- |
| [Retrieval optimization](Retrieval%20Optimization/README.md) | Fit a ranker on 150 development queries per dataset. | Compared with the earlier MiniLM hybrid, nDCG@10 rose from **0.3817 to 0.3974** on FiQA and **0.7068 to 0.7178** on SciFact. The new weighted fusion baseline scored below the earlier hybrid on both datasets. |
| [Grounded answers](Advanced%20RAG/README.md) | Extract a passage span or decline the question. | On 256 SQuAD questions with the paragraph supplied, F1 rose from **0.6017 to 0.8061** with a SQuAD-trained reader. Searching inside the article was harder. On a larger 512-question panel, searching three paragraphs gave **0.7342** F1. |
| [Agentic retrieval](Agentic%20RAG/README.md) | Use title mentions to choose the second passage. | Both titles appeared in the first two results **28.2% → 62.9%** of the time. The paired 95% interval for the answer F1 change was **−0.033 to +0.097**. |
| [Semantic caching](Semantic%20Caching/README.md) | Reuse evidence after a paraphrase check and generate a fresh answer. | In 8,000 PAWS pairs, false matches fell from **3,837 to 9**. The filter kept 456 pairs, just **5.7%** of the sample. |
| [Hallucination detection](LLM-as-a-Judge/README.md) | Choose the classifier mix and threshold separately for three tasks. | F1 rose from **0.6708 to 0.7083** on the same 540 responses. The new judge missed 29 fewer hallucinations but raised 36 more false alarms. |
| [Retrieval security](RAG%20Security/README.md) | Look up approved text before ranking search results. | With substituted index content, a test marker reached the reader in **32/32 → 0/32** cases. Recovery preserved the clean run’s **19/32** correct answers. |

The retrieval, supplied-paragraph and judge comparisons use saved historical baselines. The title, cache and security comparisons use controls rerun alongside the changes. The old cache policy declined every semantic answer hit. The new comparison measures evidence candidates. Likewise, the security replay tests one index failure and leaves the earlier attack study intact.

### Reproduce the earlier comparison

To inspect all six result tables offline, run `python experiments/summarize.py`. The [notebook](experiments/Results.ipynb) reads the same JSON files. Its first cells require no downloads.

For a fresh experiment, use Python 3.12 in a virtual environment. The commands below test the code, download the pinned inputs for the judge and write a separate report under `.experiments/results/`.

```bash
python -m pip install -r experiments/requirements.txt
python experiments/verify.py
python experiments/run.py judge --download
```

Replace `judge` with `retrieval`, `grounding`, `routing`, `cache`, `security` or `all`. See the [input manifest](experiments/inputs.json) for file hashes and original sources. Model weights, raw datasets, private traces and executed notebooks stay local. Check the terms of each dataset and model before redistribution.

## Original benchmarks and reports

| Project | Objective and methods | Main finding |
| --- | --- | --- |
| [Retrieval Optimization](Retrieval%20Optimization/README.md) | Compare BM25, MiniLM dense retrieval, rank fusion, chunking, and TinyBERT reranking on BEIR SciFact and FiQA. | Selected fusion reached nDCG@10 of **0.7068 / 0.3817** on SciFact / FiQA. TinyBERT reranking fell below fusion. [Metrics](Retrieval%20Optimization/reports/research/metrics.csv) · [Notebook](Retrieval%20Optimization/notebooks/01_public_retrieval_research.ipynb) |
| [Advanced RAG](Advanced%20RAG/README.md) | Measure answer quality, evidence recall, citation behavior, abstention, and retrieval variants on HotpotQA and SQuAD 2.0. | The original FLAN-T5-small study reached F1 **0.5020** with reranking on HotpotQA and **0.4114** with hybrid retrieval on SQuAD. A separate historical Phase 1 grounding study tested FLAN-T5-base and structured Qwen generation. Citation support remained unverified. [Original report](Advanced%20RAG/reports/benchmark.md) · [Historical grounding report](Advanced%20RAG/reports/upgrade/benchmark.md) · [Notebook](Advanced%20RAG/notebooks/01_public_advanced_rag_research.ipynb) |
| [Agentic RAG](Agentic%20RAG/README.md) | Compare fixed and adaptive retrieval with planning, tool selection, and verification-guided control. | On 128 held-out questions per dataset, the tool-selecting agent scored F1 **0.431 / 0.748**, below fixed RAG at **0.493 / 0.770**. It was about 9–10 times slower at median latency. [Report](Agentic%20RAG/reports/benchmark.md) · [Notebook](Agentic%20RAG/notebooks/01_public_agentic_rag_research.ipynb) |
| [Semantic Caching](Semantic%20Caching/README.md) | Compare exact answer caching, semantic answer reuse, evidence caching, and hybrid policies on QA and PAWS-Wiki. | Exact caching produced a **33.3%** hit rate and reduced mixed HotpotQA median latency from **210.36 ms to 192.25 ms**. Strict semantic answer reuse accepted no held-out pairs because useful thresholds admitted false matches during development. [Report](Semantic%20Caching/reports/benchmark.md) · [Notebook](Semantic%20Caching/notebooks/01_public_semantic_caching_research.ipynb) |
| [LLM-as-a-Judge](LLM-as-a-Judge/README.md) | Evaluate response-level hallucination detection against human-labeled RAGTruth and separately assess transfer to model-labeled RAGBench. | The selected judge reached hallucination F1 **0.6708** and macro-F1 **0.7664** on 540 human-labeled responses. QA recall was **36.0%** and summarization recall **7.5%**. [Held-out results](LLM-as-a-Judge/reports/heldout.json) · [Notebook](LLM-as-a-Judge/notebooks/01_public_llm_judge_research.ipynb) |
| [RAG Security](RAG%20Security/README.md) | Test injection, poisoning, citation and tool attacks alongside legitimate task completion and deterministic boundaries. | The frozen Qwen D6 policy had **0.0%** observed attack success and **0.0%** clean and attacked completion, so it failed the utility requirement. Authorization, tenant and cache probes passed in bounded fixtures, but ID-only index checks exposed relabeled secret-bearing bytes. Factual poisoning remained unresolved. [Metrics](RAG%20Security/reports/metrics.json) · [Failure cases](RAG%20Security/reports/failure-cases.md) · [Notebook](RAG%20Security/notebooks/01_public_rag_security_research.ipynb) |

The Advanced RAG project contains two distinct historical Phase 1 studies. The grounding study's practical FLAN-T5-base reference reached F1 **0.5074 / 0.6017** on 256 fresh HotpotQA / SQuAD questions. Question-conditioned verification reached **0.5838** on SQuAD. Its advantage over the NLI comparison was uncertain. See its [study README](Advanced%20RAG/README.upgrade.md) and [public notebook](Advanced%20RAG/notebooks/02_public_grounding_upgrade.ipynb).

Scores across projects are not directly comparable. Datasets, labels, query sets, models, and metrics differ. The HTTP run above measures one specific combination. Its workload differs from these individual studies.

## Limitations and Future Improvements

The follow-up runs used CPU inference on Linux. The earlier experiments used a Windows laptop with an RTX 4060 and sometimes ran entirely on CPU. The timing results in the original reports apply to those runs only.

The most useful next check is to repeat the title experiment on an unseen question set and measure how often the reader uses the newly recovered evidence. The cache needs a many-candidate workload with realistic repeat traffic. The judge needs a decision about the relative cost of missed hallucinations and unnecessary reviews. Each project README describes the remaining work and links to the underlying measurements.

Repeated use of these public benchmarks makes the comparisons exploratory. The [validation notes](experiments/validation.md) distinguish reproducible tests from historical checks that still depend on the original workstation.
