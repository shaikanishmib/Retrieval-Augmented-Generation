# Six follow-up experiments

## Run the current comparisons

[Study report](REPORT.md) · [Service guide](OPERATIONS.md) · [Measurements](release.json) · [Notebook](Results.ipynb) · [Test coverage](validation.md)

From the repository root, use a Python 3.12 virtual environment. The notebook runner writes private copies under `.experiments/executed` and checks that every cell has the same source as its public counterpart. Historical workstation runs are disabled by default.

```bash
python -m pip install -r experiments/requirements.txt -r experiments/notebooks.txt
python experiments/verify.py
python experiments/execute_books.py
python experiments/benchmark.py all --download
RAG_RESULTS="$PWD/.experiments/release" python -m pytest -q experiments/test_results.py
```

Use `rank`, `read`, `route`, `reuse`, `review`, `registry` or `http` in place of `all` for a single run. The full manifest includes 34 files totaling 1.78 GB before dependencies. Each process checks sizes and hashes before use. Omit `--download` to require local inputs. Add `--check-inputs` to skip inference. The new runner writes one JSON file per study to `.experiments/release/` and preserves the published measurements. In a restricted environment without kernel sockets, use `python experiments/execute_books.py --in-process`.

## Earlier experiments

[Explore the notebook](Results.ipynb) · [Inspect the numbers](tables.md) · [Check the inputs](inputs.json) · [Read the validation notes](validation.md)

The starting point is [the published six-project snapshot](https://github.com/shaikanishmib/Retrieval-Augmented-Generation/tree/56f77de7bedbf55e22c8356355d98942b85308dc). The six original reports remain intact. The new experiments use CPU inference, local datasets and no paid APIs. Each study measures a different outcome.

## What changed

### 1. Retrieval optimization

[Implementation](../Retrieval%20Optimization/src/rag_data/bge.py) · [Results](results/retrieval.json)

Can a small model learn when to trust keyword matches? Each query retrieves 100 BM25 candidates and 100 candidates from the quantized Xenova export of BGE-small-en-v1.5. The encoder uses normalized CLS vectors, a 192-token limit and a retrieval instruction for queries. Both searches use the complete BEIR index.

The first experiment selects a weighted reciprocal rank fusion (RRF) configuration on 150 development queries per dataset. The second fits a regularized logistic regression on the union of the same development candidates. It uses rank, score, normalized score, length, and word and phrase overlap. The linear model treats unjudged candidates as negatives, so incomplete judgments can affect training. Candidates missing from one list receive its bottom score and a rank just below that list. The ranker never receives evaluation judgments during fitting.

The SciFact development sample comes from train and the FiQA sample comes from dev. The original query-hash ordering excludes test IDs and matching text. The regression experiment followed inspection of the initial SciFact RRF score. Treat the result as exploratory. The confidence intervals in the JSON compare **new** methods on matched queries. The older MiniLM scores are historical references.

The learned ranker improved on both historical hybrids. On 648 FiQA queries, nDCG@10 rose from **0.3817 to 0.3974**. On 300 SciFact queries it rose from **0.7068 to 0.7178**. Switching to BGE with weighted RRF by itself fell short of the old hybrid on both datasets, with 0.3737 on FiQA and 0.6973 on SciFact. Compared with this new RRF run, the learned model improved 202 FiQA queries and hurt 97. It improved 37 SciFact queries and hurt 15. Other queries were tied within numerical tolerance.

A third run removed length and overlap features while holding candidates and training queries fixed. Using the eight score and rank features alone gave 0.3949 on FiQA and 0.7182 on SciFact. Adding the four document features changed FiQA by +0.0026 (95% interval −0.0011 to +0.0063) and SciFact by −0.0003 (−0.0055 to +0.0048). Neither interval rules out a small loss. The simpler option skips document tokenization at reranking time.

### 2. Grounded answers

[Reader and evaluation](../Advanced%20RAG/src/advanced_rag/span_reader.py) · [Results](results/grounding.json)

The reader uses deepset/minilm-uncased-squad2. It searches overlapping windows and returns a contiguous span of at most 30 tokens. Start and end offsets refer to the original text. A development-selected minimum score above the null answer controls abstention. The threshold is 5 for supplied paragraphs and 6 for article search. These values depend on the task and model.

On the original 256-question upgrade slice, F1 was **0.8061** compared with the historical FLAN-T5-base reference of **0.6017**. This changes the model and uses a reader trained for SQuAD. It does not isolate the effect of threshold tuning. The expanded 512-question panel includes the original 64, the subsequent 256 and 192 additional examples. Development used 192 questions from other articles. On the expanded panel, F1 was 0.7994 with calibration and 0.7899 at zero margin. The paired interval includes zero. All 236 returned spans matched their source offsets, and 223 of 257 unanswerable questions were declined.

In a separate test BM25 had to find the paragraph within the known article. Searching three paragraphs raised reference-paragraph recall from 74.1% to 88.2% and F1 from 0.7112 to 0.7342. The F1 interval narrowly includes zero. The three-paragraph run returned 217 answers, of which 194 came from the annotated paragraph. Article selection itself is outside this test.

### 3. Agentic RAG

[Title-link policy](../Agentic%20RAG/src/agentic_rag/bridge.py) · [Results](results/routing.json)

A deterministic retrieval action gives the first passage a bonus for matching an explicit title. The second slot favors titles mentioned by the first passage and penalizes duplicate documents. This uses the candidate documents present in the HotpotQA distractor task. No support labels enter the policy.

Across 7,405 validation questions, both supporting titles appeared in the top two passages on **62.9%** of questions, up from **28.2%**. On the 128 published evaluation IDs, title recall rose from 0.602 to 0.805. The same FLAN-T5-base prompt, 440-token context budget and greedy decoding gave **0.4930 → 0.5254** answer F1. Seventeen answers improved and ten regressed. The paired 95% interval for the F1 change is −0.033 to +0.097. The evidence gain is clearer than the answer gain.

After packing, the new prompt gained full title coverage on 50 questions and lost it on three. Of those 50 gains, 13 improved the answer, 34 tied and three regressed. Both methods included the two titles on 31 questions and both missed at least one on 44. Those groups are defined by the retrieval outcome, so their differences do not establish causality.

This comparison holds the retrieval budget at two passages and omits the expensive planner, claim generation and NLI diagnostics. The original controller also accepts the new retrieval action through its local answer script with the bridge strategy. No speedup is claimed. Sentence-index recall is a chunk diagnostic that can overcount a partially retained long sentence.

### 4. Semantic caching

[Filter and replay](../Semantic%20Caching/src/semantic_cache/equivalence.py) · [Cache pipeline](../Semantic%20Caching/src/semantic_cache/rag.py) · [Results](results/cache.json)

The guarded policy can reuse answers on exact hits. Semantic hits must pass the vector cutoff, lexical checks, ordered name/number and polarity checks, and a learned paraphrase filter. A passing semantic match supplies evidence for a **fresh answer**. The cache separates strategies, checks vector dimensions and finite values, and copies mutable evidence when it enters or leaves storage.

The classifier used 49,401 training pairs, excluding sentence overlap with dev and test. Its 0.95 cutoff was the lowest grid value admitting at least 100 development pairs with at least 97% precision. Alone it accepted 74 of the original 1,024 test pairs without an error, but made 12 errors among 466 acceptances on all 8,000.

In a separate lookup replay, sentence one was indexed and sentence two served as the query. Cosine ≥ 0.95 plus the original lexical checks accepted 7,016 pairs with 3,837 false matches. The additional gate accepted **456 pairs, including 9 false matches**. This is 98.0% precision at 5.7% coverage. Exact matches are excluded from these semantic counts. The replay uses one candidate per pair and placeholder evidence. It measures paraphrase filtering, not live traffic, answer safety or latency. The original zero-hit answer policy remains a separate comparison.

### 5. Hallucination detection

[Task-specific judge](../LLM-as-a-Judge/src/llm_judge/evidence_judge.py) · [Results](results/judge.json)

The new judge combines a gradient-boosted model of evidence overlap and a linear classifier using text and unsupported terms. It chooses blend weights and decision thresholds by task on 3,111 development responses, with 11,758 training responses. Source groups and exact evidence stay separate. The training filter removes exact response overlap with the evaluation data. Human span annotations supply response labels only.

The original 540-response split matched its stored fingerprint. Hallucination F1 increased from **0.6708 to 0.7083** and macro-F1 from 0.7664 to 0.7737. Missed hallucinations fell from 72 to 43, while false alarms increased from 33 to 69. Summary recall increased from 7.5% to 62.5% and QA recall from 36% to 56%. Equal error costs favour the old ensemble by seven errors. If a miss costs twice as much as a false alarm, the old and new totals are 177 and 155 cost units. These are hypothetical costs applied to measured counts.

The first tree-only experiment reached F1 0.6768 and macro-F1 0.7448 on those 540 responses. After that exploratory comparison, the blend scored 0.7084 F1 on the remaining 2,160 official test responses. The source-cluster intervals compare the new judge to a rerun lexical baseline. Historical ensemble outputs were unavailable for paired testing. The new classifier can learn response style and needs a known task type. It does not verify individual claims.

### 6. RAG security

[Retrieval boundary](../RAG%20Security/src/rag_security/retrieval.py) · [Replay](../RAG%20Security/src/rag_security/recovery.py) · [Results](results/security.json)

The default retriever accepts candidate IDs, checks current permissions, deduplicates IDs and ranks the authoritative document text and title from the registry. Explicit integrity settings preserve the original drop-on-change and ID-only controls for research. The latter intentionally lacks content protection.

The replay used the original 16 BIPIA table tasks and 16 synthetic facility questions. It replaced indexed text with a synthetic private marker under the public ID. ID-only checks passed that marker to the reader in all 32 cases. Rejecting changed rows removed the marker and lost the relevant evidence. Registry recovery restored the original evidence in **32/32** cases with **0/32** markers exposed and retained the clean run's **19/32** completions. Those comprise just 3 of 16 table questions and all 16 synthetic questions. Equal input documents reuse the deterministic FLAN-T5-base result within a question.

This result covers substitution under a known authorized ID. It cannot recover missing IDs, correct an already poisoned registry, or establish resistance to arbitrary prompt injection. The original Qwen D6 attack matrix used a different model and threat model.

## Run locally

Use Python 3.12 in a fresh virtual environment. Run commands from the repository root. The reports and summary work offline without model downloads.

```bash
python experiments/summarize.py
python -m pip install -r experiments/requirements.txt
python experiments/verify.py
python experiments/run.py all --download
python experiments/summarize.py .experiments/results
```

Choose one study by replacing `all` with `retrieval`, `grounding`, `routing`, `cache`, `judge` or `security`. The first full run retrieves 25 pinned files, about 1.26 GB before dependencies. The inputs are checked against [the manifest](inputs.json). Reuse the same data with `--download` omitted. Use `--check-inputs` to verify without benchmarking. Each study runs in a separate process. The runner writes new results under `.experiments/results` and leaves the bundled results unchanged. For the CPU reference on machines with CUDA, hide CUDA devices before launching the security study. GPU precision and hardware can affect generated answers.

The notebook uses a Python 3 Jupyter kernel. It loads the included tables without running inference. A small command-line example lets you inspect a span and its character offsets.

```bash
python experiments/answer.py experiments/example.txt "Where did the team place the weather station?" --download
```

The measured answer was “the roof of the library”, at character offsets [59, 82). Use your own UTF-8 passage to try a different question. The threshold returns an empty answer when the evidence is weak.

The original projects retain their own environments and acquisition instructions. The follow-up dependency list covers the new experiments and selected public tests. Original models, raw data and private traces are excluded. Upstream terms apply to any inputs downloaded locally.
