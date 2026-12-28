# Where the pipeline loses correct answers

An answer can quote a source word for word and still be wrong. On the article-search test, all 209 returned answers matched the cited text. Twenty-five came from a different paragraph than the one annotated in SQuAD. In a separate table experiment, the retrieval policy restored every approved document and the reader still missed 81 questions out of 100.

The six studies below measure those failure modes separately. The [HTTP workload](#what-the-service-actually-ran) tests a specific combination of the components. [Raw aggregates](release.json), [input hashes and sources](inputs.json), [notebook](Results.ipynb) and [reproduction commands](README.md) accompany the results.

## 1. The first ranking often survives a second pass

[Ranking code](rerank.py) · [Study notebook](../Retrieval%20Optimization/notebooks/01_public_retrieval_research.ipynb)

For each query I pooled the top 100 BM25 results and top 100 BGE results. A fitted logistic ranker ordered the union. A quantized MS MARCO MiniLM cross-encoder then scored the first 15 documents. I combined the two rankings using reciprocal zero-based ranks with offset 10. Positions 16 onward stayed fixed, so recall@20 should be identical. The tests check this invariant.

| Collection | Test queries | Ranker nDCG@10 | Cross-encoder only | Selected weight | Selected nDCG@10 | Selected recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FiQA | 648 | 0.3974 | 0.3787 | 0.50 | 0.4024 | 0.4674 |
| SciFact | 300 | 0.7178 | 0.6733 | 0 | 0.7178 | 0.8412 |

The same 150 development queries per collection fitted the ranker and selected one of five blend weights. This can favor the fitted ranker. The test queries did not select the weights. The run reused the earlier BGE vectors and reproduced the baseline scores. The public command encodes those vectors from the pinned inputs.

On FiQA, 132 queries improved, 133 declined and 383 tied. The paired nDCG difference was +0.0049 with a 95% interval of −0.0024 to +0.0126. Recall@1 rose from 0.1929 to 0.2026 while recall@10 fell slightly. The evidence for paying for a second pass on every query is weak. SciFact selected the original ranker, making the two test orders identical by construction.

## 2. Searching changes when the reader should abstain

[Reader code](reading.py) · [Search notebook](../Advanced%20RAG/notebooks/01_public_advanced_rag_research.ipynb) · [Citation notebook](../Advanced%20RAG/notebooks/02_public_grounding_upgrade.ipynb)

I used the same SQuAD 2.0 RoBERTa checkpoint in both arms. The search arm knows the article, takes six BM25 paragraphs, reranks them, reads two and chooses the best span margin. The reference arm receives the annotated paragraph. The margins that maximized F1 on 192 development questions were 4 for search and 0 for the reference arm.

| Test arm | F1 on 512 | Exact match | F1 on 255 answerable | Correct refusals out of 257 | Answers returned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference paragraph | 0.8177 | 0.7832 | 0.8223 | 209 | 274 |
| Article search | 0.7412 | 0.7168 | 0.6059 | 225 | 209 |

Search lost 0.0765 F1 overall (95% interval −0.1113 to −0.0429 across 24 articles). Better abstention hides some of the loss on answerable questions. Search kept the reference paragraph in the top two for 229 of 255 answerable questions. The earlier three-paragraph MiniLM system kept it for 225 and scored 0.7342 overall. Several components changed between those runs, so their 0.0070 difference cannot be credited to reranking alone. The search experiment excludes the problem of selecting an article from a full corpus.

## 3. More complete evidence helped on multi-hop questions

[Prompt construction](routing_eval.py) · [Routing notebook](../Agentic%20RAG/notebooks/01_public_agentic_rag_research.ipynb)

Both arms use FLAN-T5-base and the same initial title links. The expanded arm ranks additional passages from those titles with BM25 and includes each whole passage that fits. It also shortens the instructions, including removing the explicit UNKNOWN instruction. That makes the estimate a joint effect of wording and evidence. It cannot establish whether the abbreviated prompt is suitable for untrusted inputs.

| Panel | Questions | Original F1 | Expanded F1 | Paired difference and 95% interval |
| --- | ---: | ---: | ---: | --- |
| Original evaluation sample | 128 | 0.5254 | 0.5850 | +0.0596 [+0.0144, +0.1081] |
| Additional sample | 128 | 0.5929 | 0.6342 | +0.0413 [−0.0190, +0.1005] |
| Combined | 256 | 0.5592 | 0.6096 | +0.0504 [+0.0126, +0.0883] |

The additional sample excludes the reserved IDs and matching normalized question strings. A fixed hash orders the remaining candidates. Across both panels, complete support rose from 47.66% to 64.84%, sentence recall rose from 70.88% to 81.91% and mean input length rose from 227.4 to 273.2 tokens. The limit was 440 in both arms. Answer F1 improved on 27 questions and declined on 13. Exact match rose from 42.58% to 46.48%, with a paired interval that narrowly includes zero. The original 7,405-question title retrieval result is a different measurement.

## 4. A shared index changes the meaning of a match

[Cache lookup](cache_eval.py) · [Cache notebook](../Semantic%20Caching/notebooks/01_public_semantic_caching_research.ipynb)

I put 4,948 distinct first sentences from the PAWS test pairs into a FAISS inner-product index. Each second sentence searched that index. A retrieved neighbor can differ from the labeled partner. I counted missing or conflicting pair labels as unjudged and set aside 5,377 normalized exact matches.

| Semantic candidates | Accepted | Confirmed | Wrong | Unjudged | Judged precision | Precision if unknowns fail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosine ≥ 0.95 and lexical checks | 2,466 | 1,102 | 442 | 922 | 71.37% | 44.69% |
| Add classifier and order checks | 250 | 239 | 4 | 7 | 98.35% | 95.60% |
| Also require a 0.01 lead | 77 | 72 | 2 | 3 | 97.30% | 93.51% |

The middle rule kept just 3.125% of all queries. A wider lead over the next entry cut coverage further and did not improve measured precision. PAWS measures sentence equivalence. It does not tell us whether an earlier answer is current or permitted for a different user. The service caches only exact requests in the same authorization and document scope.

## 5. Calibration and queue size move differently

[Calibration code](review.py) · [Review notebook](../LLM-as-a-Judge/notebooks/01_public_llm_judge_research.ipynb)

The RAGTruth run used 11,758 training responses, 1,582 calibration examples, 1,529 threshold-selection examples and 2,700 test responses from 450 sources. The code checks disjoint groups and removes overlapping responses. A logistic model fits the two component logits by task. The selected thresholds maximize development macro-F1 separately for data-to-text (0.64), QA (0.38) and summarization (0.30).

| Rule | False alarms | Misses | Hallucination F1 | Brier score | Ten-bin calibration error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous task rules | 326 | 247 | 0.7084 | 0.13828 | 0.05368 |
| Recalibrated task rules | 377 | 233 | 0.6995 | 0.13706 | 0.04876 |
| Recalibrated, fixed 0.50 | 215 | 294 | 0.7183 | 0.13706 | 0.04876 |

The Brier change was −0.00123 with a source-level interval of −0.00244 to −0.000018. Lower is better. The selected policy traded 51 extra false alarms for 14 fewer misses, about 3.6 extra false alarms per recovered case. QA F1 fell from 0.5543 to 0.5285. A fixed 0.90 cutoff achieved 91.48% precision but caught only 30.75% of positives. The fixed cutoffs describe tradeoffs observed on the test set. I left the optional review score advisory because RAGTruth responses differ from short extracted spans.

## 6. Access decisions and answer accuracy

[Registry replay](registry_eval.py) · [Security notebook](../RAG%20Security/notebooks/01_public_rag_security_research.ipynb)

The registry recovered the approved bytes for 100 of 100 substituted table entries. It denied 100 of 100 other-tenant lookups and 100 of 100 revoked lookups. These checks exercise the same 100 documents in three conditions. They say nothing about the truth of an approved source or the full range of attacks covered by the [original study](../RAG%20Security/reports/failure-cases.md).

The compact representation reduced truncated inputs from 21 to 19. Two answers improved and one regressed. Exact matches went from 18 to 19 out of 100 (difference interval −2 to +5 percentage points). On the original 16 cases, the counts were 6 and 7. On the additional 84 cases, both formats gave 12 correct answers. That is poor table performance even when retrieval succeeds.

## What the service actually ran

[Load driver](load_check.py) · [Service](service.py) · [Operating guide](OPERATIONS.md)

One local CPU process served four concurrent clients over loopback. I used the first question for each of 64 distinct SQuAD paragraphs in the evaluation sample. Search ranks up to four authorized candidates, reranks them with MiniLM and reads up to two with the smaller MiniLM SQuAD reader. Linked mode first narrows that shortlist using title links. The review scorer was enabled. The load driver raises the cache lifetime to 600 seconds and the rate allowance to 2,000 per minute. It fails on HTTP errors, citation discrepancies and changed answer or citation replays.

| Workload | Requests | Hits | Requests/s | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First searches | 64 | 0 | 4.43 | 878 | 1,133 | 1,202 |
| Three exact replays | 192 | 192 | 86.20 | 46 | 51 | 54 |
| Half repeated | 64 | 32 | 9.04 | 170 | 924 | 939 |
| Linked mode | 64 | 0 | 5.20 | 753 | 956 | 997 |

All 384 timed requests completed. For first searches the service answered 31 questions. All 31 spans matched their citations. Of 27 unanswerable questions it correctly declined 24. Overall F1 was 0.7775 and F1 on the 37 answerable questions was 0.6963. Linked mode produced the same aggregate F1. The linked API uses extractive reading, unlike the generative HotpotQA experiment.

The timing excludes startup and 32 preparatory requests before the mixed phase. Phases ran in order on shared hardware while another model evaluation was active. The same 64 questions recur, so the sample size for answer quality stays 64. These timings include local HTTP overhead and exclude external networking, TLS, process restarts and sustained traffic. They do not establish uptime, capacity at scale or a service-level guarantee.

## How to interpret the comparisons

[Paired resampling](common.py) uses 2,000 draws with seed 2712, grouping SQuAD by article and RAGTruth by source. The other paired comparisons use individual queries or cases. Intervals are percentile estimates without correction for multiple comparisons. Several public panels have been used before. The results are exploratory, and the earlier 540-response judge and isolated-pair cache studies have different denominators. [Verification notes](validation.md) list missing historical artifacts and the exact checks run.
