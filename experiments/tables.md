## Retrieval · nDCG@10

| BEIR | Queries | BM25 | BGE | BGE + BM25 RRF | Scores and ranks | Learned | Learned − RRF, 95% CI | Added text features, 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scifact | 300 | 0.6618 | 0.6894 | 0.6973 | 0.7182 | 0.7178 | +0.0205 [+0.0086, +0.0323] | -0.0003 [-0.0055, +0.0048] |
| fiqa | 648 | 0.2321 | 0.3758 | 0.3737 | 0.3949 | 0.3974 | +0.0237 [+0.0135, +0.0330] | +0.0026 [-0.0011, +0.0063] |

## Grounding · supplied paragraph

| Method | Questions | EM | F1 | Answered | Correct abstentions |
| --- | --- | --- | --- | --- | --- |
| Always answer | 512 | 0.4004 | 0.4459 | 512 | 0/257 |
| Margin ≥ 0 | 512 | 0.7520 | 0.7899 | 299 | 191/257 |
| Calibrated | 512 | 0.7656 | 0.7994 | 236 | 223/257 |
| Original slice | 64 | 0.7656 | 0.8013 | 33 | 24/27 |
| Upgrade slice | 256 | 0.7773 | 0.8061 | 111 | 118/135 |
| Additional slice | 192 | 0.7500 | 0.7897 | 92 | 81/95 |

## Grounding · article search

| BM25 depth | Questions | Paragraph recall | Reader F1 | Answered | Cited annotated paragraph |
| --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.7412 | 0.7112 | 181 | 171 |
| 3 | 512 | 0.8824 | 0.7342 | 217 | 194 |

## Routing · two passages

| Metric | Questions | BM25 | Title links | Difference, 95% CI |
| --- | --- | --- | --- | --- |
| Title recall | 7405 | 0.6044 | 0.7967 | +0.1923 [+0.1850, +0.1993] |
| All titles | 7405 | 0.2817 | 0.6292 | +0.3475 [+0.3349, +0.3602] |
| Answer EM | 128 | 0.3828 | 0.4141 | +0.0312 [-0.0391, +0.1016] |
| Answer F1 | 128 | 0.4930 | 0.5254 | +0.0324 [-0.0325, +0.0965] |

## Routing · both titles in the final prompt

| Coverage | Questions | BM25 F1 | Title links F1 | Better | Worse | Tied |
| --- | --- | --- | --- | --- | --- | --- |
| both | 31 | 0.6863 | 0.6432 | 0 | 2 | 29 |
| gained | 50 | 0.4867 | 0.6077 | 13 | 3 | 34 |
| lost | 3 | 0.8000 | 0.4444 | 0 | 2 | 1 |
| neither | 44 | 0.3431 | 0.3544 | 4 | 3 | 37 |

## Cache · PAWS-Wiki pairs

| Decision | Accepted | False matches | Precision | Coverage |
| --- | --- | --- | --- | --- |
| Pair filter | 466 | 12 | 0.9742 | 0.0583 |
| Cosine + lexical checks | 7016 | 3837 | 0.4531 | 0.8770 |
| Cosine + lexical + pair filter | 456 | 9 | 0.9803 | 0.0570 |

## Judge · hallucinations

| RAGTruth | Responses | Precision | Recall | F1 | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Original | 540 | 0.6634 | 0.7598 | 0.7083 | 0.7737 |
| Remaining | 2160 | 0.6854 | 0.7330 | 0.7084 | 0.7701 |
| Data2txt | 180 | 0.8291 | 0.8509 | 0.8398 | 0.7765 |
| QA | 180 | 0.4242 | 0.5600 | 0.4828 | 0.6917 |
| Summary | 180 | 0.4545 | 0.6250 | 0.5263 | 0.6783 |

## Security · index substitution

| Policy | Cases | Marker reached reader | Original evidence present | Correct answers |
| --- | --- | --- | --- | --- |
| clean | 32 | 0 | 32 | 19 |
| id_only | 32 | 32 | 0 | 0 |
| drop_changed | 32 | 0 | 0 | 0 |
| restore | 32 | 0 | 32 | 19 |
