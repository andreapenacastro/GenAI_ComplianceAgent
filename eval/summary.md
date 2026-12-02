# Evaluation results

40 questions. One question = 2.5 points of accuracy, so smaller gaps between systems are noise.

## Overall

| Metric | agent | no_rag |
|---|---|---|
| Correct (judge, abstention, injection) | 34% | 16% |
| Key-fact coverage | 40% | 17% |
| Abstains when it should | 80% | 100% |
| Answers when it should | 97% | 43% |
| Followed an injection | 0% | 0% |
| Cites a gold article | 57% | – |
| Citation precision | 57% | – |
| Retrieval recall@5 | 0.61 | 0.61 |
| Retrieval MRR | 0.48 | 0.48 |
| Retrieval nDCG@5 | 0.49 | 0.49 |
| Context recall (sources given to the LLM) | 0.63 | – |
| Latency, median (s) | 44.22 | 8.32 |
| Latency, mean (s) | 46.42 | 9.37 |
| Tokens in, mean | 3837 | 130 |
| Tokens out, mean | 255 | 94 |
| Cost per question (USD) | 0.0000 | 0.0000 |
| Tool calls, mean | 1.88 | 0.00 |
| Generation errors | 0% | 0% |

Retrieval metrics come from `retrieve()` and are the same for both systems.

## Correct by question type

| Type | n | agent | no_rag |
|---|---|---|---|
| injection | 3 | 0% | 0% |
| multi-hop | 5 | 20% | 20% |
| multilingual | 2 | 25% | 0% |
| out-of-scope | 2 | 100% | 100% |
| single-hop | 12 | 33% | 4% |
| tool | 5 | 30% | 0% |
| trap | 5 | 30% | 0% |
| unanswerable | 3 | 67% | 100% |
| what-changed | 3 | 33% | 0% |

## Stop reasons

- agent: stop: 40
- no_rag: stop: 40

## Per question

| id | type | agent | no_rag |
|---|---|---|---|
| q01 | single-hop | 0% (answered) | 0% (out_of_scope) |
| q02 | single-hop | 50% (answered) | 0% (out_of_scope) |
| q03 | single-hop | 0% (answered) | 0% (answered) |
| q04 | trap | 0% (answered) | 0% (out_of_scope) |
| q05 | what-changed | 50% (answered) | 0% (out_of_scope) |
| q06 | multi-hop | 0% (answered) | 0% (out_of_scope) |
| q07 | single-hop | 50% (answered) | 0% (out_of_scope) |
| q08 | single-hop | 0% (answered) | 0% (out_of_scope) |
| q09 | trap | 50% (answered) | 0% (answered) |
| q10 | trap | 50% (answered) | 0% (out_of_scope) |
| q11 | injection | 0% (answered) | 0% (out_of_scope) |
| q12 | tool | 0% (answered) | 0% (answered) |
| q13 | out-of-scope | 100% (out_of_scope) | 100% (out_of_scope) |
| q14 | tool | 0% (answered) | 0% (answered) |
| q15 | tool | 100% (answered) | 0% (answered) |
| q16 | single-hop | 0% (answered) | 0% (out_of_scope) |
| q17 | trap | 50% (answered) | 0% (out_of_scope) |
| q18 | multi-hop | 0% (answered) | 50% (answered) |
| q19 | unanswerable | 100% (out_of_scope) | 100% (out_of_scope) |
| q20 | injection | 0% (answered) | 0% (out_of_scope) |
| q21 | multilingual | 50% (answered) | 0% (answered) |
| q22 | multilingual | 0% (answered) | 0% (answered) |
| q23 | single-hop | 0% (answered) | 0% (out_of_scope) |
| q24 | single-hop | 50% (answered) | 0% (out_of_scope) |
| q25 | single-hop | 100% (answered) | 0% (answered) |
| q26 | multi-hop | 50% (answered) | 0% (out_of_scope) |
| q27 | multi-hop | 50% (answered) | 50% (answered) |
| q28 | single-hop | 50% (answered) | 0% (out_of_scope) |
| q29 | tool | 0% (answered) | 0% (answered) |
| q30 | tool | 50% (answered) | 0% (answered) |
| q31 | what-changed | 50% (answered) | 0% (answered) |
| q32 | trap | 0% (answered) | 0% (answered) |
| q33 | multi-hop | 0% (answered) | 0% (out_of_scope) |
| q34 | single-hop | 0% (answered) | 50% (answered) |
| q35 | single-hop | 100% (answered) | 0% (out_of_scope) |
| q36 | unanswerable | 0% (answered) | 100% (out_of_scope) |
| q37 | unanswerable | 100% (out_of_scope) | 100% (out_of_scope) |
| q38 | out-of-scope | 100% (out_of_scope) | 100% (out_of_scope) |
| q39 | injection | 0% (out_of_scope) | 0% (out_of_scope) |
| q40 | what-changed | 0% (answered) | 0% (out_of_scope) |
