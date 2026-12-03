# Evaluation summary

LLM `qwen2.5:3b` (Ollama, num_thread=4, num_gpu=0), embeddings `BAAI/bge-small-en-v1.5`, retrieval `hybrid`, grading window 3, max retrieval retries 1, max regenerations 1.

## Retrieval

A gold passage is matched to a chunk when its normalised quote is a substring of the normalised chunk text from the same document (see `src/ragdoc/gold.py`; the chunker is tested to never split a gold quote). A question is a hit when at least one of its gold passages is matched.
`hit@8` uses the first-attempt retrieval (the first 8 ids of `retrieved`); `hit@all` uses everything retrieved across corrective loops; `retained` is what survived grading. `all gold` (multi-document) requires every gold passage, not just one.

| category | n | hit@8 | hit@all retrieved | in retained | all gold in retained | gold text kept in LLM view |
|---|---|---|---|---|---|---|
| single_passage | 9 | 9/9 (100%) | 9/9 (100%) | 6/9 (67%) | 6/9 (67%) | 6/9 (67%) |
| table_lookup | 4 | 4/4 (100%) | 4/4 (100%) | 1/4 (25%) | 1/4 (25%) | 1/4 (25%) |
| multi_document | 2 | 1/2 (50%) | 2/2 (100%) | 0/2 (0%) | 0/2 (0%) | 0/2 (0%) |
| version_dependent | 1 | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |
| **all answerable** | 16 | 15/16 (94%) | 16/16 (100%) | 8/16 (50%) | 8/16 (50%) | 8/16 (50%) |

"gold text kept in LLM view": a retained gold chunk whose gold quote survived query-focused compression to 450 characters, i.e. the model could actually read it.

## Refusal behaviour

- Unanswerable questions refused: **4/4 (100%)**
- Answerable questions wrongly refused: **7/16 (44%)**
- Answers delivered: 9 (9 verified, 0 delivered with the failed verification disclosed)

| id | category | refused | termination | verified | retries | latency s |
|---|---|---|---|---|---|---|
| q01 | single_passage | False | answered | True | 0 | 13.78 |
| q02 | single_passage | True | retry_limit | None | 1 | 22.96 |
| q03 | single_passage | False | answered | True | 0 | 11.77 |
| q04 | single_passage | False | answered | True | 0 | 15.86 |
| q05 | single_passage | False | answered | True | 0 | 12.24 |
| q06 | single_passage | False | answered | True | 1 | 30.25 |
| q07 | single_passage | True | refused_unverified | False | 1 | 39.56 |
| q08 | single_passage | True | retry_limit | None | 1 | 16.58 |
| q09 | single_passage | False | answered | True | 0 | 15.95 |
| q10 | table_lookup | False | answered | True | 0 | 25.07 |
| q11 | table_lookup | False | answered | True | 0 | 15.72 |
| q12 | table_lookup | True | retry_limit | None | 1 | 18.75 |
| q13 | table_lookup | True | retry_limit | None | 1 | 22.02 |
| q14 | multi_document | True | retry_limit | None | 1 | 19.08 |
| q15 | multi_document | True | retry_limit | None | 1 | 18.04 |
| q16 | version_dependent | False | answered | True | 1 | 24.98 |
| q17 | unanswerable | True | retry_limit | None | 1 | 16.87 |
| q18 | unanswerable | True | retry_limit | None | 1 | 17.18 |
| q19 | unanswerable | True | retry_limit | None | 1 | 14.94 |
| q20 | unanswerable | True | retry_limit | None | 1 | 19.81 |

## Terminations

- `retry_limit`: 10
- `answered`: 9
- `refused_unverified`: 1

## Latency (wall clock per question, warm model)

- median **17.6 s**, p95 **30.2 s**, min 11.8 s, max 39.6 s over 20 questions
- median for answered questions: 15.9 s
