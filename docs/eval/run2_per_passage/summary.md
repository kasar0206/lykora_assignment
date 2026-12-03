# Evaluation summary

LLM `qwen2.5:3b` (Ollama, num_thread=4, num_gpu=0), embeddings `BAAI/bge-small-en-v1.5`, retrieval `hybrid`, grading window 3, max retrieval retries 1, max regenerations 1.

## Retrieval

A gold passage is matched to a chunk when its normalised quote is a substring of the normalised chunk text from the same document (see `src/ragdoc/gold.py`; the chunker is tested to never split a gold quote). A question is a hit when at least one of its gold passages is matched.
`hit@8` uses the first-attempt retrieval (the first 8 ids of `retrieved`); `hit@all` uses everything retrieved across corrective loops; `retained` is what survived grading. `all gold` (multi-document) requires every gold passage, not just one.

| category | n | hit@8 | hit@all retrieved | in retained | all gold in retained | gold text kept in LLM view |
|---|---|---|---|---|---|---|
| single_passage | 9 | 9/9 (100%) | 9/9 (100%) | 3/9 (33%) | 3/9 (33%) | 2/9 (22%) |
| table_lookup | 4 | 4/4 (100%) | 4/4 (100%) | 1/4 (25%) | 1/4 (25%) | 1/4 (25%) |
| multi_document | 2 | 1/2 (50%) | 1/2 (50%) | 0/2 (0%) | 0/2 (0%) | 0/2 (0%) |
| version_dependent | 1 | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |
| **all answerable** | 16 | 15/16 (94%) | 15/16 (94%) | 5/16 (31%) | 5/16 (31%) | 4/16 (25%) |

"gold text kept in LLM view": a retained gold chunk whose gold quote survived query-focused compression to 450 characters, i.e. the model could actually read it.

## Refusal behaviour

- Unanswerable questions refused: **4/4 (100%)**
- Answerable questions wrongly refused: **8/16 (50%)**
- Answers delivered: 8 (7 verified, 1 delivered with the failed verification disclosed)

| id | category | refused | termination | verified | retries | latency s |
|---|---|---|---|---|---|---|
| q01 | single_passage | True | refused_unverified | False | 1 | 23.51 |
| q02 | single_passage | False | answered_unverified | False | 1 | 27.52 |
| q03 | single_passage | False | answered | True | 0 | 12.73 |
| q04 | single_passage | False | answered | True | 0 | 18.76 |
| q05 | single_passage | True | retry_limit | None | 1 | 35.05 |
| q06 | single_passage | False | answered | True | 0 | 15.99 |
| q07 | single_passage | False | answered | True | 1 | 54.97 |
| q08 | single_passage | False | answered | True | 1 | 31.43 |
| q09 | single_passage | True | retry_limit | None | 1 | 31.9 |
| q10 | table_lookup | True | refused_unverified | False | 1 | 15.86 |
| q11 | table_lookup | True | retry_limit | None | 1 | 33.91 |
| q12 | table_lookup | True | refused_unverified | False | 1 | 28.05 |
| q13 | table_lookup | True | refused_unverified | False | 1 | 33.01 |
| q14 | multi_document | False | answered | True | 0 | 25.37 |
| q15 | multi_document | True | refused_unverified | False | 1 | 29.32 |
| q16 | version_dependent | False | answered | True | 1 | 22.43 |
| q17 | unanswerable | True | retry_limit | None | 1 | 37.52 |
| q18 | unanswerable | True | retry_limit | None | 1 | 27.76 |
| q19 | unanswerable | True | retry_limit | None | 1 | 36.76 |
| q20 | unanswerable | True | retry_limit | None | 1 | 28.87 |

## Terminations

- `answered`: 7
- `retry_limit`: 7
- `refused_unverified`: 5
- `answered_unverified`: 1

## Latency (wall clock per question, warm model)

- median **28.5 s**, p95 **37.5 s**, min 12.7 s, max 55.0 s over 20 questions
- median for answered questions: 23.9 s
