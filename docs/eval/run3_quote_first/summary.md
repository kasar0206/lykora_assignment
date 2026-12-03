# Evaluation summary

LLM `qwen2.5:3b` (Ollama, num_thread=4, num_gpu=0), embeddings `BAAI/bge-small-en-v1.5`, retrieval `hybrid`, grading window 3, max retrieval retries 1, max regenerations 1.

## Retrieval

A gold passage is matched to a chunk when its normalised quote is a substring of the normalised chunk text from the same document (see `src/ragdoc/gold.py`; the chunker is tested to never split a gold quote). A question is a hit when at least one of its gold passages is matched.
`hit@8` uses the first-attempt retrieval (the first 8 ids of `retrieved`); `hit@all` uses everything retrieved across corrective loops; `retained` is what survived grading. `all gold` (multi-document) requires every gold passage, not just one.

| category | n | hit@8 | hit@all retrieved | in retained | all gold in retained | gold text kept in LLM view |
|---|---|---|---|---|---|---|
| single_passage | 9 | 9/9 (100%) | 9/9 (100%) | 5/9 (56%) | 5/9 (56%) | 5/9 (56%) |
| table_lookup | 4 | 4/4 (100%) | 4/4 (100%) | 2/4 (50%) | 2/4 (50%) | 2/4 (50%) |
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
| q01 | single_passage | False | answered | True | 0 | 21.95 |
| q02 | single_passage | True | retry_limit | None | 1 | 25.79 |
| q03 | single_passage | False | answered | True | 0 | 15.88 |
| q04 | single_passage | True | retry_limit | None | 1 | 26.08 |
| q05 | single_passage | False | answered | True | 0 | 17.99 |
| q06 | single_passage | False | answered | True | 1 | 41.94 |
| q07 | single_passage | False | answered | True | 0 | 34.83 |
| q08 | single_passage | True | retry_limit | None | 1 | 20.5 |
| q09 | single_passage | False | answered | True | 0 | 26.03 |
| q10 | table_lookup | False | answered | True | 0 | 25.95 |
| q11 | table_lookup | False | answered | True | 0 | 20.56 |
| q12 | table_lookup | True | retry_limit | None | 1 | 22.33 |
| q13 | table_lookup | True | retry_limit | None | 1 | 21.99 |
| q14 | multi_document | True | retry_limit | None | 1 | 19.84 |
| q15 | multi_document | True | retry_limit | None | 1 | 16.52 |
| q16 | version_dependent | False | answered | True | 0 | 13.99 |
| q17 | unanswerable | True | retry_limit | None | 1 | 21.73 |
| q18 | unanswerable | True | retry_limit | None | 1 | 21.78 |
| q19 | unanswerable | True | retry_limit | None | 1 | 13.65 |
| q20 | unanswerable | True | retry_limit | None | 1 | 19.74 |

## Terminations

- `retry_limit`: 11
- `answered`: 9

## Latency (wall clock per question, warm model)

- median **21.8 s**, p95 **34.8 s**, min 13.7 s, max 41.9 s over 20 questions
- median for answered questions: 21.9 s
