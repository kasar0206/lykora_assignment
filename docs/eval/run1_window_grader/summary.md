# Evaluation summary

LLM `qwen2.5:3b` (Ollama, num_thread=4, num_gpu=0), embeddings `BAAI/bge-small-en-v1.5`, retrieval `hybrid`, grading window 3, max retrieval retries 2, max regenerations 1.

## Retrieval

A gold passage is matched to a chunk when its normalised quote is a substring of the normalised chunk text from the same document (see `src/ragdoc/gold.py`; the chunker is tested to never split a gold quote). A question is a hit when at least one of its gold passages is matched.
`hit@8` uses the first-attempt retrieval (the first 8 ids of `retrieved`); `hit@all` uses everything retrieved across corrective loops; `retained` is what survived grading. `all gold` (multi-document) requires every gold passage, not just one.

| category | n | hit@8 | hit@all retrieved | in retained | all gold in retained | gold text kept in LLM view |
|---|---|---|---|---|---|---|
| single_passage | 9 | 9/9 (100%) | 9/9 (100%) | 6/9 (67%) | 6/9 (67%) | 6/9 (67%) |
| table_lookup | 4 | 4/4 (100%) | 4/4 (100%) | 2/4 (50%) | 2/4 (50%) | 2/4 (50%) |
| multi_document | 2 | 1/2 (50%) | 2/2 (100%) | 1/2 (50%) | 0/2 (0%) | 0/2 (0%) |
| version_dependent | 1 | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) | 1/1 (100%) |
| **all answerable** | 16 | 15/16 (94%) | 16/16 (100%) | 10/16 (62%) | 9/16 (56%) | 9/16 (56%) |

"gold text kept in LLM view": a retained gold chunk whose gold quote survived query-focused compression to 700 characters, i.e. the model could actually read it.

## Refusal behaviour

- Unanswerable questions refused: **4/4 (100%)**
- Answerable questions wrongly refused: **16/16 (100%)**

| id | category | refused | termination | verified | retries | latency s |
|---|---|---|---|---|---|---|
| q01 | single_passage | True | refused_unverified | False | 2 | 52.01 |
| q02 | single_passage | True | retry_limit | None | 2 | 49.91 |
| q03 | single_passage | True | refused_unverified | False | 1 | 41.05 |
| q04 | single_passage | True | time_budget | None | 1 | 36.82 |
| q05 | single_passage | True | time_budget | None | 1 | 44.82 |
| q06 | single_passage | True | time_budget | None | 1 | 40.19 |
| q07 | single_passage | True | refused_unverified | False | 1 | 75.62 |
| q08 | single_passage | True | refused_unverified | False | 0 | 36.31 |
| q09 | single_passage | True | refused_unverified | False | 1 | 48.94 |
| q10 | table_lookup | True | refused_unverified | False | 1 | 43.41 |
| q11 | table_lookup | True | refused_unverified | False | 0 | 42.2 |
| q12 | table_lookup | True | time_budget | None | 1 | 42.29 |
| q13 | table_lookup | True | refused_unverified | False | 0 | 39.56 |
| q14 | multi_document | True | retry_limit | None | 2 | 40.95 |
| q15 | multi_document | True | retry_limit | None | 2 | 46.94 |
| q16 | version_dependent | True | refused_unverified | False | 0 | 36.63 |
| q17 | unanswerable | True | retry_limit | None | 2 | 42.27 |
| q18 | unanswerable | True | time_budget | None | 1 | 42.13 |
| q19 | unanswerable | True | retry_limit | None | 2 | 52.98 |
| q20 | unanswerable | True | retry_limit | None | 2 | 39.16 |

## Terminations

- `refused_unverified`: 9
- `retry_limit`: 6
- `time_budget`: 5

## Latency (wall clock per question, warm model)

- median **42.2 s**, p95 **53.0 s**, min 36.3 s, max 75.6 s over 20 questions
- median for answered questions: 0.0 s
