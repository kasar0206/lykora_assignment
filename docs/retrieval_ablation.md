# Retrieval ablation (k = 3 retained, 8 retrieved; 16 answerable questions)

Embedding model: BAAI/bge-small-en-v1.5. Hybrid = reciprocal rank fusion (dense weight 1.0, BM25 weight 1.0, rrf_k 60).


## Variant: table rows indexed separately


### dense

| category | n | hit@3 | hit@8 | MRR |
|---|---|---|---|---|
| single_passage | 9 | 8/9 | 9/9 | 0.79 |
| table_lookup | 4 | 4/4 | 4/4 | 0.75 |
| multi_document | 2 | 0/2 | 2/2 | 0.18 |
| version_dependent | 1 | 1/1 | 1/1 | 1.00 |
| **all answerable** | 16 | 13/16 | 16/16 | 0.72 |

### bm25

| category | n | hit@3 | hit@8 | MRR |
|---|---|---|---|---|
| single_passage | 9 | 7/9 | 9/9 | 0.77 |
| table_lookup | 4 | 4/4 | 4/4 | 0.75 |
| multi_document | 2 | 2/2 | 2/2 | 0.67 |
| version_dependent | 1 | 1/1 | 1/1 | 1.00 |
| **all answerable** | 16 | 14/16 | 16/16 | 0.76 |

### hybrid

| category | n | hit@3 | hit@8 | MRR |
|---|---|---|---|---|
| single_passage | 9 | 7/9 | 9/9 | 0.83 |
| table_lookup | 4 | 4/4 | 4/4 | 0.88 |
| multi_document | 2 | 1/2 | 1/2 | 0.17 |
| version_dependent | 1 | 1/1 | 1/1 | 1.00 |
| **all answerable** | 16 | 13/16 | 15/16 | 0.77 |

- miss q15: How do I make instances read-only, both for a standard-library dataclass and for a Pydantic model?  (gold chunk(s) [['python.dataclasses.004'], ['pydantic.config.001']], top-3 ['pydantic.config.004', 'pydantic.migration.014', 'pydantic.fields.012'])

### Top-1 raw score, answerable vs unanswerable (informs the sufficiency grader)

| group | signal | min | median | max |
|---|---|---|---|---|
| answerable | dense_top1 | 0.789 | 0.831 | 0.892 |
| answerable | bm25_top1 | 13.083 | 24.002 | 37.964 |
| unanswerable | dense_top1 | 0.648 | 0.682 | 0.728 |
| unanswerable | bm25_top1 | 7.696 | 12.889 | 18.249 |

## Variant: table chunks only (no row views)


### dense

| category | n | hit@3 | hit@8 | MRR |
|---|---|---|---|---|
| single_passage | 9 | 8/9 | 9/9 | 0.79 |
| table_lookup | 4 | 2/4 | 4/4 | 0.47 |
| multi_document | 2 | 0/2 | 2/2 | 0.18 |
| version_dependent | 1 | 1/1 | 1/1 | 1.00 |
| **all answerable** | 16 | 11/16 | 16/16 | 0.65 |

### bm25

| category | n | hit@3 | hit@8 | MRR |
|---|---|---|---|---|
| single_passage | 9 | 7/9 | 9/9 | 0.83 |
| table_lookup | 4 | 4/4 | 4/4 | 0.75 |
| multi_document | 2 | 2/2 | 2/2 | 0.67 |
| version_dependent | 1 | 1/1 | 1/1 | 1.00 |
| **all answerable** | 16 | 14/16 | 16/16 | 0.80 |

### hybrid

| category | n | hit@3 | hit@8 | MRR |
|---|---|---|---|---|
| single_passage | 9 | 8/9 | 9/9 | 0.84 |
| table_lookup | 4 | 4/4 | 4/4 | 0.62 |
| multi_document | 2 | 1/2 | 1/2 | 0.17 |
| version_dependent | 1 | 1/1 | 1/1 | 1.00 |
| **all answerable** | 16 | 14/16 | 15/16 | 0.71 |

- miss q15: How do I make instances read-only, both for a standard-library dataclass and for a Pydantic model?  (gold chunk(s) [['python.dataclasses.004'], ['pydantic.config.001']], top-3 ['pydantic.config.004', 'pydantic.migration.014', 'pydantic.fields.012'])

### Top-1 raw score, answerable vs unanswerable (informs the sufficiency grader)

| group | signal | min | median | max |
|---|---|---|---|---|
| answerable | dense_top1 | 0.789 | 0.821 | 0.892 |
| answerable | bm25_top1 | 13.066 | 23.386 | 37.855 |
| unanswerable | dense_top1 | 0.648 | 0.682 | 0.728 |
| unanswerable | bm25_top1 | 7.691 | 12.700 | 18.340 |
