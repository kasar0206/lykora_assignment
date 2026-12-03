"""Typed access to config.yaml. No tunable value should live as a literal in code."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]


class MaxTokens(BaseModel):
    grade: int = Field(gt=0)
    answer: int = Field(gt=0)
    verify: int = Field(gt=0)


class LLMConfig(BaseModel):
    provider: str
    model: str
    base_url: str
    num_thread: int
    num_gpu: int
    num_ctx: int
    temperature: float
    keep_alive: str
    request_timeout_s: int
    max_tokens: MaxTokens


class EmbeddingConfig(BaseModel):
    provider: str
    model: str
    local_dir: str
    query_prefix: str
    batch_size: int
    device: str


class PathsConfig(BaseModel):
    corpus_dir: str
    index_dir: str
    questions_file: str
    results_file: str
    graph_mermaid: str
    trace_log: str


class ChunkingConfig(BaseModel):
    max_chars: int
    min_chars: int
    table_max_rows_per_chunk: int
    table_intro_max_chars: int
    index_table_rows: bool


class CorpusSet(BaseModel):
    name: str
    dir: str
    version: str
    url_template: str
    url_overrides: dict[str, str] = {}


class CorpusConfig(BaseModel):
    sets: list[CorpusSet]


class RetrievalConfig(BaseModel):
    mode: str
    candidate_depth: int
    top_k: int = Field(gt=0)
    retained_k: int = Field(gt=0)
    dense_weight: float
    bm25_weight: float
    rrf_k: int
    widen_step: int = Field(ge=0)
    passage_chars: int = Field(gt=100)
    min_dense_score: float


class GraphConfig(BaseModel):
    # Bounded so a bad config cannot make the graph loop for long; termination never depends on the LLM.
    max_retrieval_retries: int = Field(ge=0, le=5)
    max_regenerations: int = Field(ge=0, le=3)
    llm_verify: bool
    min_sentence_support: float = Field(ge=0, le=1)
    time_budget_s: float = Field(gt=0)
    min_time_for_retry_s: float = Field(ge=0)


class ApiConfig(BaseModel):
    host: str
    port: int
    max_question_chars: int = Field(gt=0)
    request_timeout_s: int


class Config(BaseModel):
    llm: LLMConfig
    embeddings: EmbeddingConfig
    paths: PathsConfig
    chunking: ChunkingConfig
    corpus: CorpusConfig
    retrieval: RetrievalConfig
    graph: GraphConfig
    api: ApiConfig


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> Config:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        return Config(**yaml.safe_load(fh))
