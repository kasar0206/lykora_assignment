"""Typed access to config.yaml. No tunable value should live as a literal in code."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]


class LLMConfig(BaseModel):
    provider: str
    model: str
    base_url: str
    num_thread: int
    num_gpu: int
    num_ctx: int
    max_tokens: int
    temperature: float
    request_timeout_s: int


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
    top_k: int
    retained_k: int
    dense_weight: float
    bm25_weight: float
    rrf_k: int


class GraphConfig(BaseModel):
    max_retrieval_retries: int
    max_regenerations: int


class ApiConfig(BaseModel):
    max_question_chars: int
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
