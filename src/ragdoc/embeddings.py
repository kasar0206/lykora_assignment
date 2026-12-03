"""Embedding layer behind a small interface. Swapping models is a change in config.yaml.

Providers:
  sentence_transformers  loads a model saved on local disk (default, fully offline)
  ollama                 calls an embedding model served by a local Ollama (for example nomic-embed-text)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import ROOT, EmbeddingConfig


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, cfg: EmbeddingConfig) -> None:
        # The model is loaded from a local folder; forbid any Hugging Face Hub call at runtime.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        path = Path(cfg.local_dir)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise FileNotFoundError(
                f"Embedding model not found at {path}. Run: python scripts/download_models.py"
            )
        self._model = SentenceTransformer(str(path), device=cfg.device)
        self._cfg = cfg
        getter = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(getter())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts, batch_size=self._cfg.batch_size, normalize_embeddings=True,
            show_progress_bar=len(texts) > 64, convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self._model.encode(
            [self._cfg.query_prefix + text], normalize_embeddings=True, convert_to_numpy=True
        )
        return np.asarray(vec, dtype=np.float32)[0]


class OllamaEmbedder:
    def __init__(self, cfg: EmbeddingConfig, base_url: str = "http://localhost:11434") -> None:
        import httpx

        self._client = httpx.Client(base_url=base_url, timeout=60)
        self._cfg = cfg
        self.dim = int(self._embed(["dimension probe"]).shape[1])

    def _embed(self, texts: list[str]) -> np.ndarray:
        resp = self._client.post("/api/embed", json={"model": self._cfg.model, "input": texts})
        resp.raise_for_status()
        vecs = np.asarray(resp.json()["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(norms, 1e-12, None)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        batches = [self._embed(texts[i : i + self._cfg.batch_size]) for i in range(0, len(texts), self._cfg.batch_size)]
        return np.vstack(batches)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self._cfg.query_prefix + text])[0]


def get_embedder(cfg: EmbeddingConfig) -> Embedder:
    if cfg.provider == "sentence_transformers":
        return SentenceTransformerEmbedder(cfg)
    if cfg.provider == "ollama":
        return OllamaEmbedder(cfg)
    raise ValueError(f"unknown embedding provider: {cfg.provider}")
