"""Shared fixtures. Tests use a deterministic hashing embedder so they run offline and fast."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragdoc.config import Config, load_config  # noqa: E402
from ragdoc.ingest import build_index, collect_chunks  # noqa: E402
from ragdoc.store import IndexStore  # noqa: E402


class HashingEmbedder:
    """Bag-of-words hashing embedder: not semantic, but deterministic and enough to test plumbing."""

    dim = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9_]+", text.lower()):
            v[hash(tok) % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config()


@pytest.fixture(scope="session")
def chunks(cfg: Config):
    return collect_chunks(cfg, ROOT / "corpus")[0]


@pytest.fixture(scope="session")
def store(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> IndexStore:
    index_dir = tmp_path_factory.mktemp("index")
    build_index(cfg, HashingEmbedder(), ROOT / "corpus", index_dir)
    return IndexStore(index_dir)
