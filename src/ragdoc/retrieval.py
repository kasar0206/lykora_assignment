"""Retrieval: dense, BM25 and hybrid (weighted reciprocal rank fusion) over the local index.

Every result keeps the rank each retriever gave it, so a failed query can be traced afterwards.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import RetrievalConfig
from .embeddings import Embedder
from .store import Hit, IndexStore


@dataclass(frozen=True)
class Retrieved:
    chunk_id: str
    score: float            # fused score (hybrid) or the raw retriever score
    dense_rank: int | None  # 1-based rank in the dense list, None if absent
    bm25_rank: int | None
    dense_score: float | None
    bm25_score: float | None


class Retriever:
    def __init__(self, store: IndexStore, embedder: Embedder, cfg: RetrievalConfig) -> None:
        self._store, self._embedder, self._cfg = store, embedder, cfg

    def retrieve(self, question: str, mode: str | None = None, k: int | None = None) -> list[Retrieved]:
        mode = mode or self._cfg.mode
        k = k or self._cfg.top_k
        depth = max(self._cfg.candidate_depth, k)
        dense: list[Hit] = []
        bm25: list[Hit] = []
        if mode in ("dense", "hybrid"):
            dense = self._store.dense_search(self._embedder.embed_query(question), depth)
        if mode in ("bm25", "hybrid"):
            bm25 = self._store.bm25_search(question, depth)
        if mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(f"unknown retrieval mode: {mode}")
        return fuse(dense, bm25, mode, k, self._cfg)

    def retrieve_many(self, queries: list[str], k: int) -> list[Retrieved]:
        """Retrieve for each query and fuse the ranked lists with reciprocal rank fusion.

        Used by the corrective loop: the original question plus rewritten sub-queries. A chunk keeps
        the best dense score any query gave it (the grader's off-topic floor reads it).
        """
        if len(queries) == 1:
            return self.retrieve(queries[0], k=k)
        fused: dict[str, float] = {}
        best: dict[str, Retrieved] = {}
        for query in queries:
            for rank, r in enumerate(self.retrieve(query, k=k), start=1):
                fused[r.chunk_id] = fused.get(r.chunk_id, 0.0) + 1.0 / (self._cfg.rrf_k + rank)
                prev = best.get(r.chunk_id)
                if prev is None or (r.dense_score or 0.0) > (prev.dense_score or 0.0):
                    best[r.chunk_id] = r
        ranked = sorted(fused, key=lambda c: -fused[c])[:k]
        return [Retrieved(c, fused[c], best[c].dense_rank, best[c].bm25_rank, best[c].dense_score,
                          best[c].bm25_score) for c in ranked]


def fuse(dense: list[Hit], bm25: list[Hit], mode: str, k: int, cfg: RetrievalConfig) -> list[Retrieved]:
    d_rank = {h.chunk_id: i + 1 for i, h in enumerate(dense)}
    b_rank = {h.chunk_id: i + 1 for i, h in enumerate(bm25)}
    d_score = {h.chunk_id: h.score for h in dense}
    b_score = {h.chunk_id: h.score for h in bm25}
    scores: dict[str, float] = {}
    for cid in set(d_rank) | set(b_rank):
        if mode == "dense":
            scores[cid] = d_score[cid]
        elif mode == "bm25":
            scores[cid] = b_score[cid]
        else:
            scores[cid] = (
                cfg.dense_weight / (cfg.rrf_k + d_rank[cid]) if cid in d_rank else 0.0
            ) + (cfg.bm25_weight / (cfg.rrf_k + b_rank[cid]) if cid in b_rank else 0.0)
    ranked = sorted(scores, key=lambda c: (-scores[c], d_rank.get(c, 10**6), b_rank.get(c, 10**6)))[:k]
    return [Retrieved(c, scores[c], d_rank.get(c), b_rank.get(c), d_score.get(c), b_score.get(c)) for c in ranked]
