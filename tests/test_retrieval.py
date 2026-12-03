from __future__ import annotations

from conftest import HashingEmbedder
from ragdoc.gold import gold_chunk_ids, is_hit, load_questions
from ragdoc.retrieval import Retriever, fuse
from ragdoc.store import Hit


def test_fuse_rewards_agreement(cfg):
    dense = [Hit("a", 0.9), Hit("b", 0.8), Hit("c", 0.7)]
    bm25 = [Hit("c", 9.0), Hit("b", 8.0), Hit("d", 7.0)]
    fused = fuse(dense, bm25, "hybrid", 4, cfg.retrieval)
    top_two = [r.chunk_id for r in fused][:2]
    assert set(top_two) == {"b", "c"}  # present in both lists beats first place in only one
    by_id = {r.chunk_id: r for r in fused}
    assert by_id["b"].dense_rank == 2 and by_id["b"].bm25_rank == 2
    assert by_id["a"].bm25_rank is None


def test_modes_and_k(store, cfg):
    r = Retriever(store, HashingEmbedder(), cfg.retrieval)
    for mode in ("dense", "bm25", "hybrid"):
        out = r.retrieve("Path.unlink missing_ok", mode=mode, k=5)
        assert 0 < len(out) <= 5
    assert r.retrieve("unlink", mode="bm25", k=3)[0].dense_rank is None


def test_every_answerable_question_has_gold_chunks(store, cfg):
    from pathlib import Path

    chunks = store.all_chunks()
    for q in load_questions(Path(__file__).resolve().parents[1] / "questions.jsonl"):
        gold = gold_chunk_ids(q, chunks)
        assert len(gold) == len(q.gold_passages)
        assert all(gold), q.id
        assert is_hit(gold, list(gold[0])) if gold else True
