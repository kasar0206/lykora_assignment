from __future__ import annotations

from ragdoc.store import fts_query


def test_documents_listing(store):
    docs = {d["doc"]: d for d in store.documents()}
    assert len(docs) == 14
    assert docs["python/datetime.rst"]["chunk_count"] > 100
    assert docs["python/datetime.rst"]["ingested_at"]


def test_bm25_finds_table_row_by_its_content(store):
    top = [h.chunk_id for h in store.bm25_search("Which strftime directive gives the ISO 8601 week number?", 5)]
    chunk = store.get_chunks(top[:1])[0]
    assert "%V" in chunk.text, chunk.section


def test_bm25_finds_v2_replacement_table(store):
    top = store.get_chunks([h.chunk_id for h in store.bm25_search("replacement for the V1 dict() method model_dump", 3)])
    assert any("model_dump()" in c.text for c in top)


def test_row_views_collapse_to_parent_chunk(store):
    hits = store.bm25_search("os.path.basename", 10)
    ids = [h.chunk_id for h in hits]
    assert len(ids) == len(set(ids))
    assert any(store.get_chunks([i])[0].kind == "table" for i in ids)


def test_dense_search_returns_ranked_unique_chunks(store):
    from conftest import HashingEmbedder

    hits = store.dense_search(HashingEmbedder().embed_query("unlink missing_ok FileNotFoundError"), 5)
    assert len(hits) == 5 and len({h.chunk_id for h in hits}) == 5
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_fts_query_is_safe():
    assert fts_query('what is "x" AND (y)?') == '"what" OR "is" OR "AND"'
    assert fts_query("?!") == ""


def test_dense_and_bm25_return_k_distinct_chunks_despite_row_views(store):
    from conftest import HashingEmbedder

    q = "os.path.basename pathlib equivalent"
    assert len(store.dense_search(HashingEmbedder().embed_query(q), 8)) == 8
    assert len(store.bm25_search(q, 8)) == 8
