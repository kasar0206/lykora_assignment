"""Persistent index: SQLite (chunks, metadata, FTS5/BM25) plus a FAISS flat inner-product index.

Two kinds of index entry point at a chunk:
  * `chunk` entries: the chunk text itself
  * `row` entries: one line per table row, so a table lookup can match the single row it needs

Both retrieval primitives return *chunk ids* with the best entry score per chunk.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

SCHEMA = """
CREATE TABLE documents (
    doc TEXT PRIMARY KEY, doc_set TEXT, version TEXT, title TEXT, url TEXT,
    chunk_count INTEGER, ingested_at TEXT
);
CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY, ordinal INTEGER, doc TEXT, section TEXT, anchor TEXT, url TEXT,
    kind TEXT, text TEXT, version_notes TEXT, start_line INTEGER
);
CREATE TABLE entries (
    entry_id INTEGER PRIMARY KEY, chunk_id TEXT, entry_kind TEXT, search_text TEXT
);
CREATE VIRTUAL TABLE entries_fts USING fts5(search_text, tokenize = "unicode61 tokenchars '_'");
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: str
    doc: str
    section: str
    anchor: str
    url: str
    kind: str
    text: str
    version_notes: list[dict[str, str]]
    version: str


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float


def fts_query(question: str) -> str:
    """Turn free text into a safe FTS5 query: quoted terms joined by OR."""
    terms = [t for t in re.findall(r"[A-Za-z0-9_]+", question) if len(t) > 1]
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))


def write_index(index_dir: Path, documents: list[dict], chunks: list[dict],
                entries: list[dict], vectors: np.ndarray, meta: dict[str, str]) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    db_path = index_dir / "chunks.sqlite"
    faiss_path = index_dir / "vectors.faiss"
    for p in (db_path, faiss_path):
        if p.exists():
            p.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    con.executemany(
        "INSERT INTO documents VALUES (:doc,:doc_set,:version,:title,:url,:chunk_count,:ingested_at)", documents)
    con.executemany(
        "INSERT INTO chunks VALUES (:chunk_id,:ordinal,:doc,:section,:anchor,:url,:kind,:text,:version_notes,:start_line)",
        chunks)
    con.executemany("INSERT INTO entries VALUES (:entry_id,:chunk_id,:entry_kind,:search_text)", entries)
    con.executemany("INSERT INTO entries_fts(rowid, search_text) VALUES (?, ?)",
                    [(e["entry_id"], e["search_text"]) for e in entries])
    con.executemany("INSERT INTO meta VALUES (?, ?)", list(meta.items()))
    con.commit()
    con.close()
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    faiss.write_index(index, str(faiss_path))


class IndexStore:
    def __init__(self, index_dir: Path) -> None:
        db_path, faiss_path = index_dir / "chunks.sqlite", index_dir / "vectors.faiss"
        if not db_path.exists() or not faiss_path.exists():
            raise FileNotFoundError(f"No index in {index_dir}. Run: python ingest.py")
        self._con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._faiss = faiss.read_index(str(faiss_path))
        self.meta = {r["key"]: r["value"] for r in self._con.execute("SELECT key, value FROM meta")}
        self._versions = {r["doc"]: r["version"] for r in self._con.execute("SELECT doc, version FROM documents")}

    # ---- lookups -------------------------------------------------------------------
    def get_chunks(self, chunk_ids: list[str]) -> list[StoredChunk]:
        if not chunk_ids:
            return []
        marks = ",".join("?" * len(chunk_ids))
        rows = {r["chunk_id"]: r for r in self._con.execute(
            f"SELECT * FROM chunks WHERE chunk_id IN ({marks})", chunk_ids)}
        return [self._to_chunk(rows[c]) for c in chunk_ids if c in rows]

    def all_chunks(self) -> list[StoredChunk]:
        return [self._to_chunk(r) for r in self._con.execute("SELECT * FROM chunks ORDER BY ordinal")]

    def documents(self) -> list[dict]:
        return [dict(r) for r in self._con.execute(
            "SELECT doc, doc_set, version, title, url, chunk_count, ingested_at FROM documents ORDER BY doc")]

    def _to_chunk(self, r: sqlite3.Row) -> StoredChunk:
        return StoredChunk(r["chunk_id"], r["doc"], r["section"], r["anchor"], r["url"], r["kind"], r["text"],
                           json.loads(r["version_notes"] or "[]"), self._versions.get(r["doc"], ""))

    # ---- retrieval primitives ------------------------------------------------------
    def dense_search(self, query_vec: np.ndarray, k: int) -> list[Hit]:
        """Top-k chunks by best entry similarity. Widens the entry search until k distinct chunks are found."""
        query = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        raw_k = min(self._faiss.ntotal, max(k * 4, k))
        while True:
            scores, ids = self._faiss.search(query, raw_k)
            owner = self._entry_owners([int(i) for i in ids[0] if i >= 0])
            best: dict[str, float] = {}
            for eid, score in zip(ids[0], scores[0]):
                if eid >= 0:
                    cid = owner[int(eid)]
                    best[cid] = max(best.get(cid, -1e9), float(score))
            if len(best) >= k or raw_k >= self._faiss.ntotal:
                return [Hit(c, s) for c, s in sorted(best.items(), key=lambda kv: -kv[1])[:k]]
            raw_k = min(self._faiss.ntotal, raw_k * 2)

    def bm25_search(self, question: str, k: int) -> list[Hit]:
        query = fts_query(question)
        if not query:
            return []
        limit = max(k * 4, k)
        while True:
            rows = self._con.execute(
                "SELECT rowid, bm25(entries_fts) AS score FROM entries_fts WHERE entries_fts MATCH ? "
                "ORDER BY score LIMIT ?", (query, limit)).fetchall()
            owner = self._entry_owners([int(r["rowid"]) for r in rows])
            best: dict[str, float] = {}
            for r in rows:
                cid = owner[int(r["rowid"])]
                best[cid] = max(best.get(cid, -1e9), -float(r["score"]))
            if len(best) >= k or len(rows) < limit:
                return [Hit(c, s) for c, s in sorted(best.items(), key=lambda kv: -kv[1])[:k]]
            limit *= 2

    def _entry_owners(self, entry_ids: list[int]) -> dict[int, str]:
        if not entry_ids:
            return {}
        marks = ",".join("?" * len(entry_ids))
        return {int(r["entry_id"]): r["chunk_id"] for r in self._con.execute(
            f"SELECT entry_id, chunk_id FROM entries WHERE entry_id IN ({marks})", entry_ids)}

    def close(self) -> None:
        self._con.close()
