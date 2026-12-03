"""Ingestion: parse the pinned documentation, chunk it, embed it and write the local index.

Run once before the service starts, from the project root:

    python ingest.py
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .chunking import Chunk, chunk_document
from .config import ROOT, Config, load_config
from .embeddings import Embedder, get_embedder
from .store import write_index
from .textnorm import split_identifiers


def search_text(chunk: Chunk) -> str:
    """What gets embedded and lexically indexed for a chunk: context + text + split identifiers."""
    head = f"{chunk.doc_title} | {chunk.section}"
    body = f"{head}\n{chunk.text}"
    return f"{body}\n{split_identifiers(body)}".strip()


def collect_chunks(cfg: Config, corpus_root: Path) -> tuple[list[Chunk], list[dict]]:
    chunks: list[Chunk] = []
    documents: list[dict] = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for cset in cfg.corpus.sets:
        folder = corpus_root / cset.dir
        for path in sorted(p for p in folder.iterdir() if p.suffix in (".rst", ".md")):
            doc = f"{cset.dir}/{path.name}"
            doc_chunks = chunk_document(path, doc, cset, cfg.chunking)
            chunks.extend(doc_chunks)
            url = cset.url_overrides.get(path.stem) or cset.url_template.format(stem=path.stem)
            documents.append({
                "doc": doc, "doc_set": cset.name, "version": cset.version,
                "title": doc_chunks[0].doc_title if doc_chunks else path.stem,
                "url": url, "chunk_count": len(doc_chunks), "ingested_at": now,
            })
    return chunks, documents


def corpus_hash(corpus_root: Path, cfg: Config) -> str:
    digest = hashlib.sha256()
    for cset in cfg.corpus.sets:
        for path in sorted((corpus_root / cset.dir).iterdir()):
            if path.suffix in (".rst", ".md"):
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def build_index(cfg: Config, embedder: Embedder, corpus_root: Path, index_dir: Path) -> dict[str, int]:
    chunks, documents = collect_chunks(cfg, corpus_root)
    entries: list[dict] = []
    chunk_rows: list[dict] = []
    for ordinal, chunk in enumerate(chunks):
        chunk_rows.append({
            "chunk_id": chunk.chunk_id, "ordinal": ordinal, "doc": chunk.doc, "section": chunk.section,
            "anchor": chunk.anchor, "url": chunk.url, "kind": chunk.kind, "text": chunk.text,
            "version_notes": json.dumps(chunk.version_notes), "start_line": chunk.start_line,
        })
        entries.append({"entry_id": len(entries), "chunk_id": chunk.chunk_id, "entry_kind": "chunk",
                        "search_text": search_text(chunk)})
        for view in chunk.views:
            entries.append({"entry_id": len(entries), "chunk_id": chunk.chunk_id, "entry_kind": "row",
                            "search_text": view})
    start = time.perf_counter()
    vectors = embedder.embed_documents([e["search_text"] for e in entries])
    embed_s = time.perf_counter() - start
    meta = {
        "embedding_model": cfg.embeddings.model,
        "embedding_dim": str(vectors.shape[1]),
        "ingested_at": documents[0]["ingested_at"] if documents else "",
        "corpus_hash": corpus_hash(corpus_root, cfg),
        "index_table_rows": str(cfg.chunking.index_table_rows),
        "max_chars": str(cfg.chunking.max_chars),
        "n_chunks": str(len(chunks)),
        "n_entries": str(len(entries)),
    }
    write_index(index_dir, documents, chunk_rows, entries, vectors, meta)
    stats = Counter(c.kind for c in chunks)
    print(f"Indexed {len(documents)} documents, {len(chunks)} chunks, {len(entries)} index entries "
          f"(embedding took {embed_s:.1f}s)")
    print("Chunks by kind: " + ", ".join(f"{k}={v}" for k, v in sorted(stats.items())))
    return dict(stats)


def main() -> None:
    cfg = load_config()
    corpus_root = ROOT / cfg.paths.corpus_dir
    index_dir = ROOT / cfg.paths.index_dir
    embedder = get_embedder(cfg.embeddings)
    build_index(cfg, embedder, corpus_root, index_dir)
    print(f"Index written to {index_dir}")


if __name__ == "__main__":
    main()
