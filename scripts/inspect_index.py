"""Inspect the index built by ingest.py. Run from the project root:

    python scripts/inspect_index.py                  # stats + one table example + one function-entry example
    python scripts/inspect_index.py --query "..."    # top-5 dense and BM25 hits for a question
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragdoc.config import ROOT, load_config  # noqa: E402
from ragdoc.store import IndexStore  # noqa: E402


def show(chunk, limit: int = 1200) -> None:
    print("-" * 78)
    print(f"{chunk.chunk_id}  [{chunk.kind}]  {chunk.doc}")
    print(f"section: {chunk.section}\nurl:     {chunk.url}")
    if chunk.version_notes:
        print(f"version notes: {chunk.version_notes}")
    print()
    print(chunk.text[:limit] + (" ..." if len(chunk.text) > limit else ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query")
    args = parser.parse_args()
    cfg = load_config()
    store = IndexStore(ROOT / cfg.paths.index_dir)
    chunks = store.all_chunks()
    print("Index meta:", store.meta)
    print("Chunks by kind:", dict(Counter(c.kind for c in chunks)))
    print("\nDocuments:")
    for d in store.documents():
        print(f"  {d['doc']:<45} {d['chunk_count']:>4} chunks   {d['version']}")

    if args.query:
        from ragdoc.embeddings import get_embedder

        embedder = get_embedder(cfg.embeddings)
        by_id = {c.chunk_id: c for c in chunks}
        for name, hits in (("DENSE", store.dense_search(embedder.embed_query(args.query), 5)),
                           ("BM25", store.bm25_search(args.query, 5))):
            print(f"\n{name} top 5 for: {args.query}")
            for h in hits:
                c = by_id[h.chunk_id]
                print(f"  {h.score:8.3f}  {c.chunk_id:<28} [{c.kind:<8}] {c.section[:70]}")
        return

    print("\n=== Example: table chunk ===")
    show(next(c for c in chunks if c.kind == "table" and "%V" in c.text))
    print("\n=== Example: function entry with a version note ===")
    show(next(c for c in chunks if c.section == "pathlib.PurePath.with_suffix()"))


if __name__ == "__main__":
    main()
