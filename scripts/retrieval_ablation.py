"""Retrieval ablation over the 16 answerable questions: dense vs BM25 vs hybrid, with and without
table-row indexing. Needs the embedding model (offline). Run from the project root:

    python scripts/retrieval_ablation.py

Writes docs/retrieval_ablation.md and docs/retrieval_ablation.json. hit@k is the fraction of questions where
at least one gold passage sits in a chunk among the first k retrieved (see src/ragdoc/gold.py for matching).
"""
from __future__ import annotations

import json
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragdoc.config import ROOT, Config, load_config  # noqa: E402
from ragdoc.embeddings import Embedder, get_embedder  # noqa: E402
from ragdoc.gold import gold_chunk_ids, is_hit, load_questions  # noqa: E402
from ragdoc.ingest import build_index  # noqa: E402
from ragdoc.retrieval import Retriever  # noqa: E402
from ragdoc.store import IndexStore  # noqa: E402

MODES = ("dense", "bm25", "hybrid")
CATEGORIES = ("single_passage", "table_lookup", "multi_document", "version_dependent")


def evaluate_variant(cfg: Config, embedder: Embedder, corpus_root: Path, rows: bool, ks: tuple[int, int]) -> dict:
    variant_cfg = cfg.model_copy(deep=True)
    variant_cfg.chunking.index_table_rows = rows
    with tempfile.TemporaryDirectory() as tmp:
        build_index(variant_cfg, embedder, corpus_root, Path(tmp))
        store = IndexStore(Path(tmp))
        chunks = store.all_chunks()
        questions = load_questions(ROOT / cfg.paths.questions_file)
        retriever = Retriever(store, embedder, cfg.retrieval)
        out: dict = {"modes": {}, "scores": {}}
        for mode in MODES:
            per_cat: dict[str, list[tuple[bool, bool, float]]] = defaultdict(list)
            misses = []
            for q in questions:
                if q.category == "unanswerable":
                    continue
                gold = gold_chunk_ids(q, chunks)
                ranked = [r.chunk_id for r in retriever.retrieve(q.question, mode=mode, k=max(ks))]
                hit_small, hit_big = is_hit(gold, ranked[: ks[0]]), is_hit(gold, ranked)
                rr = next((1 / (i + 1) for i, c in enumerate(ranked) if any(c in g for g in gold)), 0.0)
                per_cat[q.category].append((hit_small, hit_big, rr))
                if not hit_big:
                    misses.append({"id": q.id, "question": q.question, "gold_chunks": [sorted(g) for g in gold],
                                   "top3": ranked[:3]})
            out["modes"][mode] = {"per_cat": per_cat, "misses": misses}
        # score distributions that inform the sufficiency grader (top-1 raw scores)
        dist: dict[str, dict[str, list[float]]] = {"answerable": defaultdict(list), "unanswerable": defaultdict(list)}
        for q in questions:
            group = "unanswerable" if q.category == "unanswerable" else "answerable"
            d = retriever.retrieve(q.question, mode="dense", k=1)
            b = retriever.retrieve(q.question, mode="bm25", k=1)
            dist[group]["dense_top1"].append(d[0].score if d else 0.0)
            dist[group]["bm25_top1"].append(b[0].score if b else 0.0)
        out["scores"] = {g: dict(v) for g, v in dist.items()}
        store.close()
    return out


def fmt(per_cat: dict, ks: tuple[int, int]) -> list[str]:
    lines = [f"| category | n | hit@{ks[0]} | hit@{ks[1]} | MRR |", "|---|---|---|---|---|"]
    all_rows: list[tuple[bool, bool, float]] = []
    for cat in CATEGORIES:
        rows = per_cat.get(cat, [])
        all_rows += rows
        if rows:
            n = len(rows)
            lines.append(f"| {cat} | {n} | {sum(r[0] for r in rows)}/{n} | {sum(r[1] for r in rows)}/{n} | "
                         f"{sum(r[2] for r in rows) / n:.2f} |")
    n = len(all_rows)
    lines.append(f"| **all answerable** | {n} | {sum(r[0] for r in all_rows)}/{n} | "
                 f"{sum(r[1] for r in all_rows)}/{n} | {sum(r[2] for r in all_rows) / n:.2f} |")
    return lines


def main() -> None:
    cfg = load_config()
    ks = (cfg.retrieval.retained_k, cfg.retrieval.top_k)
    embedder = get_embedder(cfg.embeddings)
    corpus_root = ROOT / cfg.paths.corpus_dir
    report = [f"# Retrieval ablation (k = {ks[0]} retained, {ks[1]} retrieved; 16 answerable questions)\n",
              f"Embedding model: {cfg.embeddings.model}. Hybrid = reciprocal rank fusion "
              f"(dense weight {cfg.retrieval.dense_weight}, BM25 weight {cfg.retrieval.bm25_weight}, "
              f"rrf_k {cfg.retrieval.rrf_k}).\n"]
    dump: dict = {}
    for rows in (True, False):
        result = evaluate_variant(cfg, embedder, corpus_root, rows, ks)
        label = "table rows indexed separately" if rows else "table chunks only (no row views)"
        report.append(f"\n## Variant: {label}\n")
        for mode in MODES:
            report.append(f"\n### {mode}\n")
            report += fmt(result["modes"][mode]["per_cat"], ks)
            for m in result["modes"][mode]["misses"]:
                report.append(f"\n- miss {m['id']}: {m['question']}  (gold chunk(s) {m['gold_chunks']}, top-3 {m['top3']})")
        report.append("\n### Top-1 raw score, answerable vs unanswerable (informs the sufficiency grader)\n")
        report.append("| group | signal | min | median | max |\n|---|---|---|---|---|")
        for group, sig in result["scores"].items():
            for name, vals in sig.items():
                report.append(f"| {group} | {name} | {min(vals):.3f} | {statistics.median(vals):.3f} | {max(vals):.3f} |")
        dump[label] = {m: {c: [list(r) for r in rs] for c, rs in v["per_cat"].items()}
                       for m, v in result["modes"].items()}
        dump[label]["scores"] = result["scores"]
    text = "\n".join(report) + "\n"
    out_dir = ROOT / "docs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "retrieval_ablation.md").write_text(text, encoding="utf-8")
    (out_dir / "retrieval_ablation.json").write_text(json.dumps(dump, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
