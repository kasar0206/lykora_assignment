"""Check that every gold quote in questions.jsonl really occurs in the stored corpus.

Standalone (standard library only). Run from the project root:

    python scripts/verify_gold.py

For each question it checks the schema, the category counts, and that each gold quote is
a verbatim substring of the cited document after light markup normalisation: reStructuredText
roles, backticks, emphasis stars and Markdown links are stripped, and grid tables are
flattened to one "cell | cell | cell" line per row. Exit code 1 if anything fails.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "questions.jsonl"
CORPUS = ROOT / "corpus"

EXPECTED_COUNTS = {
    "single_passage": 9,
    "table_lookup": 4,
    "multi_document": 2,
    "version_dependent": 1,
    "unanswerable": 4,
}
REQUIRED_KEYS = {"id", "question", "category", "gold_answer", "gold_passages"}
GRID_BORDER = re.compile(r"^\s*\+[-=+]+\+\s*$")


def flatten_grid_tables(text: str) -> str:
    """Replace reStructuredText grid tables with one line per row, cells joined by ' | '."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        if not GRID_BORDER.match(lines[i]):
            out.append(lines[i])
            i += 1
            continue
        block: list[str] = []
        while i < len(lines) and lines[i].strip().startswith(("+", "|")):
            block.append(lines[i])
            i += 1
        bounds = [m.start() for m in re.finditer(r"\+", block[0])]
        row: list[list[str]] = [[] for _ in range(len(bounds) - 1)]
        has_content = False
        for line in block:
            if GRID_BORDER.match(line):
                if has_content:
                    out.append(" | ".join(" ".join(cell).strip() for cell in row))
                row = [[] for _ in range(len(bounds) - 1)]
                has_content = False
                continue
            for c in range(len(bounds) - 1):
                piece = line[bounds[c] + 1 : bounds[c + 1]].strip().lstrip("|").strip()
                if piece:
                    row[c].append(piece)
                    has_content = True
    return "\n".join(out)


def normalise(text: str) -> str:
    text = flatten_grid_tables(text)
    text = re.sub(r":[a-zA-Z]+:(?=`)", "", text)          # rst roles
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # markdown links
    text = re.sub(r"\[([^\]]*)\]\[[^\]]*\]", r"\1", text)  # markdown reference links
    text = re.sub(r"^\s*\|(.*)\|\s*$", lambda m: " | ".join(c.strip() for c in m.group(1).split("|")),
                  text, flags=re.MULTILINE)                  # markdown table rows
    text = re.sub(r"[`*!~]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def main() -> int:
    problems: list[str] = []
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 20:
        problems.append(f"expected 20 questions, found {len(rows)}")
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        problems.append("duplicate ids")
    counts = Counter(r.get("category") for r in rows)
    if dict(counts) != EXPECTED_COUNTS:
        problems.append(f"category counts {dict(counts)} != {EXPECTED_COUNTS}")

    cache: dict[str, str] = {}
    n_quotes = 0
    for r in rows:
        missing = REQUIRED_KEYS - r.keys()
        if missing:
            problems.append(f"{r.get('id')}: missing keys {sorted(missing)}")
            continue
        passages = r["gold_passages"]
        if r["category"] == "unanswerable" and passages:
            problems.append(f"{r['id']}: unanswerable must have empty gold_passages")
        if r["category"] != "unanswerable" and not passages:
            problems.append(f"{r['id']}: answerable question without gold_passages")
        if r["category"] == "multi_document" and len({p["doc"] for p in passages}) < 2:
            problems.append(f"{r['id']}: multi_document needs passages from two documents")
        for p in passages:
            n_quotes += 1
            path = CORPUS / p["doc"]
            if not path.exists():
                problems.append(f"{r['id']}: document not found: {p['doc']}")
                continue
            if p["doc"] not in cache:
                cache[p["doc"]] = normalise(path.read_text(encoding="utf-8"))
            quote = re.sub(r"\s+", " ", p["quote"]).strip()
            if quote not in cache[p["doc"]]:
                problems.append(f"{r['id']}: quote NOT found in {p['doc']}: {quote[:90]!r}")

    print(f"{len(rows)} questions, {n_quotes} gold quotes checked, categories {dict(counts)}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(" -", p)
        return 1
    print("All gold quotes found verbatim in the corpus.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
