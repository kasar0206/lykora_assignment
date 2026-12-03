"""Gold-passage matching, shared by the retrieval ablation and by evaluate.py.

A gold passage is a quoted span; chunk boundaries never coincide with it exactly. A chunk "contains"
a gold passage when the normalised quote is a substring of the normalised chunk text and the chunk
comes from the same document. Because the chunker is tested to keep every quote whole, this is exact
rather than fuzzy. A question is a retrieval hit when at least one of its gold passages is contained
in a retrieved chunk.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .store import StoredChunk
from .textnorm import normalise


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    category: str
    gold_answer: str
    gold_passages: list[dict[str, str]]


def load_questions(path: Path) -> list[Question]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [Question(r["id"], r["question"], r["category"], r["gold_answer"], r["gold_passages"]) for r in rows]


def gold_chunk_ids(question: Question, chunks: list[StoredChunk]) -> list[set[str]]:
    """For each gold passage, the set of chunk ids that contain it."""
    normalised = {c.chunk_id: normalise(c.text) for c in chunks}
    result: list[set[str]] = []
    for passage in question.gold_passages:
        wanted = normalise(passage["quote"])
        result.append({c.chunk_id for c in chunks if c.doc == passage["doc"] and wanted in normalised[c.chunk_id]})
    return result


def is_hit(gold_sets: list[set[str]], chunk_ids: list[str]) -> bool:
    ids = set(chunk_ids)
    return any(g & ids for g in gold_sets)
