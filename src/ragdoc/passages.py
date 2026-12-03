"""Passages as carried in graph state, and how they are shown to the LLM.

On a 4-core CPU, reading the prompt costs ~35 tokens/s, so passage length is the main latency lever.
Chunks longer than `retrieval.passage_chars` are compressed around the query: the first block
(signature, table header or opening paragraph) is always kept, then the blocks (paragraphs, or
table rows) that share the most terms with the queries, in their original order. Short chunks,
which are the majority (median 590 chars), are shown whole. Citations always point at the full chunk.
"""
from __future__ import annotations

import math
import re
from typing import TypedDict

STOPWORDS = frozenset(
    "a an and are as at be by can do does doesn for from get how i if in into is it its me my of on or "
    "so that the their there this to was what when where which who why will with without you your "
    "should would could did use using used".split()
)
OMITTED = "[...]"


class Passage(TypedDict):
    chunk_id: str
    doc: str
    section: str
    url: str
    version: str
    kind: str
    text: str                    # full chunk text; compression happens only when rendering a prompt
    dense_score: float | None    # best cosine similarity any query gave this chunk


def query_terms(queries: list[str]) -> set[str]:
    terms: set[str] = set()
    for q in queries:
        for tok in re.findall(r"[A-Za-z0-9_%]+", q.lower()):
            if len(tok) > 1 and tok not in STOPWORDS:
                terms.add(tok)
                terms.update(p for p in tok.split("_") if len(p) > 2)
    return terms


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\"(])")


def _is_code(paragraph: str) -> bool:
    first = paragraph.lstrip("\n").split("\n", 1)[0]
    return first.startswith((">>>", "    ", "```", "~~~")) or first.rstrip().endswith(":")


def _units(text: str, kind: str) -> list[tuple[int, str]]:
    """(paragraph index, text) units: table rows, sentences of prose paragraphs, or whole code blocks."""
    if kind == "table":
        lines = text.splitlines()
        head_end = next((i for i, line in enumerate(lines) if " | " in line), 0) + 1
        return [(0, "\n".join(lines[:head_end]))] + [(i, line) for i, line in enumerate(lines[head_end:], start=1)]
    units: list[tuple[int, str]] = []
    for p, para in enumerate(b for b in text.split("\n\n") if b.strip()):
        if p == 0 or _is_code(para):
            units.append((p, para))
        else:
            units += [(p, s) for s in _SENTENCE_END.split(para.strip()) if s.strip()]
    return units


def _stem(tok: str) -> str:
    """Crude suffix stripping for plain words, so "called" matches "call" (run 2, q04: the sentence
    "__post_init__ ... is also called" was dropped by compression). Identifiers are left alone."""
    if re.search(r"[\d_%]", tok):
        return tok
    for suffix in ("ing", "ed", "es", "s"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3 and not tok.endswith("ss"):
            tok = tok[: -len(suffix)]
            break
    return tok[:-1] if tok.endswith("e") and len(tok) > 3 else tok


def _score(unit: str, terms: set[str]) -> float:
    toks = re.findall(r"[a-z0-9_%]+", unit.lower())
    if not toks:
        return 0.0
    stems = {_stem(t) for t in terms}
    # identifiers, format codes and numbers are more specific than plain words
    hits = sum(2.0 if re.search(r"[\d_%]", t) else 1.0 for t in set(toks) if _stem(t) in stems)
    return hits / math.sqrt(len(toks))


def compress(text: str, kind: str, terms: set[str], budget: int) -> str:
    """Query-focused view of a chunk within `budget` characters (head + best units, original order)."""
    if len(text) <= budget:
        return text
    units = _units(text, kind)
    head = units[0][1][: budget // 3]
    used = len(head)
    keep: set[int] = set()
    for i in sorted(range(1, len(units)), key=lambda i: -_score(units[i][1], terms)):
        if _score(units[i][1], terms) == 0:
            break
        if used + len(units[i][1]) + 2 <= budget:
            keep.add(i)
            used += len(units[i][1]) + 2
    row_sep = "\n" if kind == "table" else "\n\n"
    out = head
    prev = 0
    for i in sorted(keep):
        if i != prev + 1:
            out += row_sep + OMITTED
        same_para = i == prev + 1 and units[i][0] == units[prev][0] and kind != "table"
        out += (" " if same_para else row_sep) + units[i][1]
        prev = i
    if prev != len(units) - 1:
        out += row_sep + OMITTED
    return out


def llm_view(p: Passage, terms: set[str], budget: int) -> str:
    """What the LLM reads of a passage: the compressed text with double quotes made single. The model
    answers in JSON, and copying `("`.`")` from the docs ended its JSON string early (run 3, q16:
    quote "A single dot (" and an answer cut off and inverted)."""
    return compress(p["text"], p["kind"], terms, budget).replace('"', "'")


def render_context(passages: list[Passage], labels: list[int], terms: set[str], budget: int) -> str:
    """Numbered passages with their source, for generation and verification."""
    parts = []
    for label, p in zip(labels, passages):
        parts.append(f"[{label}] {p['doc']} | {p['section']} | {p['version']}\n{llm_view(p, terms, budget)}")
    return "\n\n".join(parts)
