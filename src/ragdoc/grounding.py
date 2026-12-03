"""Deterministic grounding checks, run before the LLM verifier.

A small model answering from memory typically gets the prose right and a specific wrong: an
exception name, a parameter, a format code, a version number. Those "salient terms" are cheap to
extract and must appear verbatim in the cited passages (or in the question itself). This check
costs no LLM call, so a failure here skips the LLM verifier and goes straight to regeneration.
"""
from __future__ import annotations

import re

from .textnorm import normalise

_BACKTICK = re.compile(r"`([^`]+)`")
_DIRECTIVE = re.compile(r"%:?[A-Za-z]")
_DOTTED = re.compile(r"\b[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)+(?:\(\))?")
_SNAKE_OR_DUNDER = re.compile(r"\b\w*_\w+(?:\(\))?")
_CAMEL = re.compile(r"\b[A-Za-z]*[a-z][A-Z]\w*")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.:\-T]\d+)+(?![\w])|(?<![\w.])\d{2,}(?![\w.])")


def _clean(term: str) -> str:
    term = term.strip().strip(".,;:!?\"'").removesuffix("()").strip()
    # format codes are case-sensitive (%U is not %u); everything else is compared case-insensitively
    return term if term.startswith("%") else term.lower()


def salient_terms(answer: str) -> list[str]:
    """Code-like and numeric terms in an answer, normalised, in order of first appearance."""
    found: list[str] = []
    found += [m.group(1) for m in _BACKTICK.finditer(answer)]
    plain = _BACKTICK.sub(" ", answer)
    for rx in (_DIRECTIVE, _DOTTED, _SNAKE_OR_DUNDER, _CAMEL, _NUMBER):
        found += [m.group(0) for m in rx.finditer(plain)]
    out: list[str] = []
    for term in found:
        t = _clean(term)
        if not t or t in out:
            continue
        if "." in t and all(len(seg) <= 1 for seg in t.split(".")):  # "e.g", "i.e"
            continue
        out.append(t)
    return out


_WORD = re.compile(r"[a-z0-9_%]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def _content_words(text: str, stopwords: frozenset[str]) -> list[str]:
    return [w for w in _WORD.findall(normalise(text).lower()) if len(w) > 1 and w not in stopwords]


def sentence_support(answer: str, sources: list[str], question: str, stopwords: frozenset[str]) -> float:
    """Lowest, over the answer's sentences, fraction of content words found in the sources or question.

    A cheap, soft signal: a sentence built from words the passages never use is probably not from
    them. It cannot see negation, so it never decides alone (see graph.verify).
    """
    vocab = set(_content_words(" ".join(sources + [question]), stopwords))
    scores = []
    for sentence in (s for s in _SENTENCE.split(answer) if s.strip()):
        words = _content_words(sentence, stopwords)
        if words:
            scores.append(sum(w in vocab for w in words) / len(words))
    return min(scores) if scores else 0.0


def unsupported_terms(answer: str, sources: list[str], question: str) -> list[str]:
    """Salient terms of the answer that appear neither in the cited sources nor in the question."""
    exact = normalise(" ".join(sources + [question]))
    haystack = exact.lower()
    haystack_nospace = haystack.replace(" ", "")
    missing = []
    for term in salient_terms(answer):
        if term.startswith("%"):
            if term in exact:
                continue
        elif term in haystack or term.replace(" ", "") in haystack_nospace:
            continue
        missing.append(term)
    return missing
