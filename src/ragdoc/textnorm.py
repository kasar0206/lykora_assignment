"""Text normalisation shared by the chunker, the evaluator and the tests.

`normalise` turns markup-bearing text into a comparable plain form so that a gold quote can be
matched against a chunk even when one side still carries reStructuredText or Markdown markup.
"""
from __future__ import annotations

import re

_ROLE = re.compile(r":[a-zA-Z]+:(?=`)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_REF = re.compile(r"\[([^\]]*)\]\[[^\]]*\]")
_MD_ROW = re.compile(r"^\s*\|(.*)\|\s*$", re.MULTILINE)
_MARKUP_CHARS = re.compile(r"[`*!~]")
_SPACES = re.compile(r"\s+")


def normalise(text: str) -> str:
    """Strip rst roles, Markdown links, backticks and emphasis; flatten Markdown table rows."""
    text = _ROLE.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _MD_REF.sub(r"\1", text)
    text = _MD_ROW.sub(lambda m: " | ".join(c.strip() for c in m.group(1).split("|")), text)
    text = _MARKUP_CHARS.sub("", text)
    return _SPACES.sub(" ", text).strip()


def slugify(title: str) -> str:
    """Heading to anchor id, the way Sphinx and MkDocs do it (lower case, hyphen separated)."""
    slug = re.sub(r"[^\w\s-]", "", title.lower())
    return re.sub(r"[\s_]+", "-", slug).strip("-")


def split_identifiers(text: str) -> str:
    """Extra lexical tokens: `missing_ok` also yields `missing ok`, `ConfigDict` yields `Config Dict`."""
    extra: list[str] = []
    seen: set[str] = set()
    for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        if "_" not in ident and not re.search(r"[a-z][A-Z]", ident):
            continue
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", ident).replace("_", " ").strip().lower()
        if spaced and spaced != ident.lower() and spaced not in seen:
            seen.add(spaced)
            extra.append(spaced)
    return " ".join(extra)
