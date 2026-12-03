"""Query-focused compression and the LLM's view of a passage."""
from __future__ import annotations

from ragdoc.passages import Passage, compress, llm_view, query_terms

REPLACE = """dataclasses.replace(obj, /, **changes)

Creates a new object of the same type as obj, replacing fields with values from changes.  If obj is not a Data
Class, raises TypeError.  If keys in changes are not field names of the given dataclass, raises TypeError.

The newly returned object is created by calling the __init__ method of the dataclass.  This ensures that
__post_init__, if present, is also called.

Init-only variables without default values, if any exist, must be specified on the call to replace so that
they can be passed to __init__ and __post_init__.

Be forewarned about how `init=False` fields work during a call to replace.  They are not copied from the source
object, but rather are initialized in __post_init__, if they're initialized at all.  It is expected that
`init=False` fields will be rarely and judiciously used."""


def test_short_chunks_are_shown_whole():
    assert compress("short text", "prose", {"text"}, 450) == "short text"


def test_compression_keeps_the_sentence_that_answers_despite_inflection():
    view = compress(REPLACE, "function", query_terms(["Does dataclasses.replace() call __post_init__?"]), 450)
    assert len(view) <= 450 + 20
    assert "__post_init__, if present, is also called." in view
    assert view.startswith("dataclasses.replace(obj")


def test_llm_view_has_no_double_quotes():
    p = Passage(chunk_id="x", doc="d", section="s", url="u", version="v", kind="prose",
                text='A single dot ("`.`") is considered a valid suffix.', dense_score=None)
    assert '"' not in llm_view(p, set(), 450)
