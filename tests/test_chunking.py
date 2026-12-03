from __future__ import annotations

import json
from pathlib import Path

from ragdoc.textnorm import normalise

ROOT = Path(__file__).resolve().parents[1]


def _questions() -> list[dict]:
    return [json.loads(x) for x in (ROOT / "questions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def test_every_gold_quote_survives_chunking_whole(chunks):
    """No gold span may be cut across chunk boundaries."""
    for q in _questions():
        for p in q["gold_passages"]:
            wanted = normalise(p["quote"])
            assert any(c.doc == p["doc"] and wanted in normalise(c.text) for c in chunks), (q["id"], p["quote"])


def test_chunks_respect_size_limit_and_have_citation_metadata(chunks, cfg):
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        assert len(c.text) <= cfg.chunking.max_chars
        assert c.doc and c.section and c.url.startswith("https://") and c.version


def test_table_chunks_keep_header_and_whole_rows(chunks):
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) >= 10
    iso = next(c for c in tables if "%V" in c.text and "ISO 8601 week" in c.text)
    assert "Directive | Meaning | Example" in iso.text
    row = next(line for line in iso.text.splitlines() if line.startswith("`%V`"))
    assert "Week 01 is the week containing Jan 4." in row  # the whole row, not a fragment
    migration = next(c for c in tables if "dict()" in c.text and "model_dump()" in c.text)
    assert "Pydantic V1 | Pydantic V2" in migration.text
    assert migration.views and all("model" in v or "Pydantic V1" in v for v in migration.views)


def test_every_table_part_repeats_its_header(chunks):
    for c in (c for c in chunks if c.kind == "table" and c.doc.endswith("pathlib.rst")):
        assert "os and os.path | pathlib" in c.text or "Pattern | Meaning" in c.text


def test_function_entry_keeps_signature_and_version_note(chunks):
    entry = next(c for c in chunks if c.section == "pathlib.PurePath.with_suffix()")
    assert entry.kind == "function"
    assert entry.text.startswith("pathlib.PurePath.with_suffix(suffix)")
    assert "Changed in version 3.14" in entry.text
    assert entry.version_notes and entry.version_notes[0]["version"] == "3.14"
    assert entry.anchor == "pathlib.PurePath.with_suffix"
    assert entry.url.endswith("#pathlib.PurePath.with_suffix")


def test_near_identical_entries_stay_separate(chunks):
    rename = next(c for c in chunks if c.section == "pathlib.Path.rename()")
    replace = next(c for c in chunks if c.section == "pathlib.Path.replace()")
    assert "FileExistsError" in rename.text and "FileExistsError" not in replace.text


def test_split_entries_repeat_signature(chunks):
    parts = [c for c in chunks if c.section.startswith("dataclasses.dataclass")]
    assert len(parts) > 1
    assert all(p.text.startswith("@dataclasses.dataclass(") for p in parts)


def test_markup_is_cleaned(chunks):
    sample = next(c for c in chunks if c.section == "pathlib.Path.unlink()")
    assert ":exc:" not in sample.text and "``" not in sample.text
    assert "FileNotFoundError" in sample.text
