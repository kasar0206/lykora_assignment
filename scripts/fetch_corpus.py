"""Re-download the pinned documentation sources into corpus/ (needs internet, run once).

The repository already contains the files; this script documents exactly where each came from
and lets you re-create them. Run from the project root:  python scripts/fetch_corpus.py
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SETS = {
    "python": {
        "base": "https://raw.githubusercontent.com/python/cpython/v3.14.5/Doc/library/",
        "files": {"datetime.rst": "datetime.rst", "pathlib.rst": "pathlib.rst", "dataclasses.rst": "dataclasses.rst"},
    },
    "pydantic": {
        "base": "https://raw.githubusercontent.com/pydantic/pydantic/v2.14.4/docs/",
        "files": {
            "models.md": "concepts/models.md",
            "fields.md": "concepts/fields.md",
            "validators.md": "concepts/validators.md",
            "config.md": "concepts/config.md",
            "strict_mode.md": "concepts/strict_mode.md",
            "migration.md": "migration.md",
        },
    },
    "fastapi": {
        "base": "https://raw.githubusercontent.com/fastapi/fastapi/0.165.0/docs/en/docs/tutorial/",
        "files": {
            "body.md": "body.md",
            "query-params-str-validations.md": "query-params-str-validations.md",
            "path-params.md": "path-params.md",
            "response-model.md": "response-model.md",
            "handling-errors.md": "handling-errors.md",
        },
    },
}


def main() -> None:
    for name, spec in SETS.items():
        target_dir = ROOT / "corpus" / name
        target_dir.mkdir(parents=True, exist_ok=True)
        for local, remote in spec["files"].items():
            url = spec["base"] + remote
            with urllib.request.urlopen(url, timeout=60) as resp:
                (target_dir / local).write_bytes(resp.read())
            print(f"fetched {url}")


if __name__ == "__main__":
    main()
