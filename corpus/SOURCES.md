# Corpus sources

All files are unmodified copies of the documentation sources at the pinned tag. They are the
text the official sites are built from, kept in their native format (reStructuredText for the
Python docs, Markdown for Pydantic and FastAPI). Nothing is fetched at runtime.

| Set | Version pinned | Files (under `corpus/`) | Source |
|---|---|---|---|
| Python standard library | CPython tag `v3.14.5` | `python/datetime.rst`, `python/pathlib.rst`, `python/dataclasses.rst` | https://github.com/python/cpython/tree/v3.14.5/Doc/library (rendered: https://docs.python.org/3.14/library/) |
| Pydantic | tag `v2.14.4` | `pydantic/models.md`, `fields.md`, `validators.md`, `config.md`, `strict_mode.md`, `migration.md` | https://github.com/pydantic/pydantic/tree/v2.14.4/docs (rendered: https://docs.pydantic.dev/) |
| FastAPI | tag `0.165.0` | `fastapi/body.md`, `query-params-str-validations.md`, `path-params.md`, `response-model.md`, `handling-errors.md` | https://github.com/fastapi/fastapi/tree/0.165.0/docs/en/docs/tutorial (rendered: https://fastapi.tiangolo.com/tutorial/) |

Licences: Python documentation under the PSF licence, Pydantic and FastAPI under MIT. All permit
local copies.

Why these: `datetime` has format-code tables, `pathlib` has many near-identical methods
(`rename`/`replace`, `is_file`/`is_dir`), `pathlib`/`dataclasses`/Pydantic carry
"Changed in version" notes, and Pydantic, FastAPI and `dataclasses` overlap in topic
(validation, immutability, type coercion). Pydantic's migration page adds V1-vs-V2 tables.

Deliberately not in the corpus (used for the unanswerable questions): FastAPI dependency
injection, background tasks, file uploads and CORS/middleware.
