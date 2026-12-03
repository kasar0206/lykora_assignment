# RAG Q&A assistant over pinned Python documentation

A retrieval-augmented assistant that answers developer questions from a fixed, local copy of Python,
Pydantic and FastAPI documentation, cites the exact section it used, and refuses when the documents
do not cover the question. Everything runs on CPU with no network: a LangGraph workflow (retrieve →
grade → retry or refuse → generate → verify) behind a FastAPI service, a local Ollama model and a
local embedding model.

Submission date: **3 December 2026**. Report: `docs/report.pdf` (built from `docs/report.html` with a
browser's print-to-PDF; at most 5 pages).

## Corpus (pinned, stored in `corpus/`, never fetched at runtime)

Five documentation sets: three Python module references (`datetime`, `pathlib`, `dataclasses`),
Pydantic and FastAPI.

| Set | Version | Files | Source |
|---|---|---|---|
| Python standard library | 3.14, CPython tag `v3.14.5` | `python/datetime.rst`, `pathlib.rst`, `dataclasses.rst` | https://github.com/python/cpython/tree/v3.14.5/Doc/library (rendered at https://docs.python.org/3.14/library/) |
| Pydantic | `v2.14.4` | `pydantic/models.md`, `fields.md`, `validators.md`, `config.md`, `strict_mode.md`, `migration.md` | https://github.com/pydantic/pydantic/tree/v2.14.4/docs (rendered at https://docs.pydantic.dev/) |
| FastAPI | `0.165.0` | `fastapi/body.md`, `query-params-str-validations.md`, `path-params.md`, `response-model.md`, `handling-errors.md` | https://github.com/fastapi/fastapi/tree/0.165.0/docs/en/docs/tutorial (rendered at https://fastapi.tiangolo.com/tutorial/) |

The files are the unmodified sources the sites are built from: reStructuredText for Python,
Markdown for Pydantic and FastAPI. Parsing the source rather than the rendered HTML keeps the
structure explicit (`.. method::` entries, `.. versionchanged::` notes, grid and pipe tables, heading
anchors). Licences: PSF licence (Python), MIT (Pydantic, FastAPI). `corpus/SOURCES.md` has details,
and `scripts/fetch_corpus.py` re-downloads exactly these files.

How the choice meets the brief:

- tables: `datetime` format codes, the `pathlib` correspondence tables, Pydantic migration tables;
- near-identical entries: `pathlib` (`rename`/`replace`, `is_file`/`is_dir`, ...);
- version notes: "Changed in version" notes in `pathlib`, `dataclasses` and `datetime`;
- overlapping topics: Pydantic, FastAPI and `dataclasses` (validation, immutability, coercion).

FastAPI dependencies, background tasks, file uploads and CORS were left out on purpose; the
unanswerable questions ask about them.

## Models and hardware

| Role | Model | How it runs |
|---|---|---|
| LLM | `qwen2.5:3b` (Qwen2.5-3B-Instruct, Q4_K_M) | Ollama, `num_thread: 4`, `num_gpu: 0` (CPU only) |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-d) | sentence-transformers from `models/bge-small-en-v1.5`, CPU |
| Vector store | FAISS flat inner-product + SQLite (chunks, metadata, FTS5/BM25) | `index/` |

The LLM and the embedder sit behind interfaces (`src/ragdoc/llm.py`, `src/ragdoc/embeddings.py`).
Swapping either is an edit to `config.yaml`; another Ollama model is one line, and an Ollama-served
embedder (`nomic-embed-text`) is a provider switch. All tunables (models, paths, chunk sizes, top-k,
retry limits, timeouts, token caps) live in `config.yaml`.

Measured on the development laptop (8 logical cores, Ollama pinned to 4 threads, 7.8 GB RAM, no
GPU): see the Results section below and `docs/eval/summary.md`.

## Setup

Python **3.12** (developed and tested on 3.12; the pinned `numpy` and `scipy` versions require 3.12 or later).
Steps 1–4 need the network once; everything after that runs offline.

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu                  # step 1: CPU-only torch
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu   # step 2: pinned
ollama pull qwen2.5:3b                                   # step 3: LLM
python scripts/download_models.py                        # step 4: embedding model -> models/
python scripts/check_env.py                              # checks Python, Ollama, both models; CPU benchmark
```

### Moving to an offline machine

The models are not in the repository (the embedding weights alone are ~130 MB, above GitHub's file
limit). On a machine with network, run steps 1–4 once, then copy to the offline server:

- the `models/` folder (the embedding model), into the project root;
- the Ollama model store (`~/.ollama/models`, or `%USERPROFILE%\.ollama\models` on Windows);
- a wheelhouse for pip if the server cannot install packages: `pip download -r requirements.txt -d wheels`,
  then `pip install --no-index --find-links wheels -r requirements.txt`.

At runtime the embedder sets `HF_HUB_OFFLINE=1`, the LLM is only reached at `localhost:11434`, and
nothing reads from the internet. The final evaluation run reported below was made with the network
disconnected.

## The three commands

```bash
python ingest.py      # parse, chunk, embed and index corpus/ -> index/   (~1 min on CPU)
python serve.py       # FastAPI on http://127.0.0.1:8000  (/docs for the OpenAPI UI)
python evaluate.py    # runs all 20 questions -> results.jsonl, docs/eval/*
```

Tests (no LLM or network needed; a hashing embedder and a scripted fake LLM stand in):
`python -m pytest`.

## API

`POST /query` takes `{"question": "..."}` (JSON, 1–500 characters) and returns the fields of a
`results.jsonl` row without `id`, plus `request_id`. `GET /documents` lists each indexed document with
its version, URL, chunk count and ingestion timestamp.

| Situation | Status |
|---|---|
| answered, or refused (`refused: true`) | 200 |
| body is not `application/json` | 415 |
| missing, empty, whitespace-only or over-long question; malformed JSON; unknown fields | 422 |
| index not built, Ollama down, model not pulled | 503 |
| no outcome within `api.request_timeout_s` | 504 (JSON body, not a hang) |
| anything unexpected | 500 with a `request_id`, no stack trace |

Each request's node-by-node trace (timings, grader decisions, LLM token counts) is appended to
`logs/traces.jsonl` (the observability bonus).

Example:

```bash
curl -s -X POST http://127.0.0.1:8000/query -H "content-type: application/json" \
     -d '{"question": "Which strftime directive gives the ISO 8601 week number?"}'
```

Response (real output, 18.3 s on the warm model; the `retrieved` list is shortened here):

```json
{
  "request_id": "0742b194c2d44a9dae18d557da4ae703",
  "answer": "`%V` | ISO 8601 week as a decimal number with Monday as the first day of the week. Week 01 is the week containing Jan 4. | 01, 02, ..., 53 | (8), (9)",
  "refused": false,
  "citations": [{"doc": "python/datetime.rst",
                 "location": "datetime --- Basic date and time types > strftime and strptime behavior > strftime and strptime format codes (https://docs.python.org/3.14/library/datetime.html#strftime-and-strptime-format-codes)",
                 "chunk_id": "python.datetime.142"}],
  "retrieved": ["python.datetime.142", "python.datetime.143", "python.datetime.140", "..."],
  "retained": ["python.datetime.142"],
  "verified": true, "retries": 0, "termination": "answered", "latency_s": 18.28
}
```

Startup: `serve.py` answers `GET /documents` 17.4 s after launch (loading the embedder and index);
the LLM is warmed up in the background after that, so the first `/query` within ~20 s of startup is
slower.

## Results

Full run: `results.jsonl`, `docs/eval/summary.md` (per-question table), `docs/eval/traces.jsonl`
(node-by-node traces). Earlier runs, kept to show what each change did, are in `docs/eval/run*/`.

Final run (the current files; made offline, with the network disconnected):

| | value |
|---|---|
| unanswerable questions refused | **4/4** |
| answerable questions answered | **9/16**, all passed verification; **8 correct**, 1 wrong (q10) |
| claims in delivered answers supported by the cited passage | **14/16** (88%); the 2 wrong claims are both in q10 |
| answerable questions wrongly refused | 7/16: 4 at the grader (a retrieved passage that answers judged “no”), 2 multi-document, and q07 (see below) |
| gold passage retrieved (first attempt, top 8 / after the retry) | 15/16 / 16/16 |
| latency per question, warm model | median **17.6 s**, p95 30.2 s, max 39.6 s |

The 7 wrongly refused questions break down as:

- q02, q08, q12, q13: the grader judged a retrieved passage that answers as “no”.
- q14, q15: the multi-document questions.
- q07: the grader accepted a code example that only hints at the answer; verification rejected the answer, and the regeneration came back empty.

The system prefers refusing to guessing. Its one wrong answer (q10, `%U` instead of `%V` for the ISO week) passed
verification, and the report (`docs/report.pdf`, section 5) traces it and two refusals through the
graph. The groundedness review, claim by claim, is in `docs/eval/groundedness_review.md`.

Run-to-run variation: the LLM runs at temperature 0, yet the same grader call can flip between runs.
The most likely cause is that Ollama's CPU numerics depend on which prompt prefix is cached; this is
inferred, not proven. q10's gold chunk was accepted
in run 4 (correct answer) and rejected in the final run (wrong answer). Single runs of 20 questions
therefore move by ±1 answer.

How the numbers moved across runs (same 20 questions):

| run | change | answerable answered | median latency |
|---|---|---|---|
| 1 | window grader, LLM query rewrite, claim-listing verifier | 0/16 | 42.2 s |
| 2 | per-passage grader, widen-only retry, hard/soft verification | 8/16 | 28.5 s |
| 3 | quote-first generation, calibrated grader layout, citation default | 9/16 | 21.8 s |
| 4 | compression stemming, quote-safe passage view | 10/16 | 20.0 s |
| final | same code as run 4, clean re-run | 9/16 (8 correct) | 17.6 s |

The 20 questions were also used to make these choices, so these are development-set numbers, not a
held-out estimate.

## Repository layout

```
config.yaml               every tunable value
requirements.txt          pinned dependencies (requirements.in: the direct ones)
ingest.py / serve.py / evaluate.py   entry points
corpus/                   pinned documentation sources; SOURCES.md has versions, URLs, licences
src/ragdoc/
  chunking.py             structure-aware chunker (rst + Markdown): entries, tables, sections
  ingest.py, store.py     index build; FAISS + SQLite/FTS5 store
  embeddings.py, llm.py   model interfaces (local defaults)
  retrieval.py            dense, BM25, hybrid (reciprocal rank fusion)
  passages.py, prompts.py query-focused compression; prompts and JSON schemas
  grounding.py            deterministic grounding checks used by the verifier
  graph.py                LangGraph workflow, state schema, NODE_IO read/write contract
  api.py                  FastAPI service
  evaluate.py, gold.py    evaluation and gold-passage matching
questions.jsonl           20 questions (committed before the graph; see git history)
results.jsonl             produced by evaluate.py
docs/graph.md             Mermaid rendering of the compiled graph
docs/retrieval_ablation.md, docs/grader_calibration.md, docs/verifier_calibration.md
                          measurements behind design choices
docs/eval/                summary, per-question traces, groundedness review; run*/ = earlier runs
docs/report.pdf           the report (source: docs/report.html)
scripts/                  environment check, model/corpus download, gold check, ablation and calibration
tests/                    chunking, store, retrieval, compression, graph termination, API contract
```

## AI assistants used, and human review

| Assistant | Used for |
|---|---|
| **Claude (claude.ai)** | Planning: choosing the stack and the corpus, the phased plan, discussing design trade-offs. |
| **Claude Code (Claude Opus)** | Implementation, under my direction: chunker, index, retrieval, LangGraph workflow, API, evaluation runner and tests. It also ran the ablation and calibration experiments, drafted this README and the report, and, at my request, did a first pass of the claim-by-claim groundedness review. |

Human review (by the author):

| Item | Review |
|---|---|
| Code (`src/`, entry points, tests) | Reviewed by the author; I can explain every part of it. |
| Corpus and `questions.jsonl` | Gold answers and quotes checked by the author against the pinned documentation; `scripts/verify_gold.py` additionally confirms every gold quote occurs verbatim in the corpus. |
| Design choices and experiment outputs (ablation, calibrations, evaluation runs) | Reviewed by the author. |
| Groundedness review (`docs/eval/groundedness_review.md`) | First pass by Claude Code; **checked manually by the author** against the cited passages. |
| README and report | Drafted by Claude Code; **reviewed and approved by the author**. |
