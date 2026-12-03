"""FastAPI service in front of the workflow.

    python serve.py

Status codes
  200  answered, or refused (refused: true) - a refusal is a valid outcome, not an error
  415  body is not application/json
  422  invalid body: missing, empty or oversized question, malformed JSON
  503  the index or the language model is not available (not running, not pulled, failed to load)
  504  the request exceeded api.request_timeout_s; the body still says what happened
  500  unexpected failure; the body carries a request_id, never a stack trace

Startup loads the index and the embedding model only. The LLM is checked (cheap) but warmed up in the
background, so the service answers /documents within seconds even when the model is cold.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, field_validator

from .config import ROOT, load_config
from .graph import Workflow, build_workflow
from .llm import LLMError, LLMTimeout, LLMUnavailable

log = logging.getLogger("ragdoc.api")
CFG = load_config()


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str

    @field_validator("question")
    @classmethod
    def _check(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be empty")
        if len(v) > CFG.api.max_question_chars:
            raise ValueError(f"question is longer than {CFG.api.max_question_chars} characters")
        return v


class Citation(BaseModel):
    doc: str
    location: str
    chunk_id: str


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    refused: bool
    citations: list[Citation]
    retrieved: list[str]
    retained: list[str]
    verified: bool | None
    retries: int
    termination: str
    latency_s: float


class DocumentInfo(BaseModel):
    document: str
    version: str
    url: str
    chunk_count: int
    ingested_at: str


class State:
    workflow: Workflow | None = None
    startup_error: str | None = None
    # One CPU-bound LLM, so requests run one at a time. A threading lock taken inside the worker thread
    # (not an asyncio lock) keeps a request that timed out holding it until its thread really finishes.
    run_lock = threading.Lock()
    trace_lock = threading.Lock()


STATE = State()


def _error(status: int, error: str, detail: Any, request_id: str | None = None) -> JSONResponse:
    body: dict[str, Any] = {"error": error, "detail": detail}
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(status_code=status, content=body)


def _warm_up(wf: Workflow) -> None:
    try:
        wf.llm.warm_up()
        log.info("LLM warmed up")
    except LLMError as exc:
        log.warning("LLM warm-up failed: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        STATE.workflow = build_workflow(CFG)
        ok, why = STATE.workflow.llm.health()
        if ok:
            threading.Thread(target=_warm_up, args=(STATE.workflow,), daemon=True).start()
        else:
            log.warning("LLM not available at startup (%s); /query will return 503 until it is", why)
    except Exception as exc:  # noqa: BLE001 - the service must start and report, not crash
        STATE.startup_error = f"{type(exc).__name__}: {exc}"
        log.error("startup failed: %s", STATE.startup_error)
    yield


app = FastAPI(title="Python docs RAG assistant", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    detail = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "message": e["msg"]} for e in exc.errors()]
    return _error(422, "invalid_request", detail)


@app.exception_handler(Exception)
async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    log.exception("unhandled error, request_id=%s", request_id)
    return _error(500, "internal_error", "unexpected failure; see server log", request_id)


@app.middleware("http")
async def _require_json(request: Request, call_next):  # type: ignore[no-untyped-def]
    if request.method == "POST":
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return _error(415, "unsupported_media_type", "send the question as application/json")
    return await call_next(request)


def _write_trace(request_id: str, question: str, result: dict[str, Any] | None, trace: list[dict[str, Any]],
                 outcome: str) -> None:
    path = ROOT / CFG.paths.trace_log
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"request_id": request_id, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "question": question, "outcome": outcome, "result": result, "trace": trace}
    with STATE.trace_lock, path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


@app.post("/query", response_model=QueryResponse,
          responses={415: {}, 422: {}, 503: {}, 504: {}, 500: {}})
async def query(body: QueryRequest, request: Request) -> Any:
    request_id = uuid.uuid4().hex
    request.state.request_id = request_id
    wf = STATE.workflow
    if wf is None:
        return _error(503, "index_unavailable", STATE.startup_error or "service is starting", request_id)
    ok, why = await asyncio.to_thread(wf.llm.health)
    if not ok:
        return _error(503, "model_unavailable", why, request_id)

    def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        with STATE.run_lock:
            return wf.run(body.question)

    try:
        result, trace = await asyncio.wait_for(asyncio.to_thread(run), timeout=CFG.api.request_timeout_s)
    except asyncio.TimeoutError:
        await asyncio.to_thread(_write_trace, request_id, body.question, None, [], "timeout")
        return _error(504, "timeout", f"no outcome within {CFG.api.request_timeout_s}s; the question was not "
                                      "answered", request_id)
    except LLMUnavailable as exc:
        return _error(503, "model_unavailable", str(exc), request_id)
    except LLMTimeout as exc:
        return _error(504, "model_timeout", str(exc), request_id)
    except LLMError as exc:
        return _error(503, "model_error", str(exc), request_id)
    await asyncio.to_thread(_write_trace, request_id, body.question, result, trace, result["termination"])
    return {"request_id": request_id, **result}


@app.get("/documents", response_model=list[DocumentInfo], responses={503: {}})
async def documents() -> Any:
    wf = STATE.workflow
    if wf is None:
        return _error(503, "index_unavailable", STATE.startup_error or "service is starting")
    return [{"document": d["doc"], "version": d["version"], "url": d["url"], "chunk_count": d["chunk_count"],
             "ingested_at": d["ingested_at"]} for d in wf.store.documents()]
