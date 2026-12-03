"""API contract: validation, status codes, timeouts. The workflow is built on the test index with a fake LLM."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from ragdoc import api
from ragdoc.llm import LLMUnavailable
from test_graph import FakeLLM, make


@pytest.fixture()
def client_with(store, cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(api.CFG.paths, "trace_log", str(tmp_path / "traces.jsonl"))

    def factory(llm=None, health=(True, "ok")):
        llm = llm or FakeLLM()
        llm.health = lambda: health  # type: ignore[method-assign]
        llm.warm_up = lambda: None  # type: ignore[attr-defined]
        wf = make(store, cfg, llm)
        monkeypatch.setattr(api, "build_workflow", lambda _cfg: wf)
        return TestClient(api.app, raise_server_exceptions=False)
    return factory


def ask(client: TestClient, question: object, **kw):
    return client.post("/query", json={"question": question}, **kw)


def test_documents_lists_every_indexed_document(client_with):
    with client_with() as c:
        r = c.get("/documents")
    assert r.status_code == 200
    docs = r.json()
    assert len(docs) == 14 and all(d["chunk_count"] > 0 and d["ingested_at"] for d in docs)


def test_answer_has_results_schema_plus_request_id(client_with):
    with client_with() as c:
        r = ask(c, "What happens if I call Path.unlink() on a file that does not exist?")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"request_id", "answer", "refused", "citations", "retrieved", "retained", "verified",
                         "retries", "termination", "latency_s"}
    assert body["refused"] is False and body["termination"] == "answered"


def test_refusal_is_200_not_404(client_with):
    llm = FakeLLM({"grade": {"relevant": [], "sufficient": False, "missing": "cors"}})
    with client_with(llm) as c:
        r = ask(c, "How do I enable CORS?")
    assert r.status_code == 200 and r.json()["refused"] is True


@pytest.mark.parametrize("payload", ["", "   ", "x" * 501])
def test_empty_or_oversized_question_is_422(client_with, payload):
    with client_with() as c:
        r = ask(c, payload)
    assert r.status_code == 422 and r.json()["error"] == "invalid_request"


@pytest.mark.parametrize("body", [{}, {"question": 5}, {"question": "ok", "extra": 1}])
def test_malformed_body_is_422(client_with, body):
    with client_with() as c:
        assert c.post("/query", json=body).status_code == 422


def test_invalid_json_is_422(client_with):
    with client_with() as c:
        r = c.post("/query", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_wrong_content_type_is_415(client_with):
    with client_with() as c:
        r = c.post("/query", content=b"question=hi", headers={"content-type": "text/plain"})
    assert r.status_code == 415


def test_model_down_is_503(client_with):
    with client_with(health=(False, "model qwen2.5:3b not pulled")) as c:
        r = ask(c, "anything")
    assert r.status_code == 503 and r.json()["error"] == "model_unavailable" and "request_id" in r.json()


def test_model_failing_mid_request_is_503(client_with):
    def down(kind):
        raise LLMUnavailable("connection refused")
    with client_with(FakeLLM(fn=down)) as c:
        assert ask(c, "anything").status_code == 503


def test_timeout_returns_504_with_a_body(client_with, monkeypatch):
    monkeypatch.setattr(api.CFG.api, "request_timeout_s", 0.3)

    def slow(kind):
        time.sleep(1.0)
        return {"relevant": [], "sufficient": False, "missing": ""}
    with client_with(FakeLLM(fn=slow)) as c:
        r = ask(c, "anything")
    assert r.status_code == 504 and r.json()["error"] == "timeout"


def test_unexpected_error_is_500_without_stack_trace(client_with):
    def boom(kind):
        raise ZeroDivisionError("secret internals")
    with client_with(FakeLLM(fn=boom)) as c:
        r = ask(c, "anything")
    assert r.status_code == 500
    assert "Traceback" not in r.text and "secret" not in r.text and r.json()["request_id"]
