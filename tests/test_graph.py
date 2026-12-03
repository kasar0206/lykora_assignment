"""Graph behaviour with a scripted fake LLM: every termination path, the bounds, and a fuzz test
showing that no LLM output, however malformed, can keep the graph running or end it undefined."""
from __future__ import annotations

import random
import time
from typing import Any

import pytest

from conftest import HashingEmbedder
from ragdoc import graph as G
from ragdoc.grounding import salient_terms, unsupported_terms
from ragdoc.llm import LLMResult, LLMUnavailable
from ragdoc.prompts import ANSWER_SCHEMA, GRADE_SCHEMA, VERIFY_SCHEMA
from ragdoc.retrieval import Retriever

KIND = {id(GRADE_SCHEMA): "grade", id(ANSWER_SCHEMA): "answer", id(VERIFY_SCHEMA): "verify"}
GOOD = {
    "grade": {"relevant": [1], "sufficient": True, "missing": ""},
    "answer": {"answer": "It raises an error unless you ask it not to.", "citations": [1]},
    "verify": {"unsupported": [], "supported": True},
}


class FakeLLM:
    model = "fake"

    def __init__(self, script: dict[str, Any] | None = None, fn=None) -> None:
        self.script = {**GOOD, **(script or {})}
        self.fn = fn
        self.calls: list[str] = []

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int) -> LLMResult:
        kind = KIND[id(schema)]
        self.calls.append(kind)
        data = self.fn(kind) if self.fn else self.script[kind]
        return LLMResult(data, str(data), {})

    def health(self) -> tuple[bool, str]:
        return True, "ok"


def make(store, cfg, llm, **graph_overrides) -> G.Workflow:
    c = cfg.model_copy(deep=True)
    c.retrieval.min_dense_score = -1.0  # the hashing embedder is not semantic; disable the floor
    for key, value in graph_overrides.items():
        setattr(c.graph, key, value)
    return G.Workflow(c, store, Retriever(store, HashingEmbedder(), c.retrieval), llm)


Q = "What happens if I call Path.unlink() on a file that does not exist?"


def test_happy_path_answers_and_verifies(store, cfg):
    wf = make(store, cfg, FakeLLM())
    result, trace = wf.run(Q)
    assert result["termination"] == G.ANSWERED and result["refused"] is False
    assert result["verified"] is True and result["retries"] == 0
    assert result["citations"] and set(c["chunk_id"] for c in result["citations"]) <= set(result["retained"])
    assert set(result["retained"]) <= set(result["retrieved"])
    assert [e["node"] for e in trace] == ["retrieve", "grade", "generate", "verify", "finish"]


def test_insufficient_context_retries_then_refuses(store, cfg):
    llm = FakeLLM({"grade": {"relevant": [], "sufficient": False, "missing": "background tasks"}})
    wf = make(store, cfg, llm)
    result, trace = wf.run("How do I run a task after the response is sent?")
    assert result["termination"] == G.RETRY_LIMIT and result["refused"] is True
    assert result["retries"] == cfg.graph.max_retrieval_retries
    assert result["verified"] is None and result["citations"] == []
    assert "I searched for" in result["answer"] and "background tasks" in result["answer"]
    assert "answer" not in llm.calls  # never generates from context judged insufficient
    grades = [e for e in trace if e["node"] == "grade"]
    windows = [set(e.get("window", [])) for e in grades]
    assert all(not (a & b) for i, a in enumerate(windows) for b in windows[i + 1:])  # each retry sees new passages


def test_sufficient_true_without_relevant_passages_is_treated_as_insufficient(store, cfg):
    wf = make(store, cfg, FakeLLM({"grade": {"relevant": [], "sufficient": True, "missing": ""}}))
    assert wf.run(Q)[0]["termination"] == G.RETRY_LIMIT


def test_failed_verification_regenerates_once_then_refuses(store, cfg):
    llm = FakeLLM({"verify": {"unsupported": ["claims X"], "supported": False}})
    result, _ = make(store, cfg, llm).run(Q)
    assert result["termination"] == G.REFUSED_UNVERIFIED and result["refused"] is True
    assert result["verified"] is False and result["citations"] == []
    assert llm.calls.count("answer") == 1 + cfg.graph.max_regenerations
    assert "claims X" in result["answer"]


def test_hallucinated_term_fails_deterministically_without_llm_verify(store, cfg):
    llm = FakeLLM({"answer": {"answer": "Pass `ignore_missing=True` (added in 3.99).", "citations": [1]}})
    result, trace = make(store, cfg, llm).run(Q)
    assert result["termination"] == G.REFUSED_UNVERIFIED
    assert "verify" not in llm.calls
    first_verify = next(e for e in trace if e["node"] == "verify")
    assert "ignore_missing" in first_verify["deterministic_issues"][0]


def test_answer_without_citations_is_not_delivered(store, cfg):
    llm = FakeLLM({"answer": {"answer": "It raises an error.", "citations": [7, 99]}})
    result, _ = make(store, cfg, llm).run(Q)
    assert result["termination"] == G.REFUSED_UNVERIFIED


def test_zero_retries_configured_refuses_with_no_context(store, cfg):
    llm = FakeLLM({"grade": {"relevant": [], "sufficient": False, "missing": "x"}})
    result, _ = make(store, cfg, llm, max_retrieval_retries=0).run(Q)
    assert result["termination"] == G.REFUSED_NO_CONTEXT and result["retries"] == 0


def test_time_budget_stops_corrective_loops(store, cfg):
    llm = FakeLLM({"grade": {"relevant": [], "sufficient": False, "missing": "x"}})
    wf = make(store, cfg, llm, time_budget_s=0.001, min_time_for_retry_s=10)
    result, _ = wf.run(Q)
    assert result["termination"] == G.TIME_BUDGET and result["retries"] == 0


def test_llm_unavailable_propagates_as_typed_error(store, cfg):
    def down(kind: str):
        raise LLMUnavailable("connection refused")

    with pytest.raises(LLMUnavailable):
        make(store, cfg, FakeLLM(fn=down)).run(Q)


def test_fuzz_any_llm_output_terminates_with_a_defined_outcome(store, cfg):
    rng = random.Random(0)
    junk = [None, {}, {"relevant": "x"}, {"sufficient": "yes"}, {"citations": [None, -1, 1.5]},
            {"answer": 42}, {"missing": None}, {"unsupported": None, "supported": True}]

    def chaos(kind: str):
        return rng.choice(junk + [GOOD[kind], {"relevant": [1, 2, 3], "sufficient": rng.random() < .5,
                                               "missing": "m"}])

    labels = {G.ANSWERED, G.RETRY_LIMIT, G.REFUSED_UNVERIFIED, G.REFUSED_NO_CONTEXT, G.TIME_BUDGET}
    wf = make(store, cfg, FakeLLM(fn=chaos))
    for _ in range(150):
        result, trace = wf.run(Q)
        assert result["termination"] in labels
        assert len(trace) <= wf.max_steps
        assert result["refused"] == (result["termination"] != G.ANSWERED)
        assert result["refused"] or result["verified"] is True  # never deliver an unverified answer


def test_nodes_cannot_write_undeclared_fields():
    bad = G._node("finish", lambda s: {"termination": "answered", "answer": "sneaky"})
    with pytest.raises(RuntimeError, match="undeclared"):
        bad(G.RAGState(**{k: None for k in G.RAGState.__annotations__}))  # type: ignore[arg-type]


def test_every_state_field_is_written_by_some_node_or_the_request():
    written = set().union(*(w for _, w in G.NODE_IO.values())) | {"question", "deadline", "trace"}
    assert set(G.RAGState.__annotations__) <= written


def test_mermaid_has_both_conditional_edges(store, cfg):
    text = make(store, cfg, FakeLLM()).mermaid()
    for label in ("sufficient", "retry", "exhausted", "verified", "regenerate", "unverified"):
        assert label in text


def test_salient_terms_and_grounding():
    terms = salient_terms("Pass `missing_ok=True`; it raises FileNotFoundError (3.14), see Path.unlink() and %V.")
    assert {"missing_ok=true", "filenotfounderror", "3.14", "path.unlink", "%v"} <= set(terms)
    assert "e.g" not in salient_terms("e.g. this")
    src = ["If missing_ok is false (the default), FileNotFoundError is raised."]
    assert unsupported_terms("It raises `FileNotFoundError`.", src, "q") == []
    assert unsupported_terms("It raises `FileExistsError`.", src, "q") == ["fileexistserror"]


def test_deadline_is_in_the_future_at_start(store, cfg):
    wf = make(store, cfg, FakeLLM())
    assert wf.initial_state("q")["deadline"] > time.monotonic()
