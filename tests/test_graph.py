"""Graph behaviour with a scripted fake LLM: every termination path, the bounds, and a fuzz test
showing that no LLM output, however malformed, can keep the graph running or end it undefined."""
from __future__ import annotations

import random
import time
from typing import Any

import pytest

from conftest import HashingEmbedder
from ragdoc import graph as G
from ragdoc.grounding import salient_terms, sentence_support, unsupported_terms
from ragdoc.llm import LLMResult, LLMUnavailable
from ragdoc.passages import STOPWORDS
from ragdoc.prompts import ANSWER_SCHEMA, GRADE_SCHEMA, VERIFY_SCHEMA
from ragdoc.retrieval import Retriever

KIND = {id(GRADE_SCHEMA): "grade", id(ANSWER_SCHEMA): "answer", id(VERIFY_SCHEMA): "verify"}
GOOD = {
    "grade": {"answers": True},
    "answer": {"answer": "It raises an error unless you ask it not to.", "citations": [1]},
    "verify": {"supported": True},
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


def make(store, cfg, llm, min_support: float = 0.0, **graph_overrides) -> G.Workflow:
    c = cfg.model_copy(deep=True)
    c.retrieval.min_dense_score = -1.0   # the hashing embedder is not semantic; disable the floor
    c.graph.min_sentence_support = min_support
    for key, value in graph_overrides.items():
        setattr(c.graph, key, value)
    return G.Workflow(c, store, Retriever(store, HashingEmbedder(), c.retrieval), llm)


Q = "What happens if I call Path.unlink() on a file that does not exist?"
NOT_ANSWERING = {"grade": {"answers": False}}


def test_happy_path_answers_and_verifies(store, cfg):
    wf = make(store, cfg, FakeLLM())
    result, trace = wf.run(Q)
    assert result["termination"] == G.ANSWERED and result["refused"] is False
    assert result["verified"] is True and result["retries"] == 0
    assert result["citations"] and {c["chunk_id"] for c in result["citations"]} <= set(result["retained"])
    assert set(result["retained"]) <= set(result["retrieved"])
    assert [e["node"] for e in trace] == ["retrieve", "grade", "generate", "verify", "finish"]


def test_grader_judges_one_passage_at_a_time_and_stops_at_the_first_answer(store, cfg):
    answers = iter([False, True])
    llm = FakeLLM(fn=lambda kind: {"answers": next(answers)} if kind == "grade" else GOOD[kind])
    result, trace = make(store, cfg, llm).run(Q)
    judged = next(e for e in trace if e["node"] == "grade")["judged"]
    assert [j["answers"] for j in judged] == [False, True]
    assert result["retained"] == [judged[1]["chunk"]]


def test_insufficient_context_retries_on_new_passages_then_refuses(store, cfg):
    llm = FakeLLM(NOT_ANSWERING)
    result, trace = make(store, cfg, llm).run("How do I run a task after the response is sent?")
    assert result["termination"] == G.RETRY_LIMIT and result["refused"] is True
    assert result["retries"] == cfg.graph.max_retrieval_retries
    assert result["verified"] is None and result["citations"] == [] and result["retained"] == []
    assert "I searched for" in result["answer"] and "examined" in result["answer"]
    assert "answer" not in llm.calls  # never generates from context judged insufficient
    judged = [j["chunk"] for e in trace if e["node"] == "grade" for j in e.get("judged", [])]
    assert len(judged) == len(set(judged))  # a retry never re-judges a passage
    depths = [e["depth"] for e in trace if e["node"] == "retrieve"]
    assert depths == sorted(depths) and depths[-1] > depths[0]  # and it searches deeper


def test_soft_verification_failure_regenerates_then_discloses(store, cfg):
    llm = FakeLLM({"verify": {"supported": False}})
    result, _ = make(store, cfg, llm).run(Q)
    assert result["termination"] == G.ANSWERED_UNVERIFIED
    assert result["refused"] is False and result["verified"] is False
    assert "Not verified" in result["answer"] and result["citations"]
    assert llm.calls.count("answer") == 1 + cfg.graph.max_regenerations


def test_low_word_support_is_a_soft_failure_without_an_llm_verify_call(store, cfg):
    llm = FakeLLM({"answer": {"answer": "Zebras quietly juggle marmalade.", "citations": [1]}})
    result, trace = make(store, cfg, llm, min_support=0.7).run(Q)
    assert result["termination"] == G.ANSWERED_UNVERIFIED and "verify" not in llm.calls
    assert next(e for e in trace if e["node"] == "verify")["sentence_support"] < 0.7


def test_hallucinated_term_is_never_delivered(store, cfg):
    llm = FakeLLM({"answer": {"answer": "Pass `ignore_missing=True` (added in 3.99).", "citations": [1]}})
    result, trace = make(store, cfg, llm).run(Q)
    assert result["termination"] == G.REFUSED_UNVERIFIED and result["refused"] is True
    assert result["citations"] == [] and "verify" not in llm.calls
    assert "ignore_missing" in next(e for e in trace if e["node"] == "verify")["hard"][0]


def test_answer_without_valid_citations_is_not_delivered(store, cfg):
    llm = FakeLLM({"answer": {"answer": "It raises an error.", "citations": [7, 99, True]}})
    assert make(store, cfg, llm).run(Q)[0]["termination"] == G.REFUSED_UNVERIFIED


def test_empty_citations_with_one_retained_passage_cite_it(store, cfg):
    llm = FakeLLM({"answer": {"answer": "It raises an error unless you ask it not to.", "citations": []}})
    result, _ = make(store, cfg, llm).run(Q)
    assert result["termination"] == G.ANSWERED
    assert [c["chunk_id"] for c in result["citations"]] == result["retained"]


def test_passage_header_counts_as_a_source(store, cfg):
    wf = make(store, cfg, FakeLLM())
    _, trace = wf.run(Q)
    retained = next(e for e in trace if e["node"] == "grade")["judged"][-1]["chunk"]
    version = wf.store.get_chunks([retained])[0].version
    llm = FakeLLM({"answer": {"answer": f"In version {version} it raises an error.", "citations": [1]}})
    assert make(store, cfg, llm).run(Q)[0]["termination"] == G.ANSWERED


def test_zero_retries_configured_refuses_with_no_context(store, cfg):
    result, _ = make(store, cfg, FakeLLM(NOT_ANSWERING), max_retrieval_retries=0).run(Q)
    assert result["termination"] == G.REFUSED_NO_CONTEXT and result["retries"] == 0


def test_time_budget_stops_corrective_loops(store, cfg):
    wf = make(store, cfg, FakeLLM(NOT_ANSWERING), time_budget_s=0.001, min_time_for_retry_s=10)
    result, _ = wf.run(Q)
    assert result["termination"] == G.TIME_BUDGET and result["retries"] == 0


def test_similarity_floor_rejects_without_llm_calls(store, cfg):
    llm = FakeLLM()
    wf = make(store, cfg, llm)
    wf.cfg.retrieval.min_dense_score = 2.0  # nothing can reach it
    result, _ = wf.run("bake sourdough bread")
    assert result["refused"] is True and llm.calls == []


def test_llm_unavailable_propagates_as_typed_error(store, cfg):
    def down(kind: str):
        raise LLMUnavailable("connection refused")

    with pytest.raises(LLMUnavailable):
        make(store, cfg, FakeLLM(fn=down)).run(Q)


def test_fuzz_any_llm_output_terminates_with_a_defined_outcome(store, cfg):
    rng = random.Random(0)
    junk = [None, {}, {"answers": "yes"}, {"answers": 1}, {"citations": [None, -1, 1.5]}, {"answer": 42},
            {"supported": "true"}, {"answer": "", "citations": [1]}]

    def chaos(kind: str):
        return rng.choice(junk + [GOOD[kind], {"answers": rng.random() < .5}, {"supported": rng.random() < .5}])

    labels = {G.ANSWERED, G.ANSWERED_UNVERIFIED, G.RETRY_LIMIT, G.REFUSED_UNVERIFIED, G.REFUSED_NO_CONTEXT,
              G.TIME_BUDGET}
    wf = make(store, cfg, FakeLLM(fn=chaos))
    for _ in range(150):
        result, trace = wf.run(Q)
        assert result["termination"] in labels
        assert len(trace) <= wf.max_steps
        assert result["refused"] == (result["termination"] not in (G.ANSWERED, G.ANSWERED_UNVERIFIED))
        if not result["refused"]:  # delivered answers are verified, or say plainly that they are not
            assert result["verified"] is True or "Not verified" in result["answer"]
            assert result["citations"]


def test_nodes_cannot_write_undeclared_fields():
    bad = G._node("rewrite", lambda s: {"depth": 1, "retrieval_retries": 1, "answer": "sneaky"})
    with pytest.raises(RuntimeError, match="undeclared"):
        bad(G.RAGState(**{k: 0 for k in G.RAGState.__annotations__}))  # type: ignore[arg-type]


def test_every_state_field_is_read_and_written():
    written = set().union(*(w for _, w in G.NODE_IO.values())) | {"question", "deadline", "trace"}
    read = set().union(*(r for r, _ in G.NODE_IO.values()), *G.ROUTER_READS.values()) | {"trace", "termination"}
    assert set(G.RAGState.__annotations__) <= written
    assert set(G.RAGState.__annotations__) <= read  # termination and trace are read by the caller


def test_mermaid_has_both_conditional_edges(store, cfg):
    text = make(store, cfg, FakeLLM()).mermaid()
    for label in ("sufficient", "retry", "exhausted", "verified", "unsupported", "regenerate", "ungrounded", "disclose"):
        assert label in text


def test_salient_terms_and_grounding():
    terms = salient_terms("Pass `missing_ok=True`; it raises FileNotFoundError (3.14), see Path.unlink() and %V.")
    assert {"missing_ok=true", "filenotfounderror", "3.14", "path.unlink", "%V"} <= set(terms)
    assert "e.g" not in salient_terms("e.g. this")
    src = ["If missing_ok is false (the default), FileNotFoundError is raised."]
    assert unsupported_terms("It raises `FileNotFoundError`.", src, "q") == []
    assert unsupported_terms("It raises `FileExistsError`.", src, "q") == ["fileexistserror"]
    table = ["%V | ISO 8601 week as a decimal number", "%u | ISO 8601 weekday"]
    assert unsupported_terms("Use %V.", table, "q") == []
    assert unsupported_terms("Use %U.", table, "q") == ["%U"]  # format codes are case-sensitive


def test_sentence_support_is_the_weakest_sentence():
    src = ["FileNotFoundError is raised if the path does not exist."]
    assert sentence_support("FileNotFoundError is raised if the path does not exist.", src, "", STOPWORDS) == 1.0
    mixed = "FileNotFoundError is raised. Zebras juggle marmalade."
    assert sentence_support(mixed, src, "", STOPWORDS) == 0.0


def test_deadline_is_in_the_future_at_start(store, cfg):
    wf = make(store, cfg, FakeLLM())
    assert wf.initial_state("q")["deadline"] > time.monotonic()
