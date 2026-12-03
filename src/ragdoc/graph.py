r"""The question-answering workflow as a LangGraph StateGraph.

    retrieve -> grade --sufficient--> generate -> verify --verified----> finish
                 |  \--retry--> rewrite -> retrieve     |--regenerate--> generate
                 \--exhausted--> refuse                  \--unverified--> refuse

Termination is guaranteed by construction, not by the LLM's behaviour:
  * the only cycles are rewrite->retrieve->grade and generate->verify->generate;
  * each cycle increments its own counter (retrieval_retries, regenerations) and the routers only
    take a cycle while the counter is below a config bound (validated to <= 5 and <= 3);
  * no new cycle starts once the soft deadline is near, so a slow model ends with a defined outcome;
  * LangGraph's recursion_limit is set to the longest possible path as a backstop;
  * unreadable LLM output is treated conservatively (insufficient / unverified), never as success.

Every node declares the state fields it reads and writes (NODE_IO). The wrapper hands a node only
the fields it reads and rejects any write it did not declare, so the table in the report is
enforced at runtime rather than just documented.
"""
from __future__ import annotations

import operator
import time
from collections import defaultdict
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import ROOT, Config
from .grounding import unsupported_terms
from .llm import LLM
from .passages import Passage, query_terms, render_context
from .prompts import (ANSWER_SCHEMA, ANSWER_TASK, GRADE_SCHEMA, GRADE_TASK, REGENERATE_NOTE, SYSTEM, VERIFY_SCHEMA,
                      VERIFY_TASK, with_context)
from .retrieval import Retriever
from .store import IndexStore

ANSWERED = "answered"
REFUSED_NO_CONTEXT = "refused_no_context"   # insufficient and no corrective loop was allowed (max retries 0)
RETRY_LIMIT = "retry_limit"                 # insufficient after every allowed corrective loop
REFUSED_UNVERIFIED = "refused_unverified"   # an answer was produced but failed verification after regeneration
TIME_BUDGET = "time_budget"                 # insufficient, retries left, but no time for another loop


class RAGState(TypedDict):
    # request
    question: str                  # the user's question, never modified
    deadline: float                # time.monotonic() after which no corrective loop starts
    # retrieval
    queries: list[str]             # every search query issued: the question first, then rewrites
    depth: int                     # candidates retrieved per attempt; widened by each corrective loop
    candidates: list[Passage]      # this attempt's ranked candidates, input to grading
    retrieved: list[str]           # all chunk ids retrieved so far, in rank order (results field)
    graded: list[str]              # chunk ids the grader has already seen, so a retry judges new evidence
    # sufficiency
    sufficient: bool | None        # the explicit sufficiency decision; None until graded
    retained: list[Passage]        # passages the grader judged relevant (results field, generator input)
    missing: str                   # grader's note on what is missing; steers the rewrite, explains a refusal
    retrieval_retries: int         # corrective loops taken
    # answer
    answer: str                    # generated answer, or the refusal text on a refusal path
    citations: list[str]           # chunk ids the answer cites; always a subset of retained
    verified: bool | None          # verification result; None if verification was not reached
    issues: list[str]              # why verification failed; fed back to the regeneration prompt
    regenerations: int             # regenerations after failed verification
    # outcome
    termination: str               # why the graph ended
    trace: Annotated[list[dict[str, Any]], operator.add]  # per-node timings and decisions (append-only)


# node -> (fields read, fields written). Enforced by _node(); printed as the state table in the report.
NODE_IO: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "retrieve": (frozenset({"queries", "depth", "retrieved"}),
                 frozenset({"candidates", "retrieved"})),
    "grade": (frozenset({"question", "queries", "candidates", "graded", "retained", "missing"}),
              frozenset({"sufficient", "retained", "missing", "graded"})),
    "rewrite": (frozenset({"queries", "missing", "depth", "retrieval_retries"}),
                frozenset({"queries", "depth", "retrieval_retries"})),
    "generate": (frozenset({"question", "queries", "retained", "verified", "issues", "regenerations"}),
                 frozenset({"answer", "citations", "regenerations"})),
    "verify": (frozenset({"question", "queries", "retained", "answer", "citations"}),
               frozenset({"verified", "issues"})),
    "finish": (frozenset(), frozenset({"termination"})),
    "refuse": (frozenset({"queries", "missing", "retained", "verified", "issues", "retrieval_retries"}),
               frozenset({"answer", "citations", "termination"})),
}
ROUTER_READS: dict[str, frozenset[str]] = {
    "route_after_grade": frozenset({"sufficient", "retrieval_retries", "deadline"}),
    "route_after_verify": frozenset({"verified", "answer", "regenerations", "deadline"}),
}


def _node(name: str, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> Callable[[RAGState], dict[str, Any]]:
    reads, writes = NODE_IO[name]

    def run(state: RAGState) -> dict[str, Any]:
        start = time.perf_counter()
        update = fn({k: state[k] for k in reads})  # type: ignore[literal-required]
        event = {"node": name, **update.pop("_event", {})}
        undeclared = set(update) - writes
        if undeclared:
            raise RuntimeError(f"node {name} wrote undeclared fields {sorted(undeclared)}")
        event["ms"] = round((time.perf_counter() - start) * 1000)
        update["trace"] = [event]
        return update

    return run


def _router(name: str, fn: Callable[[dict[str, Any]], str]) -> Callable[[RAGState], str]:
    reads = ROUTER_READS[name]
    return lambda state: fn({k: state[k] for k in reads})  # type: ignore[literal-required]


def _labels(data: dict[str, Any] | None, key: str, n: int) -> list[int]:
    """Valid 1-based passage numbers from an LLM list field, deduplicated, in order."""
    out: list[int] = []
    for x in (data or {}).get(key, []) or []:
        try:
            i = int(x)
        except (TypeError, ValueError):
            continue
        if 1 <= i <= n and i not in out:
            out.append(i)
    return out


class Workflow:
    def __init__(self, cfg: Config, store: IndexStore, retriever: Retriever, llm: LLM) -> None:
        self.cfg, self.store, self.retriever, self.llm = cfg, store, retriever, llm
        self.corpus_summary = summarise_corpus(store)
        g = cfg.graph
        # longest path: retrieve, grade, R x (rewrite, retrieve, grade), generate, verify, G x (generate, verify), end
        self.max_steps = 2 + 3 * g.max_retrieval_retries + 2 + 2 * g.max_regenerations + 1
        self.graph = self._build()

    # ---- graph ------------------------------------------------------------------------
    def _build(self) -> Any:
        sg = StateGraph(RAGState)
        for name in NODE_IO:
            sg.add_node(name, _node(name, getattr(self, name)))
        sg.add_edge(START, "retrieve")
        sg.add_edge("retrieve", "grade")
        sg.add_conditional_edges("grade", _router("route_after_grade", self.route_after_grade),
                                 {"sufficient": "generate", "retry": "rewrite", "exhausted": "refuse"})
        sg.add_edge("rewrite", "retrieve")
        sg.add_edge("generate", "verify")
        sg.add_conditional_edges("verify", _router("route_after_verify", self.route_after_verify),
                                 {"verified": "finish", "regenerate": "generate", "unverified": "refuse"})
        sg.add_edge("finish", END)
        sg.add_edge("refuse", END)
        return sg.compile()

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    def initial_state(self, question: str) -> RAGState:
        return RAGState(
            question=question, deadline=time.monotonic() + self.cfg.graph.time_budget_s,
            queries=[question], depth=self.cfg.retrieval.top_k, candidates=[], retrieved=[], graded=[],
            sufficient=None, retained=[], missing="", retrieval_retries=0, answer="", citations=[],
            verified=None, issues=[], regenerations=0, termination="", trace=[],
        )

    def run(self, question: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Answer one question. Returns the results.jsonl row (without id) and the node trace."""
        start = time.perf_counter()
        final: RAGState = self.graph.invoke(self.initial_state(question),
                                            config={"recursion_limit": self.max_steps + 2})
        return self.to_result(final, time.perf_counter() - start), final["trace"]

    @staticmethod
    def to_result(s: RAGState, latency_s: float) -> dict[str, Any]:
        by_id = {p["chunk_id"]: p for p in s["retained"]}
        return {
            "answer": s["answer"],
            "refused": s["termination"] != ANSWERED,
            "citations": [{"doc": by_id[c]["doc"], "location": f"{by_id[c]['section']} ({by_id[c]['url']})",
                           "chunk_id": c} for c in s["citations"] if c in by_id],
            "retrieved": s["retrieved"],
            "retained": [p["chunk_id"] for p in s["retained"]],
            "verified": s["verified"],
            "retries": s["retrieval_retries"] + s["regenerations"],
            "termination": s["termination"],
            "latency_s": round(latency_s, 2),
        }

    # ---- helpers ------------------------------------------------------------------------
    def _context(self, passages: list[Passage], queries: list[str]) -> str:
        return render_context(passages, list(range(1, len(passages) + 1)), query_terms(queries),
                              self.cfg.retrieval.passage_chars)

    def _time_left(self, deadline: float) -> bool:
        return deadline - time.monotonic() >= self.cfg.graph.min_time_for_retry_s

    # ---- nodes ----------------------------------------------------------------------------
    def retrieve(self, s: dict[str, Any]) -> dict[str, Any]:
        """Hybrid retrieval for every query so far, fused; `depth` grows on each corrective loop."""
        hits = self.retriever.retrieve_many(s["queries"], k=s["depth"])
        chunks = {c.chunk_id: c for c in self.store.get_chunks([h.chunk_id for h in hits])}
        candidates = [Passage(chunk_id=c.chunk_id, doc=c.doc, section=c.section, url=c.url, version=c.version,
                              kind=c.kind, text=c.text, dense_score=h.dense_score)
                      for h in hits if (c := chunks.get(h.chunk_id))]
        seen = set(s["retrieved"])
        new_ids = [p["chunk_id"] for p in candidates if p["chunk_id"] not in seen]
        return {"candidates": candidates, "retrieved": s["retrieved"] + new_ids,
                "_event": {"queries": s["queries"], "depth": s["depth"],
                           "candidates": [p["chunk_id"] for p in candidates]}}

    def grade(self, s: dict[str, Any]) -> dict[str, Any]:
        """Explicit sufficiency decision over a window of at most retained_k passages.

        The window is the passages judged relevant on a previous attempt (so a two-part question can
        collect its parts across attempts) plus the best candidates the grader has not seen yet.
        """
        k = self.cfg.retrieval.retained_k
        carry: list[Passage] = s["retained"][: k - 1]
        skip = set(s["graded"]) | {p["chunk_id"] for p in carry}
        new = [p for p in s["candidates"] if p["chunk_id"] not in skip][: k - len(carry)]
        graded = s["graded"] + [p["chunk_id"] for p in new]
        if not new:
            return {"sufficient": False, "retained": carry, "graded": graded,
                    "missing": s["missing"] or "no new passages were found",
                    "_event": {"decision": "no_new_evidence"}}
        top = max((p["dense_score"] or 0.0) for p in new)
        if not carry and top < self.cfg.retrieval.min_dense_score:
            return {"sufficient": False, "retained": [], "graded": graded,
                    "missing": "nothing on this topic in the indexed documentation",
                    "_event": {"decision": "below_similarity_floor", "top_dense": round(top, 3)}}
        window = carry + new
        res = self.llm.complete_json(SYSTEM, with_context(self._context(window, s["queries"]), s["question"],
                                                          GRADE_TASK),
                                     GRADE_SCHEMA, self.cfg.llm.max_tokens.grade)
        relevant = [window[i - 1] for i in _labels(res.data, "relevant", len(window))]
        sufficient = bool((res.data or {}).get("sufficient")) and bool(relevant)
        missing = "" if sufficient else str((res.data or {}).get("missing", "")).strip()[:200]
        return {"sufficient": sufficient, "retained": relevant, "missing": missing, "graded": graded,
                "_event": {"decision": "sufficient" if sufficient else "insufficient",
                           "window": [p["chunk_id"] for p in window],
                           "relevant": [p["chunk_id"] for p in relevant], "missing": missing,
                           "parsed": res.data is not None, "llm": res.stats}}

    def rewrite(self, s: dict[str, Any]) -> dict[str, Any]:
        """Corrective action, no LLM call: search for what the grader said is missing, and retrieve deeper.

        The grader already names the missing information as a search query, so a separate LLM rewrite
        would cost ~7 s per loop for what was, in probing, a paraphrase of the question. Combined with
        the grader skipping passages it has already seen, every loop judges new evidence.
        """
        query = s["missing"].strip()[:200]
        new = [query] if query and query.lower() not in {q.lower() for q in s["queries"]} else []
        depth = s["depth"] + self.cfg.retrieval.widen_step
        return {"queries": s["queries"] + new, "depth": depth, "retrieval_retries": s["retrieval_retries"] + 1,
                "_event": {"new_queries": new, "depth": depth}}

    def generate(self, s: dict[str, Any]) -> dict[str, Any]:
        """Answer from the retained passages only; on a regeneration, the verifier's objections are added."""
        regenerating = s["verified"] is False
        task = ANSWER_TASK
        if regenerating:
            task += REGENERATE_NOTE.format(issues="; ".join(s["issues"])[:400])
        retained: list[Passage] = s["retained"]
        res = self.llm.complete_json(SYSTEM, with_context(self._context(retained, s["queries"]), s["question"], task),
                                     ANSWER_SCHEMA, self.cfg.llm.max_tokens.answer)
        answer = str((res.data or {}).get("answer", "")).strip()
        citations = [retained[i - 1]["chunk_id"] for i in _labels(res.data, "citations", len(retained))]
        update: dict[str, Any] = {"answer": answer, "citations": citations,
                                  "_event": {"regeneration": regenerating, "answer": answer, "citations": citations,
                                             "parsed": res.data is not None, "llm": res.stats}}
        if regenerating:
            update["regenerations"] = s["regenerations"] + 1
        return update

    def verify(self, s: dict[str, Any]) -> dict[str, Any]:
        """Deterministic checks first (cheap), then the LLM support check if those pass."""
        retained: list[Passage] = s["retained"]
        cited = [p for p in retained if p["chunk_id"] in s["citations"]]
        issues: list[str] = []
        if not s["answer"]:
            issues.append("the generator produced no answer")
        elif not cited:
            issues.append("the answer cites no retained passage; cite the passage numbers you used")
        else:
            terms = unsupported_terms(s["answer"], [p["text"] for p in cited], s["question"])
            if terms:
                issues.append("these terms are not in the cited passages: " + ", ".join(terms))
        event: dict[str, Any] = {"deterministic_issues": list(issues)}
        if not issues and self.cfg.graph.llm_verify:
            labels = [i for i, p in enumerate(retained, start=1) if p["chunk_id"] in s["citations"]]
            task = VERIFY_TASK.format(answer=s["answer"], cited=", ".join(f"[{i}]" for i in labels))
            res = self.llm.complete_json(SYSTEM, with_context(self._context(retained, s["queries"]), s["question"],
                                                              task),
                                         VERIFY_SCHEMA, self.cfg.llm.max_tokens.verify)
            event["llm"] = res.stats
            if res.data is None:
                issues.append("the verifier's output could not be read")
            else:
                unsupported = [str(x).strip() for x in res.data.get("unsupported", []) or [] if str(x).strip()]
                if unsupported:
                    issues.append("unsupported claims: " + "; ".join(unsupported))
                elif not res.data.get("supported", False):
                    issues.append("the verifier judged the answer unsupported")
        event["issues"] = issues
        return {"verified": not issues, "issues": issues, "_event": event}

    def finish(self, s: dict[str, Any]) -> dict[str, Any]:
        return {"termination": ANSWERED}

    def refuse(self, s: dict[str, Any]) -> dict[str, Any]:
        """Every refusal says what was looked for and why it is not answering."""
        searched = "; ".join(f'"{q}"' for q in s["queries"])
        if s["verified"] is False:
            sections = ", ".join(sorted({p["section"] for p in s["retained"]})) or "none"
            text = (f"I found passages that look relevant ({sections}), but I could not produce an answer that "
                    f"they support, so I am not answering. Verification problem: {'; '.join(s['issues'])}.")
            return {"answer": text, "citations": [], "termination": REFUSED_UNVERIFIED}
        max_retries = self.cfg.graph.max_retrieval_retries
        if s["retrieval_retries"] >= max_retries:
            termination = RETRY_LIMIT if max_retries > 0 else REFUSED_NO_CONTEXT
        else:
            termination = TIME_BUDGET
        text = (f"The documentation I hold ({self.corpus_summary}) does not cover this question. "
                f"I searched for: {searched}.")
        if s["missing"]:
            text += f" Not found: {s['missing'].rstrip('.')}."
        return {"answer": text, "citations": [], "termination": termination}

    # ---- routers ------------------------------------------------------------------------
    def route_after_grade(self, s: dict[str, Any]) -> str:
        if s["sufficient"]:
            return "sufficient"
        if s["retrieval_retries"] < self.cfg.graph.max_retrieval_retries and self._time_left(s["deadline"]):
            return "retry"
        return "exhausted"

    def route_after_verify(self, s: dict[str, Any]) -> str:
        if s["verified"]:
            return "verified"
        if s["answer"] and s["regenerations"] < self.cfg.graph.max_regenerations and self._time_left(s["deadline"]):
            return "regenerate"
        return "unverified"


def summarise_corpus(store: IndexStore) -> str:
    """'Python 3.14 (...): datetime, pathlib; Pydantic v2.14.4: ...' for refusal messages."""
    sets: dict[str, list[str]] = defaultdict(list)
    for d in store.documents():
        sets[d["version"]].append(d["doc"].split("/")[-1].rsplit(".", 1)[0])
    return "; ".join(f"{version}: {', '.join(sorted(stems))}" for version, stems in sets.items())


def build_workflow(cfg: Config, llm: LLM | None = None) -> Workflow:
    """Load index, embedder and LLM client from config and compile the graph once."""
    from .embeddings import get_embedder
    from .llm import get_llm

    store = IndexStore(ROOT / cfg.paths.index_dir)
    retriever = Retriever(store, get_embedder(cfg.embeddings), cfg.retrieval)
    return Workflow(cfg, store, retriever, llm or get_llm(cfg.llm))
