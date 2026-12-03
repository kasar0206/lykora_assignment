r"""The question-answering workflow as a LangGraph StateGraph.

    retrieve -> grade --sufficient--> generate -> verify --verified----> finish
                 |  \--retry--> rewrite -> retrieve     |--regenerate--> generate
                 |                                       |--unsupported-> disclose
                 \--exhausted--> refuse                  \--ungrounded--> refuse

* grade: judges the best unseen candidates one at a time and stops at the first passage that states
  the answer. The decision (`sufficient`) is a state field; generation is only reachable through it.
* rewrite: the corrective action. Retrieval goes deeper (`depth` grows) and the grader only looks at
  passages it has not judged before, so every loop examines new evidence. No LLM call.
* verify: a hard check (every identifier, error name, format code and version in the answer must occur
  in a cited passage) and two soft checks (sentence-level word support, an LLM verdict). A hard failure
  is never delivered; a soft failure is regenerated once and then returned with the failure disclosed,
  because the soft checks were measured to be ~2/3 reliable on this model (docs/verifier_calibration.md).

Termination is guaranteed by construction, not by the LLM's behaviour:
  * the only cycles are rewrite->retrieve->grade and generate->verify->generate;
  * each cycle increments its own counter (retrieval_retries, regenerations) and the routers only
    take a cycle while the counter is below a config bound (validated to <= 5 and <= 3);
  * no new cycle starts once the soft deadline is near, so a slow model ends with a defined outcome;
  * LangGraph's recursion_limit is set to the longest possible path as a backstop;
  * unreadable LLM output is treated conservatively (not relevant / not supported), never as success.

Every node declares the state fields it reads and writes (NODE_IO). The wrapper hands a node only the
fields it reads and rejects any write it did not declare, so the table in the report is enforced at
runtime rather than just documented.
"""
from __future__ import annotations

import operator
import time
from collections import defaultdict
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import ROOT, Config
from .grounding import sentence_support, unsupported_terms
from .llm import LLM
from .passages import STOPWORDS, Passage, llm_view, query_terms, render_context
from .prompts import (ANSWER_SCHEMA, ANSWER_TASK, GRADE_SCHEMA, REGENERATE_NOTE, SYSTEM, VERIFY_SCHEMA, VERIFY_TASK,
                      grade_prompt, with_context)
from .retrieval import Retriever
from .store import IndexStore

# termination labels
ANSWERED = "answered"                       # verified answer
ANSWERED_UNVERIFIED = "answered_unverified"  # soft verification failed after regeneration; failure disclosed
REFUSED_NO_CONTEXT = "refused_no_context"   # nothing sufficient and no corrective loop allowed (max retries 0)
RETRY_LIMIT = "retry_limit"                 # nothing sufficient after every allowed corrective loop
REFUSED_UNVERIFIED = "refused_unverified"   # the answer failed the hard grounding check after regeneration
TIME_BUDGET = "time_budget"                 # nothing sufficient, retries left, but no time for another loop

# verification verdicts
PASSED, UNSUPPORTED, UNGROUNDED = "passed", "unsupported", "ungrounded"


class RAGState(TypedDict):
    # request
    question: str                  # the user's question, never modified
    deadline: float                # time.monotonic() after which no corrective loop starts
    # retrieval
    depth: int                     # candidates retrieved per attempt; widened by each corrective loop
    candidates: list[Passage]      # this attempt's ranked candidates, input to grading
    retrieved: list[str]           # all chunk ids retrieved so far, in rank order (results field)
    graded: list[str]              # chunk ids already judged, so a retry examines new evidence only
    # sufficiency
    sufficient: bool | None        # the explicit sufficiency decision; None until graded
    retained: list[Passage]        # passages judged to state the answer (results field, generator input)
    retrieval_retries: int         # corrective loops taken
    # answer
    answer: str                    # generated answer, or the refusal / disclosure text at the end
    citations: list[str]           # chunk ids the answer cites; always a subset of retained
    verdict: str | None            # passed | unsupported (soft) | ungrounded (hard); None if not reached
    issues: list[str]              # why verification failed; fed back to the regeneration prompt
    regenerations: int             # regenerations after failed verification
    # outcome
    termination: str               # why the graph ended
    trace: Annotated[list[dict[str, Any]], operator.add]  # per-node timings and decisions (append-only)


# node -> (fields read, fields written). Enforced by _node(); printed as the state table in the report.
NODE_IO: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "retrieve": (frozenset({"question", "depth", "retrieved"}),
                 frozenset({"candidates", "retrieved"})),
    "grade": (frozenset({"question", "candidates", "graded", "deadline"}),
              frozenset({"sufficient", "retained", "graded"})),
    "rewrite": (frozenset({"depth", "retrieval_retries"}),
                frozenset({"depth", "retrieval_retries"})),
    "generate": (frozenset({"question", "retained", "verdict", "issues", "regenerations"}),
                 frozenset({"answer", "citations", "regenerations"})),
    "verify": (frozenset({"question", "retained", "answer", "citations"}),
               frozenset({"verdict", "issues"})),
    "finish": (frozenset(), frozenset({"termination"})),
    "disclose": (frozenset({"answer", "issues"}), frozenset({"answer", "termination"})),
    "refuse": (frozenset({"question", "graded", "retained", "verdict", "issues", "retrieval_retries"}),
               frozenset({"answer", "citations", "termination"})),
}
ROUTER_READS: dict[str, frozenset[str]] = {
    "route_after_grade": frozenset({"sufficient", "retrieval_retries", "deadline"}),
    "route_after_verify": frozenset({"verdict", "answer", "regenerations", "deadline"}),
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
        if isinstance(x, bool):
            continue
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
        # longest path: retrieve, grade, R x (rewrite, retrieve, grade), generate, verify, G x (generate, verify), end node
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
                                 {"verified": "finish", "regenerate": "generate", "unsupported": "disclose",
                                  "ungrounded": "refuse"})
        sg.add_edge("finish", END)
        sg.add_edge("disclose", END)
        sg.add_edge("refuse", END)
        return sg.compile()

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    def initial_state(self, question: str) -> RAGState:
        return RAGState(
            question=question, deadline=time.monotonic() + self.cfg.graph.time_budget_s,
            depth=self.cfg.retrieval.top_k, candidates=[], retrieved=[], graded=[], sufficient=None, retained=[],
            retrieval_retries=0, answer="", citations=[], verdict=None, issues=[], regenerations=0,
            termination="", trace=[],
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
            "refused": s["termination"] not in (ANSWERED, ANSWERED_UNVERIFIED),
            "citations": [{"doc": by_id[c]["doc"], "location": f"{by_id[c]['section']} ({by_id[c]['url']})",
                           "chunk_id": c} for c in s["citations"] if c in by_id],
            "retrieved": s["retrieved"],
            "retained": [p["chunk_id"] for p in s["retained"]],
            "verified": None if s["verdict"] is None else s["verdict"] == PASSED,
            "retries": s["retrieval_retries"] + s["regenerations"],
            "termination": s["termination"],
            "latency_s": round(latency_s, 2),
        }

    # ---- helpers ------------------------------------------------------------------------
    def _context(self, passages: list[Passage], question: str) -> str:
        return render_context(passages, list(range(1, len(passages) + 1)), query_terms([question]),
                              self.cfg.retrieval.passage_chars)

    @staticmethod
    def _header(p: Passage) -> str:
        return f"{p['doc']} | {p['section']} | {p['version']}"

    def _time_left(self, deadline: float) -> bool:
        return deadline - time.monotonic() >= self.cfg.graph.min_time_for_retry_s

    # ---- nodes ----------------------------------------------------------------------------
    def retrieve(self, s: dict[str, Any]) -> dict[str, Any]:
        """Hybrid retrieval (dense + BM25, reciprocal rank fusion) to the current depth."""
        hits = self.retriever.retrieve(s["question"], k=s["depth"])
        chunks = {c.chunk_id: c for c in self.store.get_chunks([h.chunk_id for h in hits])}
        candidates = [Passage(chunk_id=c.chunk_id, doc=c.doc, section=c.section, url=c.url, version=c.version,
                              kind=c.kind, text=c.text, dense_score=h.dense_score)
                      for h in hits if (c := chunks.get(h.chunk_id))]
        seen = set(s["retrieved"])
        new_ids = [p["chunk_id"] for p in candidates if p["chunk_id"] not in seen]
        return {"candidates": candidates, "retrieved": s["retrieved"] + new_ids,
                "_event": {"depth": s["depth"], "candidates": [p["chunk_id"] for p in candidates]}}

    def grade(self, s: dict[str, Any]) -> dict[str, Any]:
        """Explicit sufficiency decision: judge up to retained_k unseen candidates, best first, one at a time,
        and stop at the first that states the answer."""
        new = [p for p in s["candidates"] if p["chunk_id"] not in set(s["graded"])][: self.cfg.retrieval.retained_k]
        graded = list(s["graded"])
        if not new:
            return {"sufficient": False, "retained": [], "graded": graded,
                    "_event": {"decision": "no_new_evidence"}}
        top = max((p["dense_score"] or 0.0) for p in new)
        if top < self.cfg.retrieval.min_dense_score:
            return {"sufficient": False, "retained": [], "graded": graded + [p["chunk_id"] for p in new],
                    "_event": {"decision": "below_similarity_floor", "top_dense": round(top, 3)}}
        judged: list[dict[str, Any]] = []
        retained: list[Passage] = []
        for p in new:
            if judged and not self._time_left(s["deadline"]):
                break
            view = llm_view(p, query_terms([s["question"]]), self.cfg.retrieval.passage_chars)
            res = self.llm.complete_json(SYSTEM, grade_prompt(s["question"], self._header(p), view),
                                         GRADE_SCHEMA, self.cfg.llm.max_tokens.grade)
            graded.append(p["chunk_id"])
            answers = (res.data or {}).get("answers") is True
            judged.append({"chunk": p["chunk_id"], "answers": answers, "parsed": res.data is not None,
                           "llm": res.stats})
            if answers:
                retained = [p]
                break
        return {"sufficient": bool(retained), "retained": retained, "graded": graded,
                "_event": {"decision": "sufficient" if retained else "insufficient", "judged": judged}}

    def rewrite(self, s: dict[str, Any]) -> dict[str, Any]:
        """Corrective action, no LLM call: retrieve deeper; the grader then judges only unseen passages.

        An LLM query rewrite was tried first: it cost ~7 s per loop and produced paraphrases of the
        question (traces in docs/eval history), so it was replaced by widening the search.
        """
        depth = s["depth"] + self.cfg.retrieval.widen_step
        return {"depth": depth, "retrieval_retries": s["retrieval_retries"] + 1, "_event": {"depth": depth}}

    def generate(self, s: dict[str, Any]) -> dict[str, Any]:
        """Answer from the retained passages only; on a regeneration, the verifier's objections are added."""
        regenerating = s["verdict"] is not None
        task = ANSWER_TASK
        if regenerating:
            task += REGENERATE_NOTE.format(issues="; ".join(s["issues"])[:400])
        retained: list[Passage] = s["retained"]
        res = self.llm.complete_json(SYSTEM, with_context(self._context(retained, s["question"]), s["question"], task),
                                     ANSWER_SCHEMA, self.cfg.llm.max_tokens.answer)
        answer = str((res.data or {}).get("answer", "")).strip()
        citations = [retained[i - 1]["chunk_id"] for i in _labels(res.data, "citations", len(retained))]
        if answer and not (res.data or {}).get("citations") and len(retained) == 1:
            # run 2, q10: a correct answer with an empty citation list, twice. With one passage in context
            # there is nothing to choose; the grounding checks below still test the answer against it.
            citations = [retained[0]["chunk_id"]]
        update: dict[str, Any] = {"answer": answer, "citations": citations,
                                  "_event": {"regeneration": regenerating, "quote": (res.data or {}).get("quote"),
                                             "answer": answer, "citations": citations,
                                             "parsed": res.data is not None, "llm": res.stats}}
        if regenerating:
            update["regenerations"] = s["regenerations"] + 1
        return update

    def verify(self, s: dict[str, Any]) -> dict[str, Any]:
        """Hard grounding check first (no LLM), then the soft checks."""
        retained: list[Passage] = s["retained"]
        cited = [p for p in retained if p["chunk_id"] in s["citations"]]
        # the header (document, section, version) is shown to the model, so naming it is grounded (run 2, q16)
        sources = [f"{self._header(p)}\n{p['text']}" for p in cited]
        event: dict[str, Any] = {}
        # hard: an answer that is empty, cites nothing, or names things its sources do not contain
        hard: list[str] = []
        if not s["answer"]:
            hard.append("the generator produced no answer")
        elif not cited:
            hard.append("the answer cites no retained passage; cite the passage numbers you used")
        else:
            terms = unsupported_terms(s["answer"], sources, s["question"])
            if terms:
                hard.append("these terms are not in the cited passages: " + ", ".join(terms))
        if hard:
            return {"verdict": UNGROUNDED, "issues": hard, "_event": {"hard": hard}}
        # soft: word-level support per sentence, then the LLM's verdict
        soft: list[str] = []
        support = sentence_support(s["answer"], sources, s["question"], STOPWORDS)
        event["sentence_support"] = round(support, 2)
        if support < self.cfg.graph.min_sentence_support:
            soft.append(f"a sentence uses words the cited passages do not (support {support:.2f})")
        elif self.cfg.graph.llm_verify:
            res = self.llm.complete_json(SYSTEM, with_context(self._context(retained, s["question"]), s["question"],
                                                              VERIFY_TASK.format(answer=s["answer"])),
                                         VERIFY_SCHEMA, self.cfg.llm.max_tokens.verify)
            event["llm"] = res.stats
            event["llm_supported"] = (res.data or {}).get("supported")
            if (res.data or {}).get("supported") is not True:
                soft.append("the verifier model judged the answer not supported by the cited passages")
        event["soft"] = soft
        return {"verdict": UNSUPPORTED if soft else PASSED, "issues": soft, "_event": event}

    def finish(self, s: dict[str, Any]) -> dict[str, Any]:
        return {"termination": ANSWERED}

    def disclose(self, s: dict[str, Any]) -> dict[str, Any]:
        """Soft verification failed even after regeneration: deliver, but say so in the answer itself."""
        disclosed = (f"{s['answer']}\n\n[Not verified: {'; '.join(s['issues'])}. Check the cited passage before "
                     "relying on this answer.]")
        return {"answer": disclosed, "termination": ANSWERED_UNVERIFIED}

    def refuse(self, s: dict[str, Any]) -> dict[str, Any]:
        """Every refusal says what was looked for and why it is not answering."""
        if s["verdict"] is not None:
            sections = ", ".join(sorted({p["section"] for p in s["retained"]})) or "none"
            text = (f"I found a passage that looks relevant ({sections}), but my answer named things that passage "
                    f"does not contain, so I am not answering. Problem: {'; '.join(s['issues'])}.")
            return {"answer": text, "citations": [], "termination": REFUSED_UNVERIFIED}
        max_retries = self.cfg.graph.max_retrieval_retries
        if s["retrieval_retries"] >= max_retries:
            termination = RETRY_LIMIT if max_retries > 0 else REFUSED_NO_CONTEXT
        else:
            termination = TIME_BUDGET
        examined = [c.section for c in self.store.get_chunks(s["graded"])]
        listed = "; ".join(dict.fromkeys(examined)) or "none"
        text = (f"The documentation I hold ({self.corpus_summary}) does not cover this question. I searched for "
                f"\"{s['question']}\" and examined {len(examined)} passages ({listed}); none of them states the answer.")
        return {"answer": text, "citations": [], "termination": termination}

    # ---- routers ------------------------------------------------------------------------
    def route_after_grade(self, s: dict[str, Any]) -> str:
        if s["sufficient"]:
            return "sufficient"
        if s["retrieval_retries"] < self.cfg.graph.max_retrieval_retries and self._time_left(s["deadline"]):
            return "retry"
        return "exhausted"

    def route_after_verify(self, s: dict[str, Any]) -> str:
        if s["verdict"] == PASSED:
            return "verified"
        if s["answer"] and s["regenerations"] < self.cfg.graph.max_regenerations and self._time_left(s["deadline"]):
            return "regenerate"
        if s["verdict"] == UNSUPPORTED:
            return "unsupported"
        return "ungrounded"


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
