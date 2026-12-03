"""Run the workflow over questions.jsonl and write results.jsonl plus the evaluation summary.

    python evaluate.py                 # all 20 questions
    python evaluate.py --ids q01,q10   # a subset (results.jsonl is still rewritten, so use for probing only)

Outputs
  results.jsonl                      one row per question, exactly the schema of the brief
  docs/eval/traces.jsonl             node-by-node trace per question (the three failure analyses use it)
  docs/eval/summary.md               retrieval hit rates, refusal behaviour, terminations, latency
  docs/eval/groundedness_review.md   worksheet for the manual groundedness pass (filled in by hand)

The category label is used here only to aggregate numbers; the workflow never sees it.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .config import ROOT, Config, load_config
from .gold import Question, gold_chunk_ids, is_hit, load_questions
from .graph import Workflow, build_workflow
from .passages import compress, query_terms
from .textnorm import normalise

RESULT_KEYS = ("id", "answer", "refused", "citations", "retrieved", "retained", "verified", "retries",
               "termination", "latency_s")
ANSWERABLE = ("single_passage", "table_lookup", "multi_document", "version_dependent")


def run_all(wf: Workflow, questions: list[Question]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, traces = [], []
    for i, q in enumerate(questions, start=1):
        result, trace = wf.run(q.question)
        row = {"id": q.id, **result}
        rows.append({k: row[k] for k in RESULT_KEYS})
        traces.append({"id": q.id, "question": q.question, "trace": trace})
        print(f"[{i:>2}/{len(questions)}] {q.id} {q.category:<17} {result['termination']:<18} "
              f"retries={result['retries']} {result['latency_s']:>6.1f}s  {result['answer'][:70]!r}", flush=True)
    return rows, traces


def _pct(n: int, d: int) -> str:
    return f"{n}/{d}" + (f" ({100 * n / d:.0f}%)" if d else "")


def summarise(cfg: Config, wf: Workflow, questions: list[Question], rows: list[dict[str, Any]]) -> str:
    chunks = wf.store.all_chunks()
    by_id = {c.chunk_id: c for c in chunks}
    k = cfg.retrieval.top_k
    out = ["# Evaluation summary", "",
           f"LLM `{cfg.llm.model}` (Ollama, num_thread={cfg.llm.num_thread}, num_gpu={cfg.llm.num_gpu}), "
           f"embeddings `{cfg.embeddings.model}`, retrieval `{cfg.retrieval.mode}`, "
           f"grading window {cfg.retrieval.retained_k}, max retrieval retries {cfg.graph.max_retrieval_retries}, "
           f"max regenerations {cfg.graph.max_regenerations}.", ""]

    # ---- retrieval ------------------------------------------------------------------
    out += ["## Retrieval", "",
            "A gold passage is matched to a chunk when its normalised quote is a substring of the normalised "
            "chunk text from the same document (see `src/ragdoc/gold.py`; the chunker is tested to never "
            "split a gold quote). A question is a hit when at least one of its gold passages is matched.",
            f"`hit@{k}` uses the first-attempt retrieval (the first {k} ids of `retrieved`); "
            "`hit@all` uses everything retrieved across corrective loops; `retained` is what survived grading. "
            "`all gold` (multi-document) requires every gold passage, not just one.", "",
            f"| category | n | hit@{k} | hit@all retrieved | in retained | all gold in retained | "
            "gold text kept in LLM view |", "|---|---|---|---|---|---|---|"]
    row_by_id = {r["id"]: r for r in rows}
    totals: dict[str, list[int]] = defaultdict(lambda: [0] * 6)
    for cat in ANSWERABLE:
        t = [0] * 6
        for q in (q for q in questions if q.category == cat and q.id in row_by_id):
            r = row_by_id[q.id]
            gold = gold_chunk_ids(q, chunks)
            t[0] += 1
            t[1] += is_hit(gold, r["retrieved"][:k])
            t[2] += is_hit(gold, r["retrieved"])
            t[3] += is_hit(gold, r["retained"])
            t[4] += all(g & set(r["retained"]) for g in gold)
            terms = query_terms([q.question])
            kept = [c for c in r["retained"] if any(c in g for g in gold)]
            t[5] += any(normalise(p["quote"]) in normalise(compress(by_id[c].text, by_id[c].kind, terms,
                                                                    cfg.retrieval.passage_chars))
                        for c in kept for p in q.gold_passages)
        if t[0]:
            out.append(f"| {cat} | {t[0]} | {_pct(t[1], t[0])} | {_pct(t[2], t[0])} | {_pct(t[3], t[0])} | "
                       f"{_pct(t[4], t[0])} | {_pct(t[5], t[0])} |")
            totals["all"] = [a + b for a, b in zip(totals["all"], t)]
    a = totals["all"]
    if a[0]:
        out.append(f"| **all answerable** | {a[0]} | {_pct(a[1], a[0])} | {_pct(a[2], a[0])} | {_pct(a[3], a[0])} | "
                   f"{_pct(a[4], a[0])} | {_pct(a[5], a[0])} |")
    out.append("")
    out.append("\"gold text kept in LLM view\": a retained gold chunk whose gold quote survived query-focused "
               f"compression to {cfg.retrieval.passage_chars} characters, i.e. the model could actually read it.")

    # ---- refusals ---------------------------------------------------------------------
    cat_of = {q.id: q.category for q in questions}
    unans = [r for r in rows if cat_of[r["id"]] == "unanswerable"]
    ans = [r for r in rows if cat_of[r["id"]] != "unanswerable"]
    out += ["", "## Refusal behaviour", "",
            f"- Unanswerable questions refused: **{_pct(sum(r['refused'] for r in unans), len(unans))}**",
            f"- Answerable questions wrongly refused: **{_pct(sum(r['refused'] for r in ans), len(ans))}**",
            f"- Answers delivered: {sum(not r['refused'] for r in rows)} "
            f"({sum(r['verified'] is True for r in rows)} verified, "
            f"{sum(r['termination'] == 'answered_unverified' for r in rows)} delivered with the failed "
            "verification disclosed)", "",
            "| id | category | refused | termination | verified | retries | latency s |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['id']} | {cat_of[r['id']]} | {r['refused']} | {r['termination']} | {r['verified']} | "
                   f"{r['retries']} | {r['latency_s']} |")

    # ---- terminations & latency ----------------------------------------------------------
    lat = sorted(r["latency_s"] for r in rows)
    p95 = lat[min(len(lat) - 1, max(0, round(0.95 * len(lat)) - 1))]
    out += ["", "## Terminations", ""]
    out += [f"- `{t}`: {n}" for t, n in Counter(r["termination"] for r in rows).most_common()]
    out += ["", "## Latency (wall clock per question, warm model)", "",
            f"- median **{statistics.median(lat):.1f} s**, p95 **{p95:.1f} s**, min {lat[0]:.1f} s, "
            f"max {lat[-1]:.1f} s over {len(lat)} questions",
            f"- median for answered questions: "
            f"{statistics.median([r['latency_s'] for r in rows if not r['refused']] or [0]):.1f} s"]
    return "\n".join(out) + "\n"


def groundedness_sheet(wf: Workflow, questions: list[Question], rows: list[dict[str, Any]]) -> str:
    by_id = {c.chunk_id: c for c in wf.store.all_chunks()}
    qs = {q.id: q for q in questions}
    out = ["# Groundedness review (manual)", "",
           "For every non-refused answer: split it into factual claims and mark each one S (supported by a "
           "cited passage), U (unsupported) or W (contradicted / wrong). Also mark whether the answer is "
           "correct against the gold answer. Filled in by hand, not by an LLM.", ""]
    for r in rows:
        if r["refused"]:
            continue
        q = qs[r["id"]]
        out += [f"## {r['id']} ({q.category})", "", f"**Question:** {q.question}", "",
                f"**Answer:** {r['answer']}", "", f"**Gold:** {q.gold_answer}", "", "**Cited passages:**", ""]
        for c in r["citations"]:
            text = by_id[c["chunk_id"]].text.replace("\n", "\n> ")
            out += [f"- `{c['chunk_id']}` {c['location']}", "", f"> {text}", ""]
        out += ["| claim | S / U / W | note |", "|---|---|---|", "|  |  |  |", "",
                "Correct vs gold: ☐ yes ☐ partly ☐ no", ""]
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", help="comma-separated question ids (default: all)")
    args = parser.parse_args()
    cfg = load_config()
    questions = load_questions(ROOT / cfg.paths.questions_file)
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q.id in wanted]
    wf = build_workflow(cfg)
    ok, why = wf.llm.health()
    if not ok:
        raise SystemExit(f"LLM not available: {why}")
    (ROOT / cfg.paths.graph_mermaid).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / cfg.paths.graph_mermaid).write_text(wf.mermaid(), encoding="utf-8")
    print("Warming up the model (not counted in latency)...", flush=True)
    wf.llm.warm_up()
    rows, traces = run_all(wf, questions)

    (ROOT / cfg.paths.results_file).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    eval_dir = ROOT / "docs" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces), encoding="utf-8")
    summary = summarise(cfg, wf, questions, rows)
    (eval_dir / "summary.md").write_text(summary, encoding="utf-8")
    (eval_dir / "groundedness_review.md").write_text(groundedness_sheet(wf, questions, rows), encoding="utf-8")
    print("\n" + summary)


if __name__ == "__main__":
    main()
