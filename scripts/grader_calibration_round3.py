"""Grader wording, round 3 (docs/grader_calibration.md): the run-3 wording against a more lenient one,
per passage, on the top-3 hybrid candidates of all 20 questions, with the views the graph now uses."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ragdoc.config import ROOT, load_config  # noqa: E402
from ragdoc.gold import gold_chunk_ids, load_questions  # noqa: E402
from ragdoc.graph import Workflow, build_workflow  # noqa: E402
from ragdoc.passages import Passage, llm_view, query_terms  # noqa: E402
from ragdoc.prompts import GRADE_SCHEMA, GRADE_TASK, SYSTEM  # noqa: E402

WORDINGS = {
    "A_current": GRADE_TASK,
    "B_lenient": ("Task: can the question be answered, at least in part, from the documentation passage below? "
                  "true if the passage contains a sentence, table row or example that gives the answer; false if "
                  "it is only on a related topic. Judge from the passage alone, not from what you know.\n"
                  "answers: true or false."),
}

cfg = load_config()
wf = build_workflow(cfg)
wf.llm.warm_up()
chunks = wf.store.all_chunks()
out = open(ROOT / "docs" / "grader_calibration_round3.jsonl", "w", encoding="utf-8")
for q in load_questions(ROOT / cfg.paths.questions_file):
    gold = set().union(*gold_chunk_ids(q, chunks)) if q.gold_passages else set()
    hits = wf.retriever.retrieve(q.question, k=3)
    for rank, c in enumerate(wf.store.get_chunks([h.chunk_id for h in hits]), 1):
        p = Passage(chunk_id=c.chunk_id, doc=c.doc, section=c.section, url=c.url, version=c.version, kind=c.kind,
                    text=c.text, dense_score=None)
        view = llm_view(p, query_terms([q.question]), cfg.retrieval.passage_chars)
        for name, task in WORDINGS.items():
            user = f"Question: {q.question}\n\n{task}\n\nPassage ({Workflow._header(p)}):\n{view}"
            r = wf.llm.complete_json(SYSTEM, user, GRADE_SCHEMA, cfg.llm.max_tokens.grade)
            row = {"id": q.id, "cat": q.category, "rank": rank, "chunk": c.chunk_id, "gold": c.chunk_id in gold,
                   "wording": name, "answers": (r.data or {}).get("answers"), "wall": r.stats.get("wall_s")}
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps(row), flush=True)
