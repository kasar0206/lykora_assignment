"""Per-passage yes/no grader on the top-3 hybrid candidates of all 20 questions (docs/grader_calibration.md)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ragdoc.config import load_config, ROOT
from ragdoc.graph import build_workflow
from ragdoc.gold import load_questions, gold_chunk_ids
from ragdoc.passages import compress, query_terms
from ragdoc.prompts import SYSTEM
BUDGET = 450
cfg = load_config(); wf = build_workflow(cfg); wf.llm.warm_up()
chunks_all = wf.store.all_chunks()
TASK = ("Task: does the documentation passage below state the answer to this question, or to its main part? "
        "A passage that is only on a related topic does not. Judge from the passage alone, not from what you know.\n"
        "answers: true or false.")
SCHEMA = {"type":"object","properties":{"answers":{"type":"boolean"}},"required":["answers"]}
for q in load_questions(ROOT/"questions.jsonl"):
    gold = set().union(*gold_chunk_ids(q, chunks_all)) if q.gold_passages else set()
    hits = wf.retriever.retrieve(q.question, k=3)
    for rank, c in enumerate(wf.store.get_chunks([h.chunk_id for h in hits]), 1):
        view = compress(c.text, c.kind, query_terms([q.question]), BUDGET)
        user = f"Question: {q.question}\n\n{TASK}\n\nPassage ({c.doc} | {c.section} | {c.version}):\n{view}"
        r = wf.llm.complete_json(SYSTEM, user, SCHEMA, 8)
        print(json.dumps({"id": q.id, "cat": q.category, "rank": rank, "chunk": c.chunk_id, "gold": c.chunk_id in gold,
                          "out": r.data, "ptok": r.stats["prompt_tokens"], "prompt_s": r.stats["prompt_s"], "wall": r.stats["wall_s"]}), flush=True)
