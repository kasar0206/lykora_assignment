"""Verifier wordings on the 9 answers generated in run 1 and 9 hand-written wrong answers (docs/verifier_calibration.md)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ragdoc.config import load_config, ROOT
from ragdoc.graph import build_workflow
from ragdoc.passages import render_context, query_terms
from ragdoc.prompts import SYSTEM, with_context
cfg = load_config(); wf = build_workflow(cfg); wf.llm.warm_up()
traces = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT/"docs/eval/run1_window_grader/traces.jsonl", encoding="utf-8")}
WRONG = {
 "q01": "By default Path.unlink() silently does nothing when the file does not exist.",
 "q03": "On Windows, Path.rename() silently overwrites the existing target.",
 "q07": "Because strptime() cannot parse any date string that has no year in it.",
 "q08": "Pydantic raises a validation error, because strings are never converted to int.",
 "q09": "Because FastAPI sorts path operations alphabetically before matching them.",
 "q10": "The %U directive gives the ISO 8601 week number; week 01 starts on the first Sunday of the year.",
 "q11": "%f gives milliseconds, padded to 3 digits.",
 "q13": "Give the field a default of None, for example f3: str = None.",
 "q16": "No. In Python 3.14 a single dot still raises ValueError.",
}
V = {
 "bool_first": ("Proposed answer: {a}\n\nTask: is everything the proposed answer says stated in the passages above? "
                "Rephrasing is fine; a claim that the passages do not state, or that contradicts them, is not. "
                "supported: true or false.",
                {"type":"object","properties":{"supported":{"type":"boolean"}},"required":["supported"]}, 8),
 "contradiction": ("Proposed answer: {a}\n\nTask: compare the proposed answer with the passages above.\n"
                   "- contradicts: true if the answer says something the passages contradict or do not say.\n"
                   "- supported: true if the passages state what the answer says (rephrasing is fine).",
                {"type":"object","properties":{"contradicts":{"type":"boolean"},"supported":{"type":"boolean"}},"required":["contradicts","supported"]}, 16),
}
for qid, wrong in WRONG.items():
    t = traces[qid]; gens = [e for e in t["trace"] if e["node"] == "generate"]
    good, cites = gens[0]["answer"], gens[0]["citations"]
    chunks = wf.store.get_chunks(cites)
    ps = [dict(chunk_id=c.chunk_id, doc=c.doc, section=c.section, url=c.url, version=c.version, kind=c.kind, text=c.text, dense_score=None) for c in chunks]
    ctx = render_context(ps, list(range(1, len(ps)+1)), query_terms([t["question"]]), cfg.retrieval.passage_chars)
    for label, ans in (("correct", good), ("wrong", wrong)):
        for name, (task, schema, mt) in V.items():
            r = wf.llm.complete_json(SYSTEM, with_context(ctx, t["question"], task.format(a=ans)), schema, mt)
            print(json.dumps({"id": qid, "label": label, "variant": name, "out": r.data, "wall": r.stats["wall_s"]}), flush=True)
