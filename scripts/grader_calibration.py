"""Compare grader prompt wordings on the first-attempt window (see docs/grader_calibration.md).

    python scripts/grader_calibration.py q01,q02,q10,q12,q14,q15,q17,q18,q19,q20 450 > docs/grader_calibration.jsonl
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ragdoc.config import load_config, ROOT
from ragdoc.graph import build_workflow
from ragdoc.gold import load_questions
from ragdoc.passages import render_context, query_terms, compress
from ragdoc.prompts import SYSTEM, with_context
from ragdoc.textnorm import normalise
BUDGET = int(sys.argv[2]); ids = sys.argv[1].split(",")
cfg = load_config(); wf = build_workflow(cfg); wf.llm.warm_up()
V = {}
V["strict"] = ("Task: decide whether the passages contain the information needed to answer the question.\n"
 "- relevant: numbers of the passages that state part of the answer.\n- sufficient: true only if the relevant passages together answer the whole question. If the question asks about something the passages do not describe, it is false, even if you know the answer yourself.\n- missing: if not sufficient, what is missing, at most 10 words; else empty.",
 {"type":"object","properties":{"relevant":{"type":"array","items":{"type":"integer"}},"sufficient":{"type":"boolean"},"missing":{"type":"string"}},"required":["relevant","sufficient","missing"]})
V["evidence"] = ("Task: find the evidence for an answer.\n- evidence: copy word for word the sentence or table row from the passages that answers the question, with its passage number. Give one item per part of the question, at most 2. Leave it empty if no passage answers the question; do not use your own knowledge.\n- sufficient: true if the evidence answers the question.\n- missing: if not sufficient, a short search query for what is missing; else empty.",
 {"type":"object","properties":{"evidence":{"type":"array","maxItems":2,"items":{"type":"object","properties":{"passage":{"type":"integer"},"quote":{"type":"string"}},"required":["passage","quote"]}},"sufficient":{"type":"boolean"},"missing":{"type":"string"}},"required":["evidence","sufficient","missing"]})
V["main_part"] = ("Task: can the question be answered from these passages?\n- relevant: numbers of the passages that directly answer the question or its main part (not ones that are merely on a related topic).\n- sufficient: true if the relevant passages answer the question; false if the passages do not describe what is asked, even if you know the answer yourself.\n- missing: if not sufficient, a short search query for what is missing; else empty.",
 {"type":"object","properties":{"relevant":{"type":"array","items":{"type":"integer"}},"sufficient":{"type":"boolean"},"missing":{"type":"string"}},"required":["relevant","sufficient","missing"]})
rows=[]
for q in load_questions(ROOT / "questions.jsonl"):
    if q.id not in ids: continue
    hits = wf.retriever.retrieve(q.question, k=3)
    chunks = wf.store.get_chunks([h.chunk_id for h in hits])
    terms = query_terms([q.question])
    views = [compress(c.text, c.kind, terms, BUDGET) for c in chunks]
    survive = [any(normalise(p["quote"]) in normalise(v) for v in views) for p in q.gold_passages]
    ctx = "\n\n".join(f"[{i}] {c.doc} | {c.section} | {c.version}\n{v}" for i,(c,v) in enumerate(zip(chunks,views),1))
    for name,(task,schema) in V.items():
        r = wf.llm.complete_json(SYSTEM, with_context(ctx, q.question, task), schema, 96)
        print(json.dumps({"id":q.id,"cat":q.category,"variant":name,"gold_in_view":survive,"out":r.data,"ptok":r.stats["prompt_tokens"],"wall":r.stats["wall_s"]}), flush=True)
