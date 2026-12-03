# Verifier calibration

Run 1 rejected 9 answers in verification; reading the traces, 7 of them were correct (q01, q03, q07,
q08, q09, q10, q16). The LLM verifier, asked to *list unsupported claims*, quoted sentences copied
verbatim from the passage as "unsupported" and twice overran its token cap (unparseable output).

Test set: the 9 answers generated in run 1 (with their cited chunks), plus one hand-written wrong
answer per question that is plausible but contradicts or goes beyond the passage (e.g. "`Path.unlink()`
silently does nothing", "`%U` gives the ISO week"). Raw: `verifier_calibration.jsonl`; script:
`scripts/verifier_calibration.py`.

| check | correct answers accepted | wrong answers rejected | cost |
|---|---|---|---|
| LLM: single verdict, `{"supported": bool}` | 6/9 | 6/9 | ~3–10 s, 1 output token |
| LLM: `{"contradicts", "supported"}` | 2/9 | 9/9 | rejects nearly everything |
| word support per sentence ≥ 0.7 | 8/9 (rejected q11, whose answer was itself inaccurate) | 4/9 | ~0 s |
| hard check: identifiers / format codes / numbers present in cited text | 9/9 | 1/9 (`%U`, after making format codes case-sensitive) | ~0 s |

Within every pair the correct answer had higher word support than the wrong one, but the absolute
ranges overlap, so no threshold separates them cleanly.

Policy adopted, matched to measured reliability:

- **hard check fails** (a name, code or number the cited passage does not contain; no citation;
  empty answer) → regenerate once, then **refuse** (`refused_unverified`). This check has no false
  rejections on the test set and catches the failure that matters most here: version and API details
  invented from memory.
- **soft checks fail** (word support < 0.7, then the single-verdict LLM check) → regenerate once, then
  **deliver with the failure disclosed** (`answered_unverified`, `verified: false`, and a "Not verified"
  note in the answer text). The brief allows either; refusing on a check that is right two times in
  three converted correct answers into refusals in run 1.
