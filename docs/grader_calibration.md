# Grader prompt calibration

Three wordings of the sufficiency grader, run on the same first-attempt window (hybrid top-3, passages
compressed to 450 characters) for 6 answerable and 4 unanswerable questions, `qwen2.5:3b` on CPU.
Raw outputs: `grader_calibration.jsonl`; script: `scripts/grader_calibration.py`. The questions are from
the evaluation set, so this is tuning on test data at the level of prompt wording, and is reported as such.

| question | gold in window | strict ("whole question") | evidence extraction | main part (chosen) |
|---|---|---|---|---|
| q01 single_passage | yes | insufficient ✗ | sufficient ✓ | sufficient ✓ |
| q02 single_passage | yes | insufficient ✗ | sufficient ✓ | insufficient ✗ |
| q10 table_lookup | yes | insufficient ✗ | sufficient ✓ | sufficient ✓ |
| q12 table_lookup | yes | insufficient ✗ | unparseable ✗ | sufficient ✓ |
| q14 multi_document | no | insufficient (correct) | unparseable | insufficient (correct) |
| q15 multi_document | no | insufficient (correct) | unparseable | insufficient (correct) |
| q17–q20 unanswerable | — | 4/4 refused | 4/4 refused (2 parsed as no-evidence) | 4/4 refused |

Evidence extraction was as accurate on parsed outputs but produced long outputs that were cut by the
token cap in 5 of 10 cases, and cost ~2x the generation time. "Main part" was chosen. Its `missing`
note often repeated the question verbatim, so the prompt was changed to ask for 2-6 search keywords
(that note became the retry query). Both the window grader and the LLM query rewrite were later
replaced: see round 2 below; the retry now widens retrieval without an LLM call.

## Round 2: one passage at a time (adopted)

Run 1 of the full evaluation (`docs/eval/run1_window_grader/`) showed the window grader still rejected
10 of 16 answerable questions on the first attempt and cost 15–28 s per call (600–900 prompt tokens).
Round 2 asked a yes/no question per passage ("does this passage state the answer, or its main part?"),
for the top-3 hybrid candidates of all 20 questions, passages compressed to 450 characters.
Raw: `grader_calibration_per_passage.jsonl`; script: `scripts/grader_calibration_per_passage.py`.

| | window grader (run 1, first attempt) | per-passage yes/no |
|---|---|---|
| answerable judged sufficient | 6/16 | **8/16** |
| gold passage in top-3 and judged "yes" | – | 7/11 |
| unanswerable refused (all passages "no") | 4/4 | **4/4** (12/12 passages "no") |
| prompt tokens per call | 600–900 | ~250 |

Missed: the gold passage was shown and judged "no" for q02, q04, q08, q12 (grader false negatives);
for q06, q13, q14, q15 the gold passage was not in the top 3 or was judged "no" at rank 2–3, which the
deeper corrective retry is meant to reach. Non-gold passages judged "yes" (q03, q10, q16) were other
chunks that also state the answer (e.g. the same table seen from another entry).

## Round 3: a more lenient wording (rejected)

Run 3 showed the grader still answering "no" to gold passages that state the answer plainly (q02:
"If parents is false (the default), a missing parent raises FileNotFoundError."). Round 3 compared the
adopted wording with a lenient one ("can the question be answered, at least in part, from the passage?
true if it contains a sentence, table row or example that gives the answer"), per passage, on the
top-3 hybrid candidates of all 20 questions. Raw: `grader_calibration_round3.jsonl`; script:
`scripts/grader_calibration_round3.py`.

| | adopted wording | lenient wording |
|---|---|---|
| gold passages judged "yes" | **7/13** | 6/13 |
| non-gold passages (answerable questions) judged "yes" | **7/35** | 10/35 |
| unanswerable-question passages judged "yes" | 0/12 | 0/12 |
| answerable questions with a "yes" in the top 3 | 9/16 | 10/16 |
| ... of which the first "yes" was a gold passage | **7** | 6 |
| median time per call | 3.8 s | 4.6 s |

Leniency moved acceptances from gold to non-gold passages rather than adding gold ones, so the adopted
wording stays. Gold passages judged "no" by both: q02, q08, q12, q13, q14. This is the 3B model's limit
as a judge, and the largest single source of wrong refusals (see the report, section 5).
