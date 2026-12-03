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
note often repeated the question verbatim, so the final prompt asks for 2-6 search keywords instead
(that note becomes the retry query).
