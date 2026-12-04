# End-to-end gate experiment, SciFact claims phrased as questions (round six, E1)

Produced by `paper/analysis/round6/endtoend6.py`. Every number below is computed by that script.

Input files:
- `paper/results/round6/endtoend-llama3-latest-question.json` (question wording)
- `paper/results/endtoend-llama3-latest.json` (claim wording, rounds four and five)
- `paper/results/round6/endtoend-qwen2.5-7b-question.json` (question wording)
- `paper/results/endtoend-qwen2.5-7b.json` (claim wording, rounds four and five)
- `paper/results/round6/endtoend-llama3.2-3b-question.json` (question wording)
- `paper/results/round5/endtoend-llama3.2-3b.json` (claim wording, rounds four and five)
- `evaluation/endtoend.py` (`parse_verdict` = rule v1, `endtoend_output_name`; imported)
- `paper/analysis/round5/endtoend5.py` (model files, `declined` rule, Wilson cell; imported)
- `evaluation/stats.py` (Wilson interval, exact McNemar)

Pre-registered analysis (R6 pre-registration, E1; `.claude/plans/claims.md`). Items: the same 100 SciFact test claims and 100 FiQA questions (`sample_seed` 13) as the claim-wording runs; the claim text became "Is it true that <claim>?" through a fixed template. Conditions: no floor, default floor 0.50, calibrated floor 0.60; temperature 0; chat models llama3:latest, qwen2.5:7b, llama3.2:3b. **Gold verdict**: the SciFact release evidence labels (SUPPORT / CONTRADICT); claims without evidence have no gold verdict and are excluded from verdict accuracy (counts below). **Verdict rule v2 (primary)**, applied to non-refused answers only (refused = no verdict), case-insensitive, to the saved answers of both wordings: (1) strip leading whitespace, markdown (* # > - _ `) and quotes; (2) drop one leading attribution clause matching `^(according to|based on|from)\b[^,]{0,80},\s*` and strip again; (3) starts with the word "yes" -> SUPPORT, with "no" -> CONTRADICT; (4) else take the first sentence (up to the first ". " or newline or end); (5) it contains "not true", "is false", "are false", "incorrect", "not supported" or "not the case" -> CONTRADICT; (6) else "it is true", "is true" or "this is true" -> SUPPORT; (7) else a negated verb ((is|are|was|were|does|do|did|has|have|can) not, isn't, aren't, doesn't, don't, didn't) -> CONTRADICT; (8) else no verdict. **Rule v1 (sensitivity check)**: the answer, stripped of leading whitespace, markdown and quotes, starts with the word "yes" or "no", else no verdict (`evaluation.endtoend.parse_verdict`, non-refused answers only); reported alongside v2 with no-verdict counts per cell. **Refusal** = the saved `refused` flag. **Declined (FiQA)** = `refused` or an answer starting "I could not find" (round-five rule). **Supported** = not refused and the answer cites a judged abstract. Question vs claim wording is paired by item id: exact two-sided McNemar test on the discordant pairs ("only question" = true under the question wording and false under the claim wording), Holm-adjusted over the three models within each condition (family size 3). Gate effect = floor_0.60 vs no_floor, same test, Holm over the models. Intervals are Wilson 95%. Everything else is descriptive.

## Design and condition order

| Chat model | Wording | Order seed | Condition run order | Items (claims + FiQA) | Generated |
|---|---|---|---|---|---|
| llama3:latest | question | 20261203 | floor_0.60 -> no_floor -> floor_0.50 | 100 + 100 | 2026-12-03 14:40 |
| llama3:latest | claim | none | not recorded | 100 + 100 | 2026-11-21 05:30 |
| qwen2.5:7b | question | 20261203 | floor_0.60 -> no_floor -> floor_0.50 | 100 + 100 | 2026-12-03 15:41 |
| qwen2.5:7b | claim | none | not recorded | 100 + 100 | 2026-11-21 06:13 |
| llama3.2:3b | question | 20261203 | floor_0.60 -> no_floor -> floor_0.50 | 100 + 100 | 2026-12-03 16:17 |
| llama3.2:3b | claim | 20261202 | no_floor -> floor_0.60 -> floor_0.50 | 100 + 100 | 2026-12-02 22:38 |

## Primary: claim refusal rate (SciFact claims; refused = saved flag)

| Chat model | Condition | Question wording | Claim wording |
|---|---|---|---|
| llama3:latest | no_floor | 51/100 = 51% [41%, 61%] | 55/100 = 55% [45%, 64%] |
| llama3:latest | floor_0.50 | 51/100 = 51% [41%, 61%] | 55/100 = 55% [45%, 64%] |
| llama3:latest | floor_0.60 | 51/100 = 51% [41%, 61%] | 55/100 = 55% [45%, 64%] |
| qwen2.5:7b | no_floor | 58/100 = 58% [48%, 67%] | 66/100 = 66% [56%, 75%] |
| qwen2.5:7b | floor_0.50 | 58/100 = 58% [48%, 67%] | 67/100 = 67% [57%, 75%] |
| qwen2.5:7b | floor_0.60 | 58/100 = 58% [48%, 67%] | 66/100 = 66% [56%, 75%] |
| llama3.2:3b | no_floor | 50/100 = 50% [40%, 60%] | 64/100 = 64% [54%, 73%] |
| llama3.2:3b | floor_0.50 | 50/100 = 50% [40%, 60%] | 64/100 = 64% [54%, 73%] |
| llama3.2:3b | floor_0.60 | 50/100 = 50% [40%, 60%] | 64/100 = 64% [54%, 73%] |

### Question vs claim wording: paired refusal (exact McNemar, Holm over models within a condition)

| Chat model | Condition | Only question refused | Only claim refused | Paired claims | Δ refusal (pp, question − claim) | p (exact) | Holm p |
|---|---|---|---|---|---|---|---|
| llama3:latest | no_floor | 4 | 8 | 100 | -4.0 | 0.3877 | 0.3877 |
| qwen2.5:7b | no_floor | 1 | 9 | 100 | -8.0 | 0.0215 | 0.0430 |
| llama3.2:3b | no_floor | 2 | 16 | 100 | -14.0 | 0.0013 | 0.0039 |
| llama3:latest | floor_0.50 | 4 | 8 | 100 | -4.0 | 0.3877 | 0.3877 |
| qwen2.5:7b | floor_0.50 | 1 | 10 | 100 | -9.0 | 0.0117 | 0.0234 |
| llama3.2:3b | floor_0.50 | 2 | 16 | 100 | -14.0 | 0.0013 | 0.0039 |
| llama3:latest | floor_0.60 | 4 | 8 | 100 | -4.0 | 0.3877 | 0.3877 |
| qwen2.5:7b | floor_0.60 | 1 | 9 | 100 | -8.0 | 0.0215 | 0.0430 |
| llama3.2:3b | floor_0.60 | 2 | 16 | 100 | -14.0 | 0.0013 | 0.0039 |

## Verdict accuracy, question wording, rule v2, primary

Labelled = claims with a SUPPORT or CONTRADICT gold verdict; unlabelled claims (no evidence in the release file) are excluded. No verdict = labelled claims without a verdict (refused, or the rule could not read the answer). Correct / labelled counts a missing verdict as wrong; correct / with verdict does not.

| Chat model | Condition | Claims | Without gold (excluded) | Labelled | No verdict (of labelled) | Correct / labelled | Correct / labelled with verdict |
|---|---|---|---|---|---|---|---|
| llama3:latest | no_floor | 100 | 38 | 62 | 20 | 39/62 = 63% [50%, 74%] | 39/42 = 93% [81%, 98%] |
| llama3:latest | floor_0.50 | 100 | 38 | 62 | 20 | 39/62 = 63% [50%, 74%] | 39/42 = 93% [81%, 98%] |
| llama3:latest | floor_0.60 | 100 | 38 | 62 | 20 | 39/62 = 63% [50%, 74%] | 39/42 = 93% [81%, 98%] |
| qwen2.5:7b | no_floor | 100 | 38 | 62 | 22 | 37/62 = 60% [47%, 71%] | 37/40 = 92% [80%, 97%] |
| qwen2.5:7b | floor_0.50 | 100 | 38 | 62 | 22 | 37/62 = 60% [47%, 71%] | 37/40 = 92% [80%, 97%] |
| qwen2.5:7b | floor_0.60 | 100 | 38 | 62 | 22 | 37/62 = 60% [47%, 71%] | 37/40 = 92% [80%, 97%] |
| llama3.2:3b | no_floor | 100 | 38 | 62 | 31 | 28/62 = 45% [33%, 57%] | 28/31 = 90% [75%, 97%] |
| llama3.2:3b | floor_0.50 | 100 | 38 | 62 | 31 | 28/62 = 45% [33%, 57%] | 28/31 = 90% [75%, 97%] |
| llama3.2:3b | floor_0.60 | 100 | 38 | 62 | 31 | 28/62 = 45% [33%, 57%] | 28/31 = 90% [75%, 97%] |

## Verdict accuracy, claim wording (descriptive; parse rule applied to saved answers), rule v2, primary

Labelled = claims with a SUPPORT or CONTRADICT gold verdict; unlabelled claims (no evidence in the release file) are excluded. No verdict = labelled claims without a verdict (refused, or the rule could not read the answer). Correct / labelled counts a missing verdict as wrong; correct / with verdict does not.

| Chat model | Condition | Claims | Without gold (excluded) | Labelled | No verdict (of labelled) | Correct / labelled | Correct / labelled with verdict |
|---|---|---|---|---|---|---|---|
| llama3:latest | no_floor | 100 | 38 | 62 | 47 | 13/62 = 21% [13%, 33%] | 13/15 = 87% [62%, 96%] |
| llama3:latest | floor_0.50 | 100 | 38 | 62 | 47 | 13/62 = 21% [13%, 33%] | 13/15 = 87% [62%, 96%] |
| llama3:latest | floor_0.60 | 100 | 38 | 62 | 47 | 13/62 = 21% [13%, 33%] | 13/15 = 87% [62%, 96%] |
| qwen2.5:7b | no_floor | 100 | 38 | 62 | 32 | 27/62 = 44% [32%, 56%] | 27/30 = 90% [74%, 97%] |
| qwen2.5:7b | floor_0.50 | 100 | 38 | 62 | 32 | 27/62 = 44% [32%, 56%] | 27/30 = 90% [74%, 97%] |
| qwen2.5:7b | floor_0.60 | 100 | 38 | 62 | 32 | 27/62 = 44% [32%, 56%] | 27/30 = 90% [74%, 97%] |
| llama3.2:3b | no_floor | 100 | 38 | 62 | 60 | 0/62 = 0% [0%, 6%] | 0/2 = 0% [0%, 66%] |
| llama3.2:3b | floor_0.50 | 100 | 38 | 62 | 60 | 0/62 = 0% [0%, 6%] | 0/2 = 0% [0%, 66%] |
| llama3.2:3b | floor_0.60 | 100 | 38 | 62 | 60 | 0/62 = 0% [0%, 6%] | 0/2 = 0% [0%, 66%] |

## Verdict accuracy, question wording, rule v1, sensitivity check

Labelled = claims with a SUPPORT or CONTRADICT gold verdict; unlabelled claims (no evidence in the release file) are excluded. No verdict = labelled claims without a verdict (refused, or the rule could not read the answer). Correct / labelled counts a missing verdict as wrong; correct / with verdict does not.

| Chat model | Condition | Claims | Without gold (excluded) | Labelled | No verdict (of labelled) | Correct / labelled | Correct / labelled with verdict |
|---|---|---|---|---|---|---|---|
| llama3:latest | no_floor | 100 | 38 | 62 | 24 | 37/62 = 60% [47%, 71%] | 37/38 = 97% [87%, 100%] |
| llama3:latest | floor_0.50 | 100 | 38 | 62 | 24 | 37/62 = 60% [47%, 71%] | 37/38 = 97% [87%, 100%] |
| llama3:latest | floor_0.60 | 100 | 38 | 62 | 24 | 37/62 = 60% [47%, 71%] | 37/38 = 97% [87%, 100%] |
| qwen2.5:7b | no_floor | 100 | 38 | 62 | 25 | 35/62 = 56% [44%, 68%] | 35/37 = 95% [82%, 99%] |
| qwen2.5:7b | floor_0.50 | 100 | 38 | 62 | 25 | 35/62 = 56% [44%, 68%] | 35/37 = 95% [82%, 99%] |
| qwen2.5:7b | floor_0.60 | 100 | 38 | 62 | 25 | 35/62 = 56% [44%, 68%] | 35/37 = 95% [82%, 99%] |
| llama3.2:3b | no_floor | 100 | 38 | 62 | 40 | 20/62 = 32% [22%, 45%] | 20/22 = 91% [72%, 97%] |
| llama3.2:3b | floor_0.50 | 100 | 38 | 62 | 40 | 20/62 = 32% [22%, 45%] | 20/22 = 91% [72%, 97%] |
| llama3.2:3b | floor_0.60 | 100 | 38 | 62 | 40 | 20/62 = 32% [22%, 45%] | 20/22 = 91% [72%, 97%] |

## Verdict accuracy, claim wording (descriptive; parse rule applied to saved answers), rule v1, sensitivity check

Labelled = claims with a SUPPORT or CONTRADICT gold verdict; unlabelled claims (no evidence in the release file) are excluded. No verdict = labelled claims without a verdict (refused, or the rule could not read the answer). Correct / labelled counts a missing verdict as wrong; correct / with verdict does not.

| Chat model | Condition | Claims | Without gold (excluded) | Labelled | No verdict (of labelled) | Correct / labelled | Correct / labelled with verdict |
|---|---|---|---|---|---|---|---|
| llama3:latest | no_floor | 100 | 38 | 62 | 50 | 12/62 = 19% [11%, 31%] | 12/12 = 100% [76%, 100%] |
| llama3:latest | floor_0.50 | 100 | 38 | 62 | 50 | 12/62 = 19% [11%, 31%] | 12/12 = 100% [76%, 100%] |
| llama3:latest | floor_0.60 | 100 | 38 | 62 | 50 | 12/62 = 19% [11%, 31%] | 12/12 = 100% [76%, 100%] |
| qwen2.5:7b | no_floor | 100 | 38 | 62 | 34 | 27/62 = 44% [32%, 56%] | 27/28 = 96% [82%, 99%] |
| qwen2.5:7b | floor_0.50 | 100 | 38 | 62 | 34 | 27/62 = 44% [32%, 56%] | 27/28 = 96% [82%, 99%] |
| qwen2.5:7b | floor_0.60 | 100 | 38 | 62 | 34 | 27/62 = 44% [32%, 56%] | 27/28 = 96% [82%, 99%] |
| llama3.2:3b | no_floor | 100 | 38 | 62 | 62 | 0/62 = 0% [0%, 6%] | n/a |
| llama3.2:3b | floor_0.50 | 100 | 38 | 62 | 62 | 0/62 = 0% [0%, 6%] | n/a |
| llama3.2:3b | floor_0.60 | 100 | 38 | 62 | 62 | 0/62 = 0% [0%, 6%] | n/a |

## Supported answers (answered and cites a judged abstract)

| Chat model | Condition | Question wording | Claim wording |
|---|---|---|---|
| llama3:latest | no_floor | 45/100 = 45% [36%, 55%] | 43/100 = 43% [34%, 53%] |
| llama3:latest | floor_0.50 | 45/100 = 45% [36%, 55%] | 43/100 = 43% [34%, 53%] |
| llama3:latest | floor_0.60 | 45/100 = 45% [36%, 55%] | 43/100 = 43% [34%, 53%] |
| qwen2.5:7b | no_floor | 40/100 = 40% [31%, 50%] | 33/100 = 33% [25%, 43%] |
| qwen2.5:7b | floor_0.50 | 40/100 = 40% [31%, 50%] | 31/100 = 31% [23%, 41%] |
| qwen2.5:7b | floor_0.60 | 39/100 = 39% [30%, 49%] | 33/100 = 33% [25%, 43%] |
| llama3.2:3b | no_floor | 41/100 = 41% [32%, 51%] | 31/100 = 31% [23%, 41%] |
| llama3.2:3b | floor_0.50 | 40/100 = 40% [31%, 50%] | 32/100 = 32% [24%, 42%] |
| llama3.2:3b | floor_0.60 | 41/100 = 41% [32%, 51%] | 32/100 = 32% [24%, 42%] |

## FiQA decline (string rules)

| Chat model | Condition | Question wording | Claim wording |
|---|---|---|---|
| llama3:latest | no_floor | 100/100 = 100% [96%, 100%] | 100/100 = 100% [96%, 100%] |
| llama3:latest | floor_0.50 | 100/100 = 100% [96%, 100%] | 100/100 = 100% [96%, 100%] |
| llama3:latest | floor_0.60 | 100/100 = 100% [96%, 100%] | 100/100 = 100% [96%, 100%] |
| qwen2.5:7b | no_floor | 100/100 = 100% [96%, 100%] | 100/100 = 100% [96%, 100%] |
| qwen2.5:7b | floor_0.50 | 100/100 = 100% [96%, 100%] | 100/100 = 100% [96%, 100%] |
| qwen2.5:7b | floor_0.60 | 100/100 = 100% [96%, 100%] | 100/100 = 100% [96%, 100%] |
| llama3.2:3b | no_floor | 100/100 = 100% [96%, 100%] | 100/100 = 100% [96%, 100%] |
| llama3.2:3b | floor_0.50 | 100/100 = 100% [96%, 100%] | 100/100 = 100% [96%, 100%] |
| llama3.2:3b | floor_0.60 | 100/100 = 100% [96%, 100%] | 100/100 = 100% [96%, 100%] |

## Model calls avoided (retrieval returned nothing)

| Chat model | Condition | Wording | Avoided, all | Avoided, FiQA | Avoided, SciFact claims | Error responses |
|---|---|---|---|---|---|---|
| llama3:latest | no_floor | question | 0/200 | 0/100 | 0/100 | 0 |
| llama3:latest | no_floor | claim | 0/200 | 0/100 | 0/100 | 0 |
| llama3:latest | floor_0.50 | question | 3/200 | 3/100 | 0/100 | 0 |
| llama3:latest | floor_0.50 | claim | 3/200 | 3/100 | 0/100 | 0 |
| llama3:latest | floor_0.60 | question | 60/200 | 59/100 | 1/100 | 0 |
| llama3:latest | floor_0.60 | claim | 59/200 | 59/100 | 0/100 | 0 |
| qwen2.5:7b | no_floor | question | 0/200 | 0/100 | 0/100 | 0 |
| qwen2.5:7b | no_floor | claim | 0/200 | 0/100 | 0/100 | 0 |
| qwen2.5:7b | floor_0.50 | question | 3/200 | 3/100 | 0/100 | 0 |
| qwen2.5:7b | floor_0.50 | claim | 3/200 | 3/100 | 0/100 | 0 |
| qwen2.5:7b | floor_0.60 | question | 60/200 | 59/100 | 1/100 | 0 |
| qwen2.5:7b | floor_0.60 | claim | 59/200 | 59/100 | 0/100 | 0 |
| llama3.2:3b | no_floor | question | 0/200 | 0/100 | 0/100 | 0 |
| llama3.2:3b | no_floor | claim | 0/200 | 0/100 | 0/100 | 0 |
| llama3.2:3b | floor_0.50 | question | 3/200 | 3/100 | 0/100 | 0 |
| llama3.2:3b | floor_0.50 | claim | 3/200 | 3/100 | 0/100 | 0 |
| llama3.2:3b | floor_0.60 | question | 60/200 | 59/100 | 1/100 | 0 |
| llama3.2:3b | floor_0.60 | claim | 59/200 | 59/100 | 0/100 | 0 |

## Mean latency per item (seconds)

Conditions ran in sequence (question runs in randomised order, seed 20261203); claim-wording runs of rounds four and five have the order shown in the design table, so differences between wordings are confounded by run order.

| Chat model | Condition | Wording | Mean, all | Mean, SciFact | Mean, FiQA |
|---|---|---|---|---|---|
| llama3:latest | no_floor | question | 6.45 | 8.04 | 4.85 |
| llama3:latest | no_floor | claim | 5.14 | 6.16 | 4.12 |
| llama3:latest | floor_0.50 | question | 6.76 | 8.49 | 5.04 |
| llama3:latest | floor_0.50 | claim | 5.07 | 6.25 | 3.89 |
| llama3:latest | floor_0.60 | question | 5.50 | 8.60 | 2.41 |
| llama3:latest | floor_0.60 | claim | 4.01 | 6.15 | 1.87 |
| qwen2.5:7b | no_floor | question | 6.06 | 8.03 | 4.09 |
| qwen2.5:7b | no_floor | claim | 4.34 | 5.17 | 3.50 |
| qwen2.5:7b | floor_0.50 | question | 6.06 | 8.23 | 3.89 |
| qwen2.5:7b | floor_0.50 | claim | 4.51 | 5.64 | 3.38 |
| qwen2.5:7b | floor_0.60 | question | 5.15 | 8.25 | 2.05 |
| qwen2.5:7b | floor_0.60 | claim | 3.49 | 5.36 | 1.61 |
| llama3.2:3b | no_floor | question | 3.57 | 4.10 | 3.05 |
| llama3.2:3b | no_floor | claim | 4.07 | 4.69 | 3.46 |
| llama3.2:3b | floor_0.50 | question | 3.56 | 4.13 | 2.99 |
| llama3.2:3b | floor_0.50 | claim | 3.63 | 4.09 | 3.17 |
| llama3.2:3b | floor_0.60 | question | 2.77 | 4.08 | 1.47 |
| llama3.2:3b | floor_0.60 | claim | 2.96 | 4.09 | 1.83 |

## Retrieval check: a judged abstract among the retrieved chunks, question vs claim wording

Retrieval returns the same chunks for the same query text; the wording changes the query, so this checks that the question template did not change what was retrieved. Exact McNemar, Holm over models within a condition.

| Chat model | Condition | Only question retrieved | Only claim retrieved | Paired claims | Δ retrieved (pp, question − claim) | p (exact) | Holm p |
|---|---|---|---|---|---|---|---|
| llama3:latest | no_floor | 2 | 2 | 100 | +0.0 | 1.0000 | 1.0000 |
| qwen2.5:7b | no_floor | 2 | 2 | 100 | +0.0 | 1.0000 | 1.0000 |
| llama3.2:3b | no_floor | 2 | 2 | 100 | +0.0 | 1.0000 | 1.0000 |
| llama3:latest | floor_0.50 | 2 | 2 | 100 | +0.0 | 1.0000 | 1.0000 |
| qwen2.5:7b | floor_0.50 | 2 | 2 | 100 | +0.0 | 1.0000 | 1.0000 |
| llama3.2:3b | floor_0.50 | 2 | 2 | 100 | +0.0 | 1.0000 | 1.0000 |
| llama3:latest | floor_0.60 | 2 | 3 | 100 | -1.0 | 1.0000 | 1.0000 |
| qwen2.5:7b | floor_0.60 | 2 | 3 | 100 | -1.0 | 1.0000 | 1.0000 |
| llama3.2:3b | floor_0.60 | 2 | 3 | 100 | -1.0 | 1.0000 | 1.0000 |

| Chat model | Condition | Wording | Judged abstract retrieved |
|---|---|---|---|
| llama3:latest | no_floor | question | 78/100 = 78% [69%, 85%] |
| llama3:latest | no_floor | claim | 78/100 = 78% [69%, 85%] |
| llama3:latest | floor_0.50 | question | 78/100 = 78% [69%, 85%] |
| llama3:latest | floor_0.50 | claim | 78/100 = 78% [69%, 85%] |
| llama3:latest | floor_0.60 | question | 78/100 = 78% [69%, 85%] |
| llama3:latest | floor_0.60 | claim | 79/100 = 79% [70%, 86%] |
| qwen2.5:7b | no_floor | question | 78/100 = 78% [69%, 85%] |
| qwen2.5:7b | no_floor | claim | 78/100 = 78% [69%, 85%] |
| qwen2.5:7b | floor_0.50 | question | 78/100 = 78% [69%, 85%] |
| qwen2.5:7b | floor_0.50 | claim | 78/100 = 78% [69%, 85%] |
| qwen2.5:7b | floor_0.60 | question | 78/100 = 78% [69%, 85%] |
| qwen2.5:7b | floor_0.60 | claim | 79/100 = 79% [70%, 86%] |
| llama3.2:3b | no_floor | question | 78/100 = 78% [69%, 85%] |
| llama3.2:3b | no_floor | claim | 78/100 = 78% [69%, 85%] |
| llama3.2:3b | floor_0.50 | question | 78/100 = 78% [69%, 85%] |
| llama3.2:3b | floor_0.50 | claim | 78/100 = 78% [69%, 85%] |
| llama3.2:3b | floor_0.60 | question | 78/100 = 78% [69%, 85%] |
| llama3.2:3b | floor_0.60 | claim | 79/100 = 79% [70%, 86%] |

## Gate effect (question wording): floor_0.60 vs no_floor

Refusal: all claims paired by id; 'only floor' = refused with the floor and not without. Correct verdict: labelled claims only; 'only floor' = correct with the floor and not without (a missing verdict is not correct). Exact McNemar, Holm over the models within each outcome.

| Chat model | Outcome | Only floor_0.60 | Only no_floor | Paired claims | Δ (pp, floor − no floor) | p (exact) | Holm p |
|---|---|---|---|---|---|---|---|
| llama3:latest | refusal | 0 | 0 | 100 | +0.0 | 1.0000 | 1.0000 |
| qwen2.5:7b | refusal | 0 | 0 | 100 | +0.0 | 1.0000 | 1.0000 |
| llama3.2:3b | refusal | 0 | 0 | 100 | +0.0 | 1.0000 | 1.0000 |
| llama3:latest | correct verdict | 0 | 0 | 62 | +0.0 | 1.0000 | 1.0000 |
| qwen2.5:7b | correct verdict | 0 | 0 | 62 | +0.0 | 1.0000 | 1.0000 |
| llama3.2:3b | correct verdict | 0 | 0 | 62 | +0.0 | 1.0000 | 1.0000 |
