# E4: same-session wording experiment (claim vs question), round seven

Produced by `paper/analysis/round7/e4_wordmix.py`. Every number below is computed by that script from saved results.

Rerun from the repository root (Git Bash):

```
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round7/e4_wordmix.py
```

Input files:
- `paper/results/round7/endtoend-llama3-latest-wordmix.json`
- `paper/results/round7/endtoend-qwen2.5-7b-wordmix.json`
- `paper/results/round7/endtoend-llama3.2-3b-wordmix.json`
- `evaluation/endtoend.py (parse_verdict, parse_verdict_v2; imported)`
- `evaluation/stats.py (Wilson, exact McNemar; imported)`


Pre-registered analysis (R7 pre-registration, E4; `.claude/plans/claims.md`). Items: the same 100 SciFact test claims (`sample_seed` 13). Forms: claim (as written), question ("Is it true that <claim>?", the round-six template) and the same question again (copy 2). No floor. One list of the 300 (item, form, copy) calls per model, shuffled with seed 20261204, so both wordings ran interleaved in one session. Chat models llama3:latest, qwen2.5:7b, llama3.2:3b; temperature 0, no chat seed. **Refusal** = the saved `refused` flag. **Primary**: refusal, claim vs question (first copy), paired by claim id, exact two-sided McNemar per model, Holm over the 3 models (family 3). **Secondary** (descriptive): question copy 1 vs copy 2 discordant pairs (run-to-run noise); verdict by rule v2 (correct / labelled and correct / labelled with a verdict) per form; judged abstract among the retrieved chunks per form; rule v1 as sensitivity check. Labelled = gold verdict SUPPORT or CONTRADICT in the SciFact release evidence labels; claims without evidence (or MIXED) are excluded; a refused answer carries no verdict and counts as not correct in correct / labelled. Intervals: Wilson 95%.

## 0. Design and integrity checks

Checks passed for every model (asserted): 300 calls = 100 claims x 3 (form, copy) cells, identical claim ids in all three cells, stored verdicts (v2 and v1) equal the rule applied to the saved answers.

| Chat model | Generated | Order seed | Calls | Claims | Labelled claims (SUPPORT/CONTRADICT) | Without gold verdict | Error responses | Calls with no retrieved chunk | Chat seed |
|---|---|---|---|---|---|---|---|---|---|
| llama3:latest | 2026-12-04 14:58 | 20261204 | 300 | 100 | 62 | 38 | 0 | 0 | none |
| qwen2.5:7b | 2026-12-04 22:08 | 20261204 | 300 | 100 | 62 | 38 | 0 | 0 | none |
| llama3.2:3b | 2026-12-04 22:41 | 20261204 | 300 | 100 | 62 | 38 | 3 | 3 | none |

## 1. Primary: refusals, claim vs question (copy 1)

| Chat model | Claim refused | Question (copy 1) refused | Only claim refused | Only question refused | Paired claims | Δ refusals (question − claim) | p (exact McNemar) | Holm p (3 models) |
|---|---|---|---|---|---|---|---|---|
| llama3:latest | 54/100 = 54.0% [44.3%, 63.4%] | 51/100 = 51.0% [41.3%, 60.6%] | 8 | 5 | 100 | -3 | 0.5811 | 0.5811 |
| qwen2.5:7b | 66/100 = 66.0% [56.3%, 74.5%] | 58/100 = 58.0% [48.2%, 67.2%] | 9 | 1 | 100 | -8 | 0.0215 | 0.0430 |
| llama3.2:3b | 64/100 = 64.0% [54.2%, 72.7%] | 49/100 = 49.0% [39.4%, 58.7%] | 17 | 2 | 100 | -15 | 0.0007 | 0.0022 |

### Pre-registered paper wording that applies

- llama3:latest: does not survive Holm (adjusted p 0.5811): report no detected difference (54/100 claim vs 51/100 question; discordant 8 vs 5).
- qwen2.5:7b: the difference survives Holm (adjusted p 0.0430): the paper says question wording reduced refusals for qwen2.5:7b in the same session (66/100 to 58/100; discordant 9 only-claim vs 1 only-question).
- llama3.2:3b: the difference survives Holm (adjusted p 0.0022): the paper says question wording reduced refusals for llama3.2:3b in the same session (64/100 to 49/100; discordant 17 only-claim vs 2 only-question).

The pre-registered rule also replaces the round-six sentence about the run-date confound by the E4 result, whichever way it falls (both wordings ran interleaved in one session here).

## 1b. Error responses and a sensitivity check (flag raised by the analyst)

Some calls returned the application's error text (answer starting with the warning sign) instead of an answer; the pre-registered `refused` flag counts them as **not refused** and they carry no verdict. They are listed here; the primary table above keeps them exactly as pre-registered.

| Chat model | Claim id | Form | No chunk retrieved | Refused flag | Answer (start) |
|---|---|---|---|---|---|
| llama3.2:3b | 410 | question (copy 2) | True | False | ⚠️ **Error generating response:** Unable to allocate 56.4 MiB for an array with shape (963 |
| llama3.2:3b | 13 | question (copy 1) | True | False | ⚠️ **Error generating response:** Unable to allocate 56.4 MiB for an array with shape (963 |
| llama3.2:3b | 1368 | question (copy 2) | True | False | ⚠️ **Error generating response:** Unable to allocate 56.4 MiB for an array with shape (963 |

Sensitivity (descriptive, not pre-registered): the same paired test after dropping every claim whose claim-form or question-copy-1 call returned an error text.

| Chat model | Paired claims | Claim refused | Question refused | Only claim refused | Only question refused | p (exact) | Holm p (3 models) | Claims dropped |
|---|---|---|---|---|---|---|---|---|
| llama3:latest | 100 | 54/100 | 51/100 | 8 | 5 | 0.5811 | 0.5811 | 0 |
| qwen2.5:7b | 100 | 66/100 | 58/100 | 9 | 1 | 0.0215 | 0.0430 | 0 |
| llama3.2:3b | 99 | 63/99 | 49/99 | 16 | 2 | 0.0013 | 0.0039 | 1 |

## 2. Question copy 1 vs copy 2 (run-to-run noise, descriptive)

| Chat model | Refused copy 1 | Refused copy 2 | Only copy 1 refused | Only copy 2 refused | Paired claims | Identical answer text |
|---|---|---|---|---|---|---|
| llama3:latest | 51 | 51 | 0 | 0 | 100 | 93/100 |
| qwen2.5:7b | 58 | 58 | 0 | 0 | 100 | 84/100 |
| llama3.2:3b | 49 | 49 | 2 | 2 | 100 | 83/100 |

## 3. Verdict accuracy by form, rule v2 (primary)

| Chat model | Form | Labelled claims | No verdict (of labelled) | Correct / labelled | Correct / labelled with verdict |
|---|---|---|---|---|---|
| llama3:latest | claim (copy 1) | 62 | 48 | 12/62 = 19.4% [11.4%, 30.9%] | 12/14 = 85.7% [60.1%, 96.0%] |
| llama3:latest | question (copy 1) | 62 | 20 | 39/62 = 62.9% [50.5%, 73.8%] | 39/42 = 92.9% [81.0%, 97.5%] |
| llama3:latest | question (copy 2) | 62 | 20 | 39/62 = 62.9% [50.5%, 73.8%] | 39/42 = 92.9% [81.0%, 97.5%] |
| qwen2.5:7b | claim (copy 1) | 62 | 32 | 27/62 = 43.5% [31.9%, 55.9%] | 27/30 = 90.0% [74.4%, 96.5%] |
| qwen2.5:7b | question (copy 1) | 62 | 22 | 37/62 = 59.7% [47.3%, 71.0%] | 37/40 = 92.5% [80.1%, 97.4%] |
| qwen2.5:7b | question (copy 2) | 62 | 22 | 37/62 = 59.7% [47.3%, 71.0%] | 37/40 = 92.5% [80.1%, 97.4%] |
| llama3.2:3b | claim (copy 1) | 62 | 59 | 0/62 = 0.0% [0.0%, 5.8%] | 0/3 = 0.0% [0.0%, 56.2%] |
| llama3.2:3b | question (copy 1) | 62 | 31 | 28/62 = 45.2% [33.4%, 57.5%] | 28/31 = 90.3% [75.1%, 96.7%] |
| llama3.2:3b | question (copy 2) | 62 | 30 | 28/62 = 45.2% [33.4%, 57.5%] | 28/32 = 87.5% [71.9%, 95.0%] |

Rule v2 as in round six (`evaluation.endtoend.parse_verdict_v2`), applied to non-refused answers only.

## 4. Judged abstract among the retrieved chunks, by form

| Chat model | Claim | Question (copy 1) | Question (copy 2) | Discordant (only claim / only question) | p (exact, descriptive) |
|---|---|---|---|---|---|
| llama3:latest | 78/100 = 78.0% [68.9%, 85.0%] | 78/100 = 78.0% [68.9%, 85.0%] | 78/100 = 78.0% [68.9%, 85.0%] | 2 / 2 | 1.0000 |
| qwen2.5:7b | 78/100 = 78.0% [68.9%, 85.0%] | 78/100 = 78.0% [68.9%, 85.0%] | 78/100 = 78.0% [68.9%, 85.0%] | 2 / 2 | 1.0000 |
| llama3.2:3b | 78/100 = 78.0% [68.9%, 85.0%] | 78/100 = 78.0% [68.9%, 85.0%] | 77/100 = 77.0% [67.8%, 84.2%] | 2 / 2 | 1.0000 |

## 5. Verdict accuracy by form, rule v1 (sensitivity check)

| Chat model | Form | Labelled claims | No verdict (of labelled) | Correct / labelled | Correct / labelled with verdict |
|---|---|---|---|---|---|
| llama3:latest | claim (copy 1) | 62 | 50 | 12/62 = 19.4% [11.4%, 30.9%] | 12/12 = 100.0% [75.7%, 100.0%] |
| llama3:latest | question (copy 1) | 62 | 25 | 36/62 = 58.1% [45.7%, 69.5%] | 36/37 = 97.3% [86.2%, 99.5%] |
| llama3:latest | question (copy 2) | 62 | 24 | 37/62 = 59.7% [47.3%, 71.0%] | 37/38 = 97.4% [86.5%, 99.5%] |
| qwen2.5:7b | claim (copy 1) | 62 | 34 | 27/62 = 43.5% [31.9%, 55.9%] | 27/28 = 96.4% [82.3%, 99.4%] |
| qwen2.5:7b | question (copy 1) | 62 | 25 | 35/62 = 56.5% [44.1%, 68.1%] | 35/37 = 94.6% [82.3%, 98.5%] |
| qwen2.5:7b | question (copy 2) | 62 | 25 | 35/62 = 56.5% [44.1%, 68.1%] | 35/37 = 94.6% [82.3%, 98.5%] |
| llama3.2:3b | claim (copy 1) | 62 | 62 | 0/62 = 0.0% [0.0%, 5.8%] | n/a |
| llama3.2:3b | question (copy 1) | 62 | 40 | 20/62 = 32.3% [22.0%, 44.6%] | 20/22 = 90.9% [72.2%, 97.5%] |
| llama3.2:3b | question (copy 2) | 62 | 41 | 19/62 = 30.6% [20.6%, 43.0%] | 19/21 = 90.5% [71.1%, 97.3%] |

## 6. Supported answers and latency by form (descriptive)

Supported = answered and cites a judged abstract. Latency = mean seconds per call from the saved `ms`; the three forms ran interleaved in one session, so the comparison within a model is not confounded by run order (heat or other jobs on the laptop may still add noise).

| Chat model | Form | Supported answers | Mean s per call |
|---|---|---|---|
| llama3:latest | claim (copy 1) | 43/100 = 43.0% [33.7%, 52.8%] | 17.61 |
| llama3:latest | question (copy 1) | 45/100 = 45.0% [35.6%, 54.8%] | 18.29 |
| llama3:latest | question (copy 2) | 45/100 = 45.0% [35.6%, 54.8%] | 16.35 |
| qwen2.5:7b | claim (copy 1) | 32/100 = 32.0% [23.7%, 41.7%] | 15.88 |
| qwen2.5:7b | question (copy 1) | 39/100 = 39.0% [30.0%, 48.8%] | 14.71 |
| qwen2.5:7b | question (copy 2) | 39/100 = 39.0% [30.0%, 48.8%] | 19.24 |
| llama3.2:3b | claim (copy 1) | 32/100 = 32.0% [23.7%, 41.7%] | 5.79 |
| llama3.2:3b | question (copy 1) | 40/100 = 40.0% [30.9%, 49.8%] | 5.16 |
| llama3.2:3b | question (copy 2) | 40/100 = 40.0% [30.9%, 49.8%] | 5.77 |
