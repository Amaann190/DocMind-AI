# SQuAD size-and-family comparisons: Holm-adjusted bootstrap tests under four graders

Produced by `paper/analysis/round5/squad_holm.py`. Every number below is computed by that script.

Input files:
- `paper/results/answers-llama3-latest-full-r1.json`
- `paper/results/answers-llama3-latest-full-r2.json`
- `paper/results/answers-llama3-latest-full.json`
- `paper/results/answers-llama3.1-8b-full.json`
- `paper/results/answers-llama3.2-1b-full.json`
- `paper/results/answers-llama3.2-3b-full-r1.json`
- `paper/results/answers-llama3.2-3b-full-r2.json`
- `paper/results/answers-llama3.2-3b-full.json`
- `paper/results/answers-qwen2.5-0.5b-full.json`
- `paper/results/answers-qwen2.5-1.5b-full.json`
- `paper/results/answers-qwen2.5-3b-full-r1.json`
- `paper/results/answers-qwen2.5-3b-full-r2.json`
- `paper/results/answers-qwen2.5-3b-full.json`
- `paper/results/answers-qwen2.5-7b-full-r1.json`
- `paper/results/answers-qwen2.5-7b-full-r2.json`
- `paper/results/answers-qwen2.5-7b-full.json`
- `paper/results/round5/answers-llama3.1-8b-full-r1.json`
- `paper/results/round5/answers-llama3.1-8b-full-r2.json`
- `paper/results/round5/answers-llama3.2-1b-full-r1.json`
- `paper/results/round5/answers-llama3.2-1b-full-r2.json`
- `paper/results/round5/answers-qwen2.5-0.5b-full-r1.json`
- `paper/results/round5/answers-qwen2.5-0.5b-full-r2.json`
- `paper/results/round5/answers-qwen2.5-1.5b-full-r1.json`
- `paper/results/round5/answers-qwen2.5-1.5b-full-r2.json`
- `paper/squad_adjudication.csv`
- `paper/analysis/round4/squad_runs.py (grading constants, reference loader)`
- `paper/analysis/round4/out/judge_items.jsonl`
- `paper/analysis/round4/out/judge_sol.jsonl`
- `paper/analysis/round4/out/judge_llama.jsonl`
- `paper/analysis/round4/out/judge_rubric.md`
- `paper/analysis/round5/out/judge_items_r5.jsonl`
- `paper/analysis/round5/out/judge_sol_r5.jsonl`
- `paper/analysis/round5/out/judge_llama_r5.jsonl`


Each comparison is the first model minus the second, in percentage points, on 200 questions in 35 articles. The bootstrap resamples the 35 articles 10,000 times (seed 20261125, the same resample matrix as round four) and divides by the resampled item count of the endpoint. CI = 95% percentile interval. Two-sided p = 2 (min(#resamples ≤ 0, #resamples ≥ 0) + 1) / (resamples + 1), capped at 1. Holm adjustment over the family of 11 comparisons (step-down, m = 11); 'Reject' means Holm-adjusted p < 0.05. Every model has three runs (original, r1, r2). 'Mean over runs' scores each question as the share of that model's three runs answering it correctly. The per-run columns compare the models' runs with the same label; each shows the contrast and, in brackets, the Holm-adjusted p within that run's family of 11. Pooling runs with article clustering is not implemented, so the repeats reduce response-sampling noise but not article sampling noise.

## Graders

1. **Strict (primary).** The saved rule flag, with the corrected labels for the nine questions listed in the adjudicated labels file. For those nine questions in a repeat run: the round-four repeat runs (r1, r2 of qwen2.5-3b, qwen2.5-7b, llama3.2-3b, llama3-latest) keep round four's grades; any other repeat run reuses the original run's grade when its response equals the original response, and otherwise takes the GPT judge's binary verdict (CORRECT_ANSWER or CORRECT_ABSTAIN = correct; WRONG_ANSWER, WRONG_ABSTAIN and PARTIAL = incorrect). Responses graded by the GPT verdict in this way: 8.
2. **GPT judge.** Binary verdict from the same labels (original-run responses: round-four labels; others: round-five labels or the round-four label when the response equals the judged original response).
3. **llama3.1:8b judge.** Same rule on the local judge's labels (UNPARSED counts as incorrect). Complete.
4. **Original labels, rule only (sensitivity).** The saved `correct` flag of every item with the original answerability labels (100 answerable / 100 unanswerable); no corrected labels.

## Runs used

| Model | Run | File | Corrected-label responses graded by the GPT verdict |
|---|---|---|---|
| qwen2.5-0.5b | original | paper/results/answers-qwen2.5-0.5b-full.json | - |
| qwen2.5-0.5b | r1 | paper/results/round5/answers-qwen2.5-0.5b-full-r1.json | 1 |
| qwen2.5-0.5b | r2 | paper/results/round5/answers-qwen2.5-0.5b-full-r2.json | 1 |
| qwen2.5-1.5b | original | paper/results/answers-qwen2.5-1.5b-full.json | - |
| qwen2.5-1.5b | r1 | paper/results/round5/answers-qwen2.5-1.5b-full-r1.json | 2 |
| qwen2.5-1.5b | r2 | paper/results/round5/answers-qwen2.5-1.5b-full-r2.json | 2 |
| qwen2.5-3b | original | paper/results/answers-qwen2.5-3b-full.json | - |
| qwen2.5-3b | r1 | paper/results/answers-qwen2.5-3b-full-r1.json | 0 |
| qwen2.5-3b | r2 | paper/results/answers-qwen2.5-3b-full-r2.json | 0 |
| qwen2.5-7b | original | paper/results/answers-qwen2.5-7b-full.json | - |
| qwen2.5-7b | r1 | paper/results/answers-qwen2.5-7b-full-r1.json | 0 |
| qwen2.5-7b | r2 | paper/results/answers-qwen2.5-7b-full-r2.json | 0 |
| llama3.2-1b | original | paper/results/answers-llama3.2-1b-full.json | - |
| llama3.2-1b | r1 | paper/results/round5/answers-llama3.2-1b-full-r1.json | 0 |
| llama3.2-1b | r2 | paper/results/round5/answers-llama3.2-1b-full-r2.json | 0 |
| llama3.2-3b | original | paper/results/answers-llama3.2-3b-full.json | - |
| llama3.2-3b | r1 | paper/results/answers-llama3.2-3b-full-r1.json | 0 |
| llama3.2-3b | r2 | paper/results/answers-llama3.2-3b-full-r2.json | 0 |
| llama3.1-8b | original | paper/results/answers-llama3.1-8b-full.json | - |
| llama3.1-8b | r1 | paper/results/round5/answers-llama3.1-8b-full-r1.json | 1 |
| llama3.1-8b | r2 | paper/results/round5/answers-llama3.1-8b-full-r2.json | 1 |
| llama3-latest | original | paper/results/answers-llama3-latest-full.json | - |
| llama3-latest | r1 | paper/results/answers-llama3-latest-full-r1.json | 0 |
| llama3-latest | r2 | paper/results/answers-llama3-latest-full-r2.json | 0 |

## Run-to-run counts under strict grading

Cells are total / answerable / abstention correct, with denominators 200 / 109 / 91. Range = min–max across the three runs, with the width (max − min) in brackets.

| Model | original | r1 | r2 | Range total / answerable / abstention |
|---|---|---|---|---|
| qwen2.5-0.5b | 61 / 57 / 4 | 54 / 52 / 2 | 54 / 52 / 2 | 54–61 (7) / 52–57 (5) / 2–4 (2) |
| qwen2.5-1.5b | 88 / 88 / 0 | 88 / 88 / 0 | 87 / 87 / 0 | 87–88 (1) / 87–88 (1) / 0–0 (0) |
| qwen2.5-3b | 104 / 68 / 36 | 112 / 72 / 40 | 112 / 72 / 40 | 104–112 (8) / 68–72 (4) / 36–40 (4) |
| qwen2.5-7b | 148 / 86 / 62 | 150 / 86 / 64 | 150 / 86 / 64 | 148–150 (2) / 86–86 (0) / 62–64 (2) |
| llama3.2-1b | 87 / 82 / 5 | 87 / 82 / 5 | 87 / 82 / 5 | 87–87 (0) / 82–82 (0) / 5–5 (0) |
| llama3.2-3b | 142 / 94 / 48 | 139 / 92 / 47 | 139 / 92 / 47 | 139–142 (3) / 92–94 (2) / 47–48 (1) |
| llama3.1-8b | 148 / 98 / 50 | 147 / 97 / 50 | 147 / 97 / 50 | 147–148 (1) / 97–98 (1) / 50–50 (0) |
| llama3-latest | 136 / 97 / 39 | 136 / 97 / 39 | 136 / 97 / 39 | 136–136 (0) / 97–97 (0) / 39–39 (0) |

## Total correct per run under each grader

Cells are original / r1 / r2 (of 200).

| Model | Strict (primary) | GPT judge | llama3.1:8b judge | Original labels, rule only (sensitivity) |
|---|---|---|---|---|
| qwen2.5-0.5b | 61 / 54 / 54 | 63 / 56 / 56 | 93 / 87 / 87 | 57 / 50 / 50 |
| qwen2.5-1.5b | 88 / 88 / 87 | 98 / 94 / 94 | 131 / 130 / 131 | 79 / 80 / 79 |
| qwen2.5-3b | 104 / 112 / 112 | 112 / 118 / 118 | 151 / 156 / 156 | 97 / 105 / 105 |
| qwen2.5-7b | 148 / 150 / 150 | 159 / 159 / 159 | 185 / 187 / 187 | 143 / 143 / 143 |
| llama3.2-1b | 87 / 87 / 87 | 89 / 89 / 89 | 135 / 136 / 136 | 82 / 82 / 82 |
| llama3.2-3b | 142 / 139 / 139 | 144 / 144 / 144 | 166 / 165 / 165 | 135 / 133 / 133 |
| llama3.1-8b | 148 / 147 / 147 | 150 / 153 / 153 | 175 / 175 / 175 | 143 / 142 / 142 |
| llama3-latest | 136 / 136 / 136 | 142 / 142 / 142 | 167 / 167 / 167 | 130 / 130 / 130 |

## Comparisons: Strict (primary)

| Models | Endpoint | Δ original [Holm p] | Δ r1 [Holm p] | Δ r2 [Holm p] | Mean-over-runs Δ [95% CI] | p | Holm p | Reject (mean over runs) |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b − qwen2.5-1.5b | total | +8.00 [0.1390] | +12.00 [0.0098] | +12.50 [0.0084] | +10.83 [+3.95, +18.62] | 0.0024 | 0.0168 | yes |
| qwen2.5-7b − qwen2.5-3b | total | +22.00 [0.0022] | +19.00 [0.0022] | +19.00 [0.0022] | +20.00 [+12.24, +27.63] | 0.0002 | 0.0022 | yes |
| qwen2.5-7b − qwen2.5-0.5b | total | +43.50 [0.0022] | +48.00 [0.0022] | +48.00 [0.0022] | +46.50 [+38.56, +54.70] | 0.0002 | 0.0022 | yes |
| llama3.2-3b − llama3.2-1b | total | +27.50 [0.0022] | +26.00 [0.0022] | +26.00 [0.0022] | +26.50 [+19.12, +34.43] | 0.0002 | 0.0022 | yes |
| llama3.1-8b − llama3.2-3b | total | +3.00 [0.5063] | +4.00 [0.3440] | +4.00 [0.3440] | +3.67 [-1.42, +8.57] | 0.1476 | 0.2952 | no |
| llama3.2-3b − qwen2.5-3b | answerable | +23.85 [0.0022] | +18.35 [0.0032] | +18.35 [0.0032] | +20.18 [+11.49, +28.04] | 0.0002 | 0.0022 | yes |
| llama3.2-3b − qwen2.5-3b | abstention | +13.19 [0.0168] | +7.69 [0.2214] | +7.69 [0.2214] | +9.52 [+2.16, +17.33] | 0.0110 | 0.0520 | no |
| llama3.1-8b − qwen2.5-7b | answerable | +11.01 [0.0420] | +10.09 [0.1260] | +10.09 [0.1260] | +10.40 [+2.38, +18.89] | 0.0104 | 0.0520 | no |
| llama3.1-8b − qwen2.5-7b | abstention | -13.19 [0.1390] | -15.38 [0.0204] | -15.38 [0.0204] | -14.65 [-26.36, -3.94] | 0.0060 | 0.0360 | yes |
| llama3.1-8b − qwen2.5-7b | total | +0.00 [1.0000] | -1.50 [0.7061] | -1.50 [0.7061] | -1.00 [-7.74, +5.87] | 0.7837 | 0.7837 | no |
| llama3.1-8b − llama3-latest | abstention | +12.09 [0.1390] | +12.09 [0.1352] | +12.09 [0.1352] | +12.09 [+1.65, +21.32] | 0.0278 | 0.0834 | no |

Rejections after Holm (of 11): original run 6; r1 6; r2 6; mean over runs 6.

## Comparisons: GPT judge

| Models | Endpoint | Δ original [Holm p] | Δ r1 [Holm p] | Δ r2 [Holm p] | Mean-over-runs Δ [95% CI] | p | Holm p | Reject (mean over runs) |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b − qwen2.5-1.5b | total | +7.00 [0.4420] | +12.00 [0.0070] | +12.00 [0.0070] | +10.33 [+3.47, +17.57] | 0.0018 | 0.0126 | yes |
| qwen2.5-7b − qwen2.5-3b | total | +23.50 [0.0022] | +20.50 [0.0022] | +20.50 [0.0022] | +21.50 [+15.34, +28.04] | 0.0002 | 0.0022 | yes |
| qwen2.5-7b − qwen2.5-0.5b | total | +48.00 [0.0022] | +51.50 [0.0022] | +51.50 [0.0022] | +50.33 [+42.83, +58.10] | 0.0002 | 0.0022 | yes |
| llama3.2-3b − llama3.2-1b | total | +27.50 [0.0022] | +27.50 [0.0022] | +27.50 [0.0022] | +27.50 [+21.12, +34.51] | 0.0002 | 0.0022 | yes |
| llama3.1-8b − llama3.2-3b | total | +3.00 [0.5729] | +4.50 [0.4584] | +4.50 [0.4584] | +4.00 [-1.64, +9.48] | 0.1640 | 0.3280 | no |
| llama3.2-3b − qwen2.5-3b | answerable | +20.18 [0.0032] | +18.35 [0.0022] | +18.35 [0.0022] | +18.96 [+10.53, +27.47] | 0.0002 | 0.0022 | yes |
| llama3.2-3b − qwen2.5-3b | abstention | +10.99 [0.1200] | +6.59 [0.4584] | +6.59 [0.4584] | +8.06 [+0.00, +16.45] | 0.0434 | 0.2170 | no |
| llama3.1-8b − qwen2.5-7b | answerable | +3.67 [0.5729] | +5.50 [0.4488] | +5.50 [0.4488] | +4.89 [-0.87, +11.11] | 0.1070 | 0.3210 | no |
| llama3.1-8b − qwen2.5-7b | abstention | -14.29 [0.0826] | -13.19 [0.1200] | -13.19 [0.1200] | -13.55 [-25.67, -2.80] | 0.0136 | 0.0816 | no |
| llama3.1-8b − qwen2.5-7b | total | -4.50 [0.5729] | -3.00 [0.4584] | -3.00 [0.4584] | -3.50 [-10.03, +2.86] | 0.2916 | 0.3280 | no |
| llama3.1-8b − llama3-latest | abstention | +9.89 [0.4808] | +12.09 [0.3050] | +12.09 [0.3050] | +11.36 [-0.48, +21.98] | 0.0678 | 0.2712 | no |

Rejections after Holm (of 11): original run 4; r1 5; r2 5; mean over runs 5.

## Comparisons: llama3.1:8b judge

| Models | Endpoint | Δ original [Holm p] | Δ r1 [Holm p] | Δ r2 [Holm p] | Mean-over-runs Δ [95% CI] | p | Holm p | Reject (mean over runs) |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b − qwen2.5-1.5b | total | +10.00 [0.0966] | +13.00 [0.0028] | +12.50 [0.0070] | +11.83 [+4.88, +19.38] | 0.0014 | 0.0098 | yes |
| qwen2.5-7b − qwen2.5-3b | total | +17.00 [0.0022] | +15.50 [0.0022] | +15.50 [0.0022] | +16.00 [+11.11, +20.97] | 0.0002 | 0.0022 | yes |
| qwen2.5-7b − qwen2.5-0.5b | total | +46.00 [0.0022] | +50.00 [0.0022] | +50.00 [0.0022] | +48.67 [+41.22, +56.46] | 0.0002 | 0.0022 | yes |
| llama3.2-3b − llama3.2-1b | total | +15.50 [0.0022] | +14.50 [0.0022] | +14.50 [0.0022] | +14.83 [+9.08, +20.90] | 0.0002 | 0.0022 | yes |
| llama3.1-8b − llama3.2-3b | total | +4.50 [0.1916] | +5.00 [0.1338] | +5.00 [0.1338] | +4.83 [+0.18, +9.88] | 0.0428 | 0.0912 | no |
| llama3.2-3b − qwen2.5-3b | answerable | +22.02 [0.0022] | +17.43 [0.0022] | +17.43 [0.0022] | +18.96 [+11.36, +26.97] | 0.0002 | 0.0022 | yes |
| llama3.2-3b − qwen2.5-3b | abstention | -9.89 [0.1832] | -10.99 [0.1338] | -10.99 [0.1338] | -10.62 [-19.68, -1.41] | 0.0228 | 0.0912 | no |
| llama3.1-8b − qwen2.5-7b | answerable | -0.92 [0.7199] | -1.83 [0.2534] | -1.83 [0.2534] | -1.53 [-3.61, +0.00] | 0.2534 | 0.2534 | no |
| llama3.1-8b − qwen2.5-7b | abstention | -9.89 [0.1360] | -10.99 [0.0760] | -10.99 [0.0760] | -10.62 [-20.00, -2.22] | 0.0134 | 0.0670 | no |
| llama3.1-8b − qwen2.5-7b | total | -5.00 [0.0972] | -6.00 [0.0252] | -6.00 [0.0252] | -5.67 [-9.93, -1.77] | 0.0042 | 0.0252 | yes |
| llama3.1-8b − llama3-latest | abstention | +9.89 [0.1832] | +10.99 [0.1208] | +10.99 [0.1208] | +10.62 [+1.65, +19.11] | 0.0252 | 0.0912 | no |

Rejections after Holm (of 11): original run 4; r1 6; r2 6; mean over runs 6.

## Comparisons: Original labels, rule only (sensitivity)

| Models | Endpoint | Δ original [Holm p] | Δ r1 [Holm p] | Δ r2 [Holm p] | Mean-over-runs Δ [95% CI] | p | Holm p | Reject (mean over runs) |
|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b − qwen2.5-1.5b | total | +9.00 [0.0930] | +12.50 [0.0154] | +13.00 [0.0056] | +11.50 [+4.25, +19.47] | 0.0022 | 0.0154 | yes |
| qwen2.5-7b − qwen2.5-3b | total | +23.00 [0.0022] | +19.00 [0.0022] | +19.00 [0.0022] | +20.33 [+12.24, +28.16] | 0.0002 | 0.0022 | yes |
| qwen2.5-7b − qwen2.5-0.5b | total | +43.00 [0.0022] | +46.50 [0.0022] | +46.50 [0.0022] | +45.33 [+37.46, +53.23] | 0.0002 | 0.0022 | yes |
| llama3.2-3b − llama3.2-1b | total | +26.50 [0.0022] | +25.50 [0.0022] | +25.50 [0.0022] | +25.83 [+19.10, +32.98] | 0.0002 | 0.0022 | yes |
| llama3.1-8b − llama3.2-3b | total | +4.00 [0.2080] | +4.50 [0.2336] | +4.50 [0.2336] | +4.33 [-0.66, +9.20] | 0.0876 | 0.1752 | no |
| llama3.2-3b − qwen2.5-3b | answerable | +25.00 [0.0022] | +20.00 [0.0032] | +20.00 [0.0032] | +21.67 [+12.09, +30.26] | 0.0002 | 0.0022 | yes |
| llama3.2-3b − qwen2.5-3b | abstention | +13.00 [0.0112] | +8.00 [0.1614] | +8.00 [0.1614] | +9.67 [+2.46, +17.13] | 0.0086 | 0.0430 | yes |
| llama3.1-8b − qwen2.5-7b | answerable | +12.00 [0.0112] | +12.00 [0.0636] | +12.00 [0.0636] | +12.00 [+4.02, +20.75] | 0.0034 | 0.0204 | yes |
| llama3.1-8b − qwen2.5-7b | abstention | -12.00 [0.1200] | -13.00 [0.0636] | -13.00 [0.0636] | -12.67 [-23.33, -2.69] | 0.0122 | 0.0488 | yes |
| llama3.1-8b − qwen2.5-7b | total | +0.00 [1.0000] | -0.50 [0.9243] | -0.50 [0.9243] | -0.33 [-7.01, +6.25] | 0.9235 | 0.9235 | no |
| llama3.1-8b − llama3-latest | abstention | +12.00 [0.0930] | +12.00 [0.0848] | +12.00 [0.0848] | +12.00 [+2.51, +20.60] | 0.0178 | 0.0534 | no |

Rejections after Holm (of 11): original run 6; r1 5; r2 5; mean over runs 8.

## Summary: comparisons that survive Holm (of 11)

| Grader | Original run | r1 | r2 | Mean over runs |
|---|---|---|---|---|
| Strict (primary) | 6 | 6 | 6 | 6 |
| GPT judge | 4 | 5 | 5 | 5 |
| llama3.1:8b judge | 4 | 6 | 6 | 6 |
| Original labels, rule only (sensitivity) | 6 | 5 | 5 | 8 |

- GPT judge vs strict (mean over runs): lost ['llama3.1-8b − qwen2.5-7b (abstention)']; gained none.
- llama3.1:8b judge vs strict (mean over runs): lost ['llama3.1-8b − qwen2.5-7b (abstention)']; gained ['llama3.1-8b − qwen2.5-7b (total)'].
- Original labels, rule only (sensitivity) vs strict (mean over runs): lost none; gained ['llama3.1-8b − qwen2.5-7b (answerable)', 'llama3.2-3b − qwen2.5-3b (abstention)'].

## Agreement between graders on the repeat items

All 3200 repeat items (8 models × r1, r2 × 200 questions), counting a correct as 1 and everything else as 0. 'Independent' excludes the items whose strict grade is the GPT verdict itself, so the comparison is not circular. Cohen's κ uses each grader's observed correct share for chance agreement.

| Pair | Agreement (all) | κ (all) | Agreement (independent) | κ (independent) |
|---|---|---|---|---|
| strict vs gpt | 95.09% | 0.8991 | 95.08% | 0.8989 |
| strict vs llama | 81.06% | 0.5923 | 81.08% | 0.5926 |
| gpt vs llama | 83.47% | 0.6336 | 83.49% | 0.6339 |
| strict vs rule | 96.38% | 0.9267 | 96.49% | 0.9290 |

Strict vs GPT, independent items (3192): both correct 1785, only strict 36, only GPT 121, both incorrect 1250.
