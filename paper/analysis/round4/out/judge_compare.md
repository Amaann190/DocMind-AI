# Judge comparison: strict grade, sol judge, llama3.1:8b judge

Correct = CORRECT_ANSWER or CORRECT_ABSTAIN; PARTIAL, WRONG_* and UNPARSED count as incorrect. Cells are total /200, answerable /109, abstain /91.

UNPARSED llama labels: 0 of 1600.

## Per-model counts

| Model | strict | sol | llama |
|---|---|---|---|
| qwen2.5-0.5b | 61 / 57 / 4 | 63 / 59 / 4 | 93 / 72 / 21 |
| qwen2.5-1.5b | 88 / 88 / 0 | 98 / 95 / 3 | 131 / 100 / 31 |
| qwen2.5-3b | 104 / 68 / 36 | 112 / 72 / 40 | 151 / 83 / 68 |
| qwen2.5-7b | 148 / 86 / 62 | 159 / 93 / 66 | 185 / 108 / 77 |
| llama3.2-1b | 87 / 82 / 5 | 89 / 77 / 12 | 135 / 91 / 44 |
| llama3.2-3b | 142 / 94 / 48 | 144 / 94 / 50 | 166 / 107 / 59 |
| llama3.1-8b | 148 / 98 / 50 | 150 / 97 / 53 | 175 / 107 / 68 |
| llama3-latest | 136 / 97 / 39 | 142 / 98 / 44 | 167 / 108 / 59 |

## Pairwise agreement (all 1600 items)

| Pair | Agreement % | Cohen's kappa |
|---|---:|---:|
| strict-sol | 94.8 | 0.893 |
| strict-llama | 81.2 | 0.595 |
| sol-llama | 83.5 | 0.634 |

## Self-preference check

| Answer family | Items | llama-sol agreement % | kappa | sol total correct | llama total correct | llama minus sol |
|---|---:|---:|---:|---:|---:|---:|
| llama | 800 | 83.5 | 0.593 | 525 | 643 | +118 |
| qwen | 800 | 83.5 | 0.659 | 432 | 560 | +128 |

## Size and family comparisons under each grader

First model minus second, percentage points, original runs. Article bootstrap: 35 articles, 10,000 resamples, seed 20261125, 95% percentile interval. Detect = interval excludes zero.

| Models | Endpoint | strict Δ [CI] | sol Δ [CI] | llama Δ [CI] | Direction and detection hold under all three |
|---|---|---|---|---|---|
| qwen2.5-3b − qwen2.5-1.5b | total | +8.00 [+0.61, +15.98] | +7.00 [-0.57, +15.27] | +10.00 [+2.42, +18.00] | NO |
| qwen2.5-7b − qwen2.5-3b | total | +22.00 [+13.71, +30.34] | +23.50 [+16.57, +30.73] | +17.00 [+11.50, +22.66] | Yes |
| qwen2.5-7b − qwen2.5-0.5b | total | +43.50 [+36.02, +51.37] | +48.00 [+40.98, +55.38] | +46.00 [+38.42, +53.65] | Yes |
| llama3.2-3b − llama3.2-1b | total | +27.50 [+20.11, +35.57] | +27.50 [+21.05, +34.83] | +15.50 [+9.61, +21.74] | Yes |
| llama3.1-8b − llama3.2-3b | total | +3.00 [-1.58, +7.77] | +3.00 [-2.58, +8.53] | +4.50 [-0.53, +9.84] | Yes |
| llama3.2-3b − qwen2.5-3b | answerable | +23.85 [+14.71, +33.33] | +20.18 [+9.76, +30.77] | +22.02 [+12.93, +32.08] | Yes |
| llama3.2-3b − qwen2.5-3b | abstention | +13.19 [+5.43, +21.25] | +10.99 [+2.30, +20.00] | -9.89 [-19.57, +0.00] | NO |
| llama3.1-8b − qwen2.5-7b | answerable | +11.01 [+3.30, +19.40] | +3.67 [-1.89, +9.57] | -0.92 [-2.78, +0.00] | NO |
| llama3.1-8b − qwen2.5-7b | abstention | -13.19 [-25.53, -1.32] | -14.29 [-26.53, -3.30] | -9.89 [-19.39, -1.30] | Yes |
| llama3.1-8b − qwen2.5-7b | total | +0.00 [-7.00, +7.04] | -4.50 [-10.95, +1.99] | -5.00 [-9.29, -1.04] | NO |
| llama3.1-8b − llama3-latest | abstention | +12.09 [+1.96, +21.18] | +9.89 [-2.22, +20.48] | +9.89 [+1.04, +18.60] | NO |
