# SQuAD run-to-run variance

Counts are answerable correct / unanswerable abstention / total correct, with denominators 109 / 91 / 200. The original strict grade uses the saved flags and the paper's adjudication on the nine relabelled questions. For the repeats, those nine were checked against the accepted answers in the CSV using the original adjudication treatment. The repeat responses and original-label grades matched between r1 and r2 for all four models.

| Model | Original | r1 | r2 | Min–max |
|---|---:|---:|---:|---:|
| qwen2.5-3b | 68 / 36 / 104 | 72 / 40 / 112 | 72 / 40 / 112 | 68–72 / 36–40 / 104–112 |
| qwen2.5-7b | 86 / 62 / 148 | 86 / 64 / 150 | 86 / 64 / 150 | 86–86 / 62–64 / 148–150 |
| llama3.2-3b | 94 / 48 / 142 | 92 / 47 / 139 | 92 / 47 / 139 | 92–94 / 47–48 / 139–142 |
| llama3-latest | 97 / 39 / 136 | 97 / 39 / 136 | 97 / 39 / 136 | 97–97 / 39–39 / 136–136 |

Four grades on the relabelled questions changed in each repeat. Qwen 3B gained the Wars of Religion date and lost the IPCC organizations. Qwen 7B gained the adhesive answer. Llama 3.2 3B lost the IPCC organizations.

## Comparisons in Size and family

Each contrast is the first model minus the second, in percentage points. The article bootstrap samples 35 articles with replacement 10,000 times and divides by the sampled item count for the endpoint. Seed 20261125. All available run pairings were checked. The repeat column spans pairings with at least one repeat. Detection means the 95% percentile interval excludes zero.

| Models | Endpoint | Original Δ [95% CI] | Repeat Δ range | Repeat CI endpoint ranges (lower / upper) | Change in claim |
|---|---|---|---|---|---|
| qwen2.5-3b − qwen2.5-1.5b | total | +8.00 [+0.61, +15.98] | +12.00 to +12.00 | +4.55 to +4.55 / +20.54 to +20.54 | None |
| qwen2.5-7b − qwen2.5-3b | total | +22.00 [+13.71, +30.34] | +18.00 to +23.00 | +10.27 to +14.35 / +25.51 to +31.82 | None |
| qwen2.5-7b − qwen2.5-0.5b | total | +43.50 [+36.02, +51.37] | +44.50 to +44.50 | +36.76 to +36.76 / +52.72 to +52.72 | None |
| llama3.2-3b − llama3.2-1b | total | +27.50 [+20.11, +35.57] | +26.00 to +26.00 | +18.50 to +18.50 / +33.88 to +33.88 | None |
| llama3.1-8b − llama3.2-3b | total | +3.00 [-1.58, +7.77] | +4.50 to +4.50 | -0.58 to -0.58 / +9.36 to +9.36 | None |
| llama3.2-3b − qwen2.5-3b | answerable | +23.85 [+14.71, +33.33] | +18.35 to +22.02 | +9.20 to +12.17 / +26.55 to +32.54 | None |
| llama3.2-3b − qwen2.5-3b | abstention | +13.19 [+5.43, +21.25] | +7.69 to +12.09 | +0.00 to +4.40 / +15.85 to +20.00 | 95% CI detection changes |
| llama3.1-8b − qwen2.5-7b | answerable | +11.01 [+3.30, +19.40] | +11.01 to +11.01 | +2.94 to +2.94 / +19.67 to +19.67 | None |
| llama3.1-8b − qwen2.5-7b | abstention | -13.19 [-25.53, -1.32] | -15.38 to -15.38 | -27.63 to -27.63 / -4.17 to -4.17 | None |
| llama3.1-8b − qwen2.5-7b | total | +0.00 [-7.00, +7.04] | -1.00 to -1.00 | -8.11 to -8.11 / +6.13 to +6.13 | Original tie breaks |
| llama3.1-8b − llama3-latest | abstention | +12.09 [+1.96, +21.18] | +12.09 to +12.09 | +1.96 to +1.96 / +21.18 to +21.18 | None |

With both 3B models' repeats, the abstention lead remains positive and the lower 95% confidence limit reaches zero. Qwen 7B gains two correct abstentions on repeat, which moves its total from 148 to 150 against Llama 3.1 8B's 148.

## Citation-only failures in the 3B comparison

These counts use the original answerability labels, as in the paper. A bare source index, citation marker or SQuAD filename counts as a source-only response.

- original — 22 of 39 failures.
- r1 — 18 of 35 failures.
- r2 — 18 of 35 failures.

## Token F1

The paper gives no criterion for classifying models by whether they answer in full sentences. The table reports the reproducible comparison, the mean token F1 on the original 100 answerable questions. Qwen 3B has the lowest mean across the eight models with any combination of the saved runs.

| Model | Original | r1 | r2 |
|---|---:|---:|---:|
| qwen2.5-3b | 0.252748 | 0.239104 | 0.239104 |
| qwen2.5-7b | 0.253435 | 0.254444 | 0.254444 |
| llama3.2-3b | 0.333506 | 0.329833 | 0.329833 |
| llama3-latest | 0.254468 | 0.258438 | 0.258438 |
