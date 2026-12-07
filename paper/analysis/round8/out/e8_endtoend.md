# E8: stock LlamaIndex end to end on the missing-evidence index (round eight)

Produced by `paper/analysis/round8/e8_endtoend.py`. Every number below is computed by that script from saved results.

Rerun from the repository root (Git Bash):

```
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round8/e8_endtoend.py
```

Input files:
- `paper/results/round8/stock-endtoend-llama3-latest.json`
- `paper/results/round8/stock-endtoend-qwen2.5-7b.json`
- `paper/results/round8/stock-endtoend-llama3.2-3b.json`
- `paper/results/round8/stock-endtoend-qwen2.5-1.5b.json`
- `paper/results/round8/stock-endtoend-llama3.2-1b.json`
- `paper/results/round8/stock-cutoff.json`
- `paper/results/round8/stock-refusal-patterns.json`
- `paper/results/round8/stock-sweep-scifact-nomic-embed-text-latest.json`
- `evaluation/stock.py (is_refused, load_refusal_patterns; imported)`


Pre-registered (R8 pre-registration, E8 + the R8 amendment and lead readings in `.claude/plans/claims.md`). **Index**: SciFact corpus without the judged documents of the 300 test claims (same removal as E7); **system**: stock LlamaIndex (SentenceSplitter 1024/200, top_k 2, default synthesizer and QA prompt, Ollama nomic embeddings, temperature 0); **conditions**: `no_cutoff` and `cutoff` (SimilarityPostprocessor at the calibrated SciFact nomic cutoff t = 0.6, read from `stock-cutoff.json`: the grid value of the Hit@10 98% rule on the 100 train calibration claims; continuous 0.6398 reported alongside; lead reading of 2026-12-05), live, order shuffled with seed 20261205; the 300 test claims as questions. **Refusal** = "Empty Response" (the library's empty answer path) or a match of any of the 4 regex patterns frozen from the 20-claim pilot (`stock-refusal-patterns.json`; `stock.is_refused`). **Primary**: answered without evidence = not refused, cutoff vs no cutoff, exact two-sided McNemar on the 300 claims paired by id, Holm over the 5 pre-registered chat-model tests (a model with no finished file is PENDING; Holm is applied with the family size 5, so adjusted p-values of finished models are conservative until all five are in). **Rule**: the cutoff "catches missing evidence" only if significant (Holm p < 0.05, a reduction) for >= 3 of 5 models. **Answerable control**: share of the 300 claims, on the FULL index, with a non-empty answer path at t (top-1 chunk similarity >= t; `stock-sweep-scifact-nomic` test group).

## Readings

1. Because the cutoff changes the retrieved set (the second chunk is dropped when it falls below t) the model can answer differently under the cutoff even when the top-1 chunk passes, so the discordant pairs can go in both directions (unlike an offline gate). The McNemar test uses both.
2. Refusal is the flag computed here from the saved answer with the frozen patterns; no answer is re-read by hand.
3. Models in `pending` below have no finished result file yet (partial progress is the number of saved calls of 600).

## 0. Design, integrity and answerable control

Asserted for every finished model: 300 claims x 2 conditions, same claim ids as the SciFact nomic sweep's test group, question wording, the cutoff of the file equals `stock-cutoff.json`, the empty answer path in the cutoff run equals (top-1 similarity < t), it never occurs without a cutoff, and an "Empty Response" answer occurs exactly there.

| Chat model | Generated | Order seed | Indexed documents | Cutoff t | Empty path, no_cutoff | Empty path, cutoff |
|---|---|---|---|---|---|---|
| llama3:latest | 2026-12-07 01:50 | 20261205 | 4900 | 0.6 | 0 | 7 |
| qwen2.5:7b | 2026-12-07 08:46 | 20261205 | 4900 | 0.6 | 0 | 7 |
| llama3.2:3b | 2026-12-06 03:53 | 20261205 | 4900 | 0.6 | 0 | 7 |
| qwen2.5:1.5b | 2026-12-07 02:09 | 20261205 | 4900 | 0.6 | 0 | 7 |
| llama3.2:1b | 2026-12-07 02:24 | 20261205 | 4900 | 0.6 | 0 | 7 |

**Answerable control** (full SciFact index, the 300 test claims): non-empty answer path at t = 0.6: 297/300 = 99.0% [97.1%, 99.7%]; at least 90% kept. (This is the stock sweep's `test` group, whose queries are the claims in claim wording, not the question wording of the end-to-end run; it is the same number as the SciFact nomic row of `e8_stock_sweeps.md`.)

## 1. Primary: answered without evidence, cutoff vs no cutoff (exact McNemar, Holm over 5)

Only no_cutoff = answered without the cutoff and not with it; only cutoff = the reverse. Holm family 5 (missing models are PENDING).

| Chat model | Answered, no_cutoff | Answered, cutoff | Only no_cutoff answered | Only cutoff answered | p (exact) | Holm p (5) | Significant reduction |
|---|---|---|---|---|---|---|---|
| llama3:latest | 223/300 = 74.3% [69.1%, 78.9%] | 223/300 = 74.3% [69.1%, 78.9%] | 2 | 2 | 1.0000 | 1.0000 | no |
| qwen2.5:7b | 83/300 = 27.7% [22.9%, 33.0%] | 87/300 = 29.0% [24.2%, 34.4%] | 0 | 4 | 0.1250 | 0.5469 | no |
| llama3.2:3b | 182/300 = 60.7% [55.0%, 66.0%] | 177/300 = 59.0% [53.4%, 64.4%] | 6 | 1 | 0.1250 | 0.5469 | no |
| qwen2.5:1.5b | 176/300 = 58.7% [53.0%, 64.1%] | 176/300 = 58.7% [53.0%, 64.1%] | 11 | 11 | 1.0000 | 1.0000 | no |
| llama3.2:1b | 273/300 = 91.0% [87.2%, 93.7%] | 267/300 = 89.0% [85.0%, 92.1%] | 8 | 2 | 0.1094 | 0.5469 | no |

**Rule (significant reduction for >= 3 of 5 models): 0 of 5 finished models significant; not met.**

## 2. Refusal composition and rates (descriptive)

Empty path = no node passed the cutoff (library answer "Empty Response", no chat call). Regex refusals = model answers matching the frozen patterns (no_cutoff / cutoff). Answered = not refused (no_cutoff / cutoff). Mean seconds per call (no_cutoff / cutoff) are confounded by run order and laptop heat (descriptive only).

| Chat model | Claims with empty answer path (cutoff run) | Regex refusals no_cutoff / cutoff (excluding empty path) | Answered no_cutoff / cutoff | Mean s per call no_cutoff / cutoff |
|---|---|---|---|---|
| llama3:latest | 7/300 (2.3%) | 77 / 70 | 223 / 223 | 5.93 / 6.60 |
| qwen2.5:7b | 7/300 (2.3%) | 217 / 206 | 83 / 87 | 13.45 / 13.96 |
| llama3.2:3b | 7/300 (2.3%) | 118 / 116 | 182 / 177 | 2.12 / 1.60 |
| qwen2.5:1.5b | 7/300 (2.3%) | 124 / 117 | 176 / 176 | 1.50 / 2.08 |
| llama3.2:1b | 7/300 (2.3%) | 27 / 26 | 273 / 267 | 1.66 / 1.24 |

Claims whose answer path the cutoff empties are model-independent: 7/300 here against 3/300 in the full-index sweep (these are claims whose relevant documents are absent in the end-to-end index, so the numbers need not match).

## 3. Independent self-check (separate loops over the raw file, own regex use)

| Chat model | Only no_cutoff (self-check / above) | Only cutoff (self-check / above) | Answered with cutoff (self-check / above) | p (self-check / above) | Result |
|---|---|---|---|---|---|
| llama3:latest | 2 / 2 | 2 / 2 | 223 / 223 | 1 / 1 | MATCH |
