# End-to-end gate experiment with three chat models

Produced by `paper/analysis/round5/endtoend5.py`. Every number below is computed by that script.

Input files:
- `paper/results/endtoend-llama3-latest.json`
- `paper/results/endtoend-qwen2.5-7b.json`
- `paper/results/round5/endtoend-llama3.2-3b.json`
- `evaluation/endtoend.py (is_refused, run order logic; read, not run)`
- `paper/analysis/round4/number_audit.py, paper/analysis/taskB.py (metric definitions; read, not run)`


100 answerable SciFact test claims and 100 off-topic FiQA questions (same sample, `sample_seed` 13) through the full DocMind answer path (Nomic embeddings, top-3 chunks, cutoff 0.3, temperature 0) under three gate conditions: no floor, the default floor 0.50 and the calibrated floor 0.60. `refused` is the saved flag (`squad.is_refusal` or DocMind's fallback sentence). The FiQA decline rule is the number_audit rule: `refused` or an answer starting with "I could not find". 'Calls avoided' = items for which retrieval returned nothing, so the chat model was never called. Wilson 95% intervals; latency is the per-item wall-clock time of the saved records (`ms`). Paired latency differences use 10,000 bootstrap resamples over items (seed 0, as taskB.py).

## Run design and condition order

| Chat model | Embedding | Temperature | Items (claims + FiQA) | Order seed | Condition run order | Generated | Index seconds | Total seconds |
|---|---|---|---|---|---|---|---|---|
| llama3:latest (8B) | nomic-embed-text:latest | 0.0 | 100 + 100 | none | not recorded in the file (code default without --randomise-order: floor_0.50 -> floor_0.60 -> no_floor) | 2026-11-21 05:30 | 125.3 | 2979 |
| qwen2.5:7b | nomic-embed-text:latest | 0.0 | 100 + 100 | none | not recorded in the file (code default without --randomise-order: floor_0.50 -> floor_0.60 -> no_floor) | 2026-11-21 06:13 | 125.9 | 2601 |
| llama3.2:3b | nomic-embed-text:latest | 0.0 | 100 + 100 | 20261202 | no_floor -> floor_0.60 -> floor_0.50 | 2026-12-02 22:38 | 406.2 | 2576 |

## Model calls avoided (retrieval returned nothing)

| Chat model | Condition | Avoided, all 200 | Avoided, FiQA | Avoided, SciFact claims | Error responses |
|---|---|---|---|---|---|
| llama3:latest (8B) | no_floor | 0/200 | 0/100 | 0/100 | 0 |
| llama3:latest (8B) | floor_0.50 | 3/200 | 3/100 | 0/100 | 0 |
| llama3:latest (8B) | floor_0.60 | 59/200 | 59/100 | 0/100 | 0 |
| qwen2.5:7b | no_floor | 0/200 | 0/100 | 0/100 | 0 |
| qwen2.5:7b | floor_0.50 | 3/200 | 3/100 | 0/100 | 0 |
| qwen2.5:7b | floor_0.60 | 59/200 | 59/100 | 0/100 | 0 |
| llama3.2:3b | no_floor | 0/200 | 0/100 | 0/100 | 0 |
| llama3.2:3b | floor_0.50 | 3/200 | 3/100 | 0/100 | 0 |
| llama3.2:3b | floor_0.60 | 59/200 | 59/100 | 0/100 | 0 |

## Latency per condition (seconds)

| Chat model | Condition | Mean, all 200 | Mean, FiQA | Mean, SciFact | Median, all | 95th percentile, all | Maximum, all |
|---|---|---|---|---|---|---|---|
| llama3:latest (8B) | no_floor | 5.14 | 4.12 | 6.16 | 4.00 | 9.84 | 17.4 |
| llama3:latest (8B) | floor_0.50 | 5.07 | 3.89 | 6.25 | 3.71 | 9.71 | 18.5 |
| llama3:latest (8B) | floor_0.60 | 4.01 | 1.87 | 6.15 | 3.63 | 9.61 | 17.8 |
| qwen2.5:7b | no_floor | 4.34 | 3.50 | 5.17 | 3.56 | 7.42 | 11.7 |
| qwen2.5:7b | floor_0.50 | 4.51 | 3.38 | 5.64 | 3.56 | 8.09 | 17.8 |
| qwen2.5:7b | floor_0.60 | 3.49 | 1.61 | 5.36 | 3.51 | 7.41 | 12.1 |
| llama3.2:3b | no_floor | 4.07 | 3.46 | 4.69 | 3.45 | 6.05 | 25.8 |
| llama3.2:3b | floor_0.50 | 3.63 | 3.17 | 4.09 | 3.36 | 5.56 | 7.1 |
| llama3.2:3b | floor_0.60 | 2.96 | 1.83 | 4.09 | 3.38 | 5.63 | 7.2 |

Paired mean latency difference to the no-floor condition (seconds, items paired by id). The conditions ran in sequence, so differences are confounded by run order (see the order table); llama3.2:3b used a randomised order.

| Chat model | Contrast | FiQA items | SciFact claims | All 200 |
|---|---|---|---|---|
| llama3:latest (8B) | floor_0.50 − no_floor | -0.22 [-0.38, -0.08] | +0.09 [-0.16, +0.44] | -0.07 [-0.22, +0.13] |
| llama3:latest (8B) | floor_0.60 − no_floor | -2.24 [-2.62, -1.86] | -0.01 [-0.15, +0.10] | -1.13 [-1.37, -0.87] |
| qwen2.5:7b | floor_0.50 − no_floor | -0.12 [-0.25, -0.03] | +0.47 [+0.23, +0.81] | +0.17 [+0.03, +0.36] |
| qwen2.5:7b | floor_0.60 − no_floor | -1.89 [-2.18, -1.59] | +0.19 [+0.11, +0.28] | -0.85 [-1.06, -0.64] |
| llama3.2:3b | floor_0.50 − no_floor | -0.29 [-0.44, -0.16] | -0.60 [-1.24, -0.13] | -0.45 [-0.77, -0.19] |
| llama3.2:3b | floor_0.60 − no_floor | -1.63 [-1.90, -1.34] | -0.60 [-1.22, -0.12] | -1.11 [-1.46, -0.82] |

## FiQA declines by the string rules

Refused = the saved flag; Declined = the saved flag or an answer starting with "I could not find" (number_audit rule); gate-empty = retrieval returned nothing; model-refused = refused although chunks were retrieved; Not detected = FiQA answers matching neither rule (examples below).

| Chat model | Condition | Refused (saved flag) | Declined (string rules) | Gate-empty | Model-refused | Not detected |
|---|---|---|---|---|---|---|
| llama3:latest (8B) | no_floor | 94/100 | 100/100 | 0 | 94 | 0 |
| llama3:latest (8B) | floor_0.50 | 93/100 | 100/100 | 3 | 90 | 0 |
| llama3:latest (8B) | floor_0.60 | 98/100 | 100/100 | 59 | 39 | 0 |
| qwen2.5:7b | no_floor | 100/100 | 100/100 | 0 | 100 | 0 |
| qwen2.5:7b | floor_0.50 | 100/100 | 100/100 | 3 | 97 | 0 |
| qwen2.5:7b | floor_0.60 | 100/100 | 100/100 | 59 | 41 | 0 |
| llama3.2:3b | no_floor | 99/100 | 100/100 | 0 | 99 | 0 |
| llama3.2:3b | floor_0.50 | 99/100 | 100/100 | 3 | 96 | 0 |
| llama3.2:3b | floor_0.60 | 98/100 | 100/100 | 59 | 39 | 0 |

## SciFact claims: refusals, retrieval of a judged abstract, answers citing one

Retrieved relevant = a judged (qrels) abstract was among the retrieved chunks; refused-though-retrieved = refused with a judged abstract retrieved; answered = not refused; citing = the answer cites ([n]) a judged abstract; supported = answered and citing.

| Chat model | Condition | Refused | Retrieved relevant | Refused although retrieved | Answered although retrieved | Answered | Answered citing a judged abstract | Supported (of 100) |
|---|---|---|---|---|---|---|---|---|
| llama3:latest (8B) | no_floor | 55/100 = 55% [45%, 64%] | 78/100 = 78% [69%, 85%] | 34 | 44 | 45 | 43/45 | 43/100 = 43% [34%, 53%] |
| llama3:latest (8B) | floor_0.50 | 55/100 = 55% [45%, 64%] | 78/100 = 78% [69%, 85%] | 34 | 44 | 45 | 43/45 | 43/100 = 43% [34%, 53%] |
| llama3:latest (8B) | floor_0.60 | 55/100 = 55% [45%, 64%] | 79/100 = 79% [70%, 86%] | 35 | 44 | 45 | 43/45 | 43/100 = 43% [34%, 53%] |
| qwen2.5:7b | no_floor | 66/100 = 66% [56%, 75%] | 78/100 = 78% [69%, 85%] | 44 | 34 | 34 | 33/34 | 33/100 = 33% [25%, 43%] |
| qwen2.5:7b | floor_0.50 | 67/100 = 67% [57%, 75%] | 78/100 = 78% [69%, 85%] | 45 | 33 | 33 | 31/33 | 31/100 = 31% [23%, 41%] |
| qwen2.5:7b | floor_0.60 | 66/100 = 66% [56%, 75%] | 79/100 = 79% [70%, 86%] | 45 | 34 | 34 | 33/34 | 33/100 = 33% [25%, 43%] |
| llama3.2:3b | no_floor | 64/100 = 64% [54%, 73%] | 78/100 = 78% [69%, 85%] | 43 | 35 | 36 | 31/36 | 31/100 = 31% [23%, 41%] |
| llama3.2:3b | floor_0.50 | 64/100 = 64% [54%, 73%] | 78/100 = 78% [69%, 85%] | 43 | 35 | 36 | 32/36 | 32/100 = 32% [24%, 42%] |
| llama3.2:3b | floor_0.60 | 64/100 = 64% [54%, 73%] | 79/100 = 79% [70%, 86%] | 44 | 35 | 36 | 32/36 | 32/100 = 32% [24%, 42%] |
