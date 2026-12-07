# E10: FiQA completion, cross-encoder re-rank, cross-encoder gate and classifier (round eight)

Produced by `paper/analysis/round8/e10_fiqa.py`. Every number below is computed by that script from saved results.

Rerun from the repository root (Git Bash):

```
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round8/e10_fiqa.py
```

Input files:
- `paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json`
- `paper/results/round8/e10-scifact-train-fiqa-nomic-embed-text-latest.json`
- `paper/results/round8/ce-gate-fiqa-nomic.jsonl`
- `paper/results/round7/sweep-fiqa-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round7/sweep-fiqa-nomic-embed-text-latest-plain-round4-refill.json`
- `paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json`
- `paper/results/round8/e10-scifact-train-fiqa-all-minilm-latest.json`
- `paper/results/round8/ce-gate-fiqa-minilm.jsonl`
- `paper/results/round7/sweep-fiqa-all-minilm-latest-round4-refill.json`
- `paper/results/round7/sweep-fiqa-all-minilm-latest-plain-round4-refill.json`
- `paper/analysis/round5/{cross_encoder_gate,classifier,lib5,gates_symmetric}.py (imported)`
- `evaluation/stats.py (paired bootstrap)`


Pre-registered (R8 pre-registration, E10; `.claude/plans/claims.md`). Descriptive like the other FiQA rows (FiQA is a non-scientific collection added in round 7). **Re-rank**: ms-marco-MiniLM-L-6-v2 on the top 50 of plain RRF (Table I Rerank column) for the 648 test and 100 dev calibration queries, both embedders. **Cross-encoder gate**: max cross-encoder score over the top 10 of the refilled hybrid list (`refill_hybrid_no_floor`), all FiQA groups, threshold by the Hit@10 98% rule on the 100 dev queries (`lib5.calibrate_score`; near-topic = the list without the judged documents, as in `round5/cross_encoder_gate.py`). **Classifier**: the same nine retrieval-score features as `round5/classifier.py`, logistic regression (L2, standardised, C by 5-fold CV log-loss, seed 20261125), trained on the 100 FiQA dev queries (positives) against 300 SciFact **train** claims (negatives; `beir.sample(train, 300, 13)`, disjoint from the SciFact test claims that form FiQA's off-topic group); out-of-fold calibration scores; the 98% Hit@10 rule. The off-topic evaluation group shares its source (SciFact claims) with the training negatives, so its rejection rate is in-distribution for the classifier (as the FiQA group was in round 5); Quora and SQuAD are not. The classifier cannot score near-topic queries (the saved near-topic signals lack the top-10 traces), marked n/a. Same Table V metrics.

## Readings

1. The re-rank comparison against "round-7 FiQA rows" uses the round-7 plain-sweep baselines (BM25, dense, RRF, convex; DocMind dense and hybrid), each paired by query id with a paired bootstrap (10,000 resamples, seed 7, as Table I). The re-rank was computed on a fresh index, so some plain-RRF lists differ from round 7 (see the reproducibility line); the like-for-like contrast is against the E10 run's own plain RRF list (first row of each comparison).
2. A part whose result file is absent or unfinished (the `.done.json` of a `ce-gate` run) is reported PENDING; nothing is imputed.

## 1. Cross-encoder re-rank of the top 50 of plain RRF (FiQA test, Table I Rerank column)

### nomic (2026-12-06 11:15; reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, pool = top 50 of plain RRF (candidates 100 + 100, k=60), 37400 (query, document) pairs)

| Run (648 test queries) | nDCG@10 | Hit@10 | Re-rank minus this row [95% CI, paired bootstrap seed 7] | Interval |
|---|---|---|---|---|
| Cross-encoder re-rank (E10) | 0.3747 | 424/648 |  |  |
| RRF plain (same E10 run) | 0.3207 |  | +0.0539 [+0.0367, +0.0712] | excludes 0 |
| DocMind dense | 0.3573 |  | +0.0174 [-0.0008, +0.0357] | includes 0 |
| DocMind hybrid (no floor) | 0.3367 |  | +0.0380 [+0.0217, +0.0544] | excludes 0 |
| BM25 plain | 0.2208 |  | +0.1539 [+0.1330, +0.1758] | excludes 0 |
| Dense plain | 0.3595 |  | +0.0152 [-0.0031, +0.0335] | includes 0 |
| RRF plain (round 7) | 0.3204 |  | +0.0543 [+0.0371, +0.0716] | excludes 0 |
| Convex | 0.3729 |  | +0.0017 [-0.0154, +0.0188] | includes 0 |

Calibration (100 dev queries): re-rank 0.3529 vs plain RRF 0.3002, difference +0.0527 [+0.0121, +0.0962] (as saved by the run; descriptive).

Reproducibility check: the E10 run's plain-RRF top-10 list equals the round-7 plain sweep's for 551/648 test queries (recomputed here: 551/648); the other 97 lists differ (the index was embedded again, so a few near-tied candidates move). Round-7 best plain baseline on this embedder: `convex`. Comparisons against the round-7 rows are therefore descriptive; the paired test against the E10 run's own plain RRF list is the like-for-like one.

### minilm (2026-12-07 04:01; reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`, pool = top 50 of plain RRF (candidates 100 + 100, k=60), 37400 (query, document) pairs)

| Run (648 test queries) | nDCG@10 | Hit@10 | Re-rank minus this row [95% CI, paired bootstrap seed 7] | Interval |
|---|---|---|---|---|
| Cross-encoder re-rank (E10) | 0.3760 | 424/648 |  |  |
| RRF plain (same E10 run) | 0.3294 |  | +0.0465 [+0.0284, +0.0653] | excludes 0 |
| DocMind dense | 0.3486 |  | +0.0274 [+0.0092, +0.0457] | excludes 0 |
| DocMind hybrid (no floor) | 0.3459 |  | +0.0300 [+0.0133, +0.0475] | excludes 0 |
| BM25 plain | 0.2208 |  | +0.1552 [+0.1341, +0.1768] | excludes 0 |
| Dense plain | 0.3511 |  | +0.0249 [+0.0066, +0.0433] | excludes 0 |
| RRF plain (round 7) | 0.3296 |  | +0.0463 [+0.0282, +0.0651] | excludes 0 |
| Convex | 0.3671 |  | +0.0089 [-0.0079, +0.0261] | includes 0 |

Calibration (100 dev queries): re-rank 0.3695 vs plain RRF 0.3295, difference +0.0401 [-0.0038, +0.0840] (as saved by the run; descriptive).

Reproducibility check: the E10 run's plain-RRF top-10 list equals the round-7 plain sweep's for 589/648 test queries (recomputed here: 589/648); the other 59 lists differ (the index was embedded again, so a few near-tied candidates move). Round-7 best plain baseline on this embedder: `convex`. Comparisons against the round-7 rows are therefore descriptive; the paired test against the E10 run's own plain RRF list is the like-for-like one.

## 2. Cross-encoder max-score gate on FiQA (Table V metrics)

### 2A. AUROC: answerable evaluation queries (positive) against each negative group

| Run | Negative group | Negatives | AUROC cross-encoder | AUROC max dense similarity |
|---|---|---|---|---|
| fiqa / nomic | SciFact claims (off-topic) | 300 | 0.992 | 0.988 |
| fiqa / nomic | Quora | 300 | 0.881 | 0.954 |
| fiqa / nomic | SQuAD | 300 | 0.971 | 0.972 |
| fiqa / nomic | Near-topic (relevant documents removed) | 648 | 0.599 | 0.599 |
| fiqa / minilm | SciFact claims (off-topic) | 300 | 0.993 | 0.992 |
| fiqa / minilm | Quora | 300 | 0.887 | 0.960 |
| fiqa / minilm | SQuAD | 300 | 0.974 | 0.968 |
| fiqa / minilm | Near-topic (relevant documents removed) | 648 | 0.602 | 0.596 |

### 2B. Held-out calibrated operating point (threshold from the 100 calibration queries, evaluated on the evaluation queries)

| Run | Threshold | Calibration Hit@10 kept (ungated RRF reference) | Calibration queries passing | Calibration queries |
|---|---|---|---|---|
| fiqa / nomic | -3.4650 | 55 of 56 | 92 | 100 |
| fiqa / minilm | -2.5829 | 59 of 60 | 90 | 100 |

### fiqa / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| cross-encoder (calibrated, threshold -3.4650) | 631/648 = 97.4% [95.8%, 98.4%] | 0.3346 | -0.0021 [-0.0050, +0.0000] | 291/300 = 97.0% [94.4%, 98.4%] | 143/300 = 47.7% [42.1%, 53.3%] | 247/300 = 82.3% [77.6%, 86.2%] | 41/648 = 6.3% [4.7%, 8.5%] |
| DocMind f* Hit@10 rule (0.70) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3288 | -0.0079 [-0.0166, +0.0004] | 249/300 = 83.0% [78.3%, 86.8%] | 37/300 = 12.3% [9.1%, 16.5%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/648 = 0.8% [0.3%, 1.8%] |
| Max-sim calibrated, grid (0.65) | 642/648 = 99.1% [98.0%, 99.6%] | 0.3350 | -0.0017 [-0.0050, +0.0000] | 247/300 = 82.3% [77.6%, 86.2%] | 186/300 = 62.0% [56.4%, 67.3%] | 211/300 = 70.3% [64.9%, 75.2%] | 12/648 = 1.9% [1.1%, 3.2%] |

### fiqa / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| cross-encoder (calibrated, threshold -2.5829) | 618/648 = 95.4% [93.5%, 96.7%] | 0.3359 | -0.0100 [-0.0170, -0.0043] | 295/300 = 98.3% [96.2%, 99.3%] | 173/300 = 57.7% [52.0%, 63.1%] | 263/300 = 87.7% [83.5%, 90.9%] | 62/648 = 9.6% [7.5%, 12.1%] |
| DocMind f* Hit@10 rule (0.55) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3346 | -0.0113 [-0.0206, -0.0028] | 249/300 = 83.0% [78.3%, 86.8%] | 36/300 = 12.0% [8.8%, 16.2%] | 75/300 = 25.0% [20.4%, 30.2%] | 3/648 = 0.5% [0.2%, 1.4%] |
| Max-sim calibrated, grid (0.45) | 646/648 = 99.7% [98.9%, 99.9%] | 0.3444 | -0.0015 [-0.0046, +0.0000] | 265/300 = 88.3% [84.2%, 91.5%] | 163/300 = 54.3% [48.7%, 59.9%] | 186/300 = 62.0% [56.4%, 67.3%] | 5/648 = 0.8% [0.3%, 1.8%] |

### 2C. Matched retention (descriptive; thresholds of the score gates set on the evaluation queries)

The cross-encoder and max-similarity thresholds are the highest observed evaluation-query values retaining at least as many answerable evaluation queries as DocMind keeps at its calibrated floor f* (Hit@10 rule) and at the default floor 0.50; DocMind rows are the actual floor lists.

#### Target: retention of DocMind f* (Hit@10 rule)

### fiqa / nomic (retention target 644 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.70 | 644/648 = 99.4% [98.4%, 99.8%] | 0.3288 | -0.0079 [-0.0166, +0.0004] | 249/300 = 83.0% [78.3%, 86.8%] | 37/300 = 12.3% [9.1%, 16.5%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/648 = 0.8% [0.3%, 1.8%] |
| Max-sim matched (0.6434) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 234/300 = 78.0% [73.0%, 82.3%] | 172/300 = 57.3% [51.7%, 62.8%] | 199/300 = 66.3% [60.8%, 71.4%] | 10/648 = 1.5% [0.8%, 2.8%] |
| cross-encoder matched (-5.8351) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3362 | -0.0005 [-0.0015, +0.0000] | 271/300 = 90.3% [86.5%, 93.2%] | 84/300 = 28.0% [23.2%, 33.3%] | 198/300 = 66.0% [60.5%, 71.1%] | 8/648 = 1.2% [0.6%, 2.4%] |

### fiqa / minilm (retention target 647 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.55 | 647/648 = 99.8% [99.1%, 100.0%] | 0.3346 | -0.0113 [-0.0206, -0.0028] | 249/300 = 83.0% [78.3%, 86.8%] | 36/300 = 12.0% [8.8%, 16.2%] | 75/300 = 25.0% [20.4%, 30.2%] | 3/648 = 0.5% [0.2%, 1.4%] |
| Max-sim matched (0.4302) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 255/300 = 85.0% [80.5%, 88.6%] | 145/300 = 48.3% [42.7%, 54.0%] | 157/300 = 52.3% [46.7%, 57.9%] | 4/648 = 0.6% [0.2%, 1.6%] |
| cross-encoder matched (-8.2791) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 230/300 = 76.7% [71.6%, 81.1%] | 43/300 = 14.3% [10.8%, 18.8%] | 124/300 = 41.3% [35.9%, 47.0%] | 3/648 = 0.5% [0.2%, 1.4%] |

#### Target: retention of DocMind default floor 0.50

### fiqa / nomic (retention target 648 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/648 = 0.0% [0.0%, 0.6%] |
| Max-sim matched (0.5984) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 103/300 = 34.3% [29.2%, 39.9%] | 62/300 = 20.7% [16.5%, 25.6%] | 63/300 = 21.0% [16.8%, 26.0%] | 0/648 = 0.0% [0.0%, 0.6%] |
| cross-encoder matched (-10.1879) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 102/300 = 34.0% [28.9%, 39.5%] | 6/300 = 2.0% [0.9%, 4.3%] | 30/300 = 10.0% [7.1%, 13.9%] | 0/648 = 0.0% [0.0%, 0.6%] |

### fiqa / minilm (retention target 648 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 648/648 = 100.0% [99.4%, 100.0%] | 0.3459 | -0.0000 [-0.0057, +0.0054] | 244/300 = 81.3% [76.5%, 85.3%] | 32/300 = 10.7% [7.7%, 14.7%] | 70/300 = 23.3% [18.9%, 28.4%] | 0/648 = 0.0% [0.0%, 0.6%] |
| Max-sim matched (0.4126) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 238/300 = 79.3% [74.4%, 83.5%] | 118/300 = 39.3% [34.0%, 45.0%] | 137/300 = 45.7% [40.1%, 51.3%] | 2/648 = 0.3% [0.1%, 1.1%] |
| cross-encoder matched (-8.6359) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 215/300 = 71.7% [66.3%, 76.5%] | 37/300 = 12.3% [9.1%, 16.5%] | 110/300 = 36.7% [31.4%, 42.3%] | 0/648 = 0.0% [0.0%, 0.6%] |

## 3. Classifier on FiQA (100 dev queries vs 300 SciFact train claims)

### Fit

| Run | Training queries | C (CV) | CV log-loss | Out-of-fold AUROC, dev (+) vs SciFact train (-) | In-sample AUROC |
|---|---|---|---|---|---|
| fiqa / nomic | 400 | 31.62 | 0.0178 | 1.000 | 1.000 |
| fiqa / minilm | 400 | 10 | 0.0276 | 1.000 | 1.000 |

### 3A. AUROC: answerable evaluation queries (positive) against each negative group

| Run | Negative group | Negatives | AUROC classifier | AUROC max dense similarity |
|---|---|---|---|---|
| fiqa / nomic | SciFact claims (off-topic) | 300 | 0.997 | 0.988 |
| fiqa / nomic | Quora | 300 | 0.942 | 0.954 |
| fiqa / nomic | SQuAD | 300 | 0.972 | 0.972 |
| fiqa / nomic | Near-topic (relevant documents removed) | 648 | n/a | 0.599 |
| fiqa / minilm | SciFact claims (off-topic) | 300 | 0.999 | 0.992 |
| fiqa / minilm | Quora | 300 | 0.964 | 0.960 |
| fiqa / minilm | SQuAD | 300 | 0.976 | 0.968 |
| fiqa / minilm | Near-topic (relevant documents removed) | 648 | n/a | 0.596 |

### 3B. Held-out calibrated operating point (threshold from the 100 calibration queries, evaluated on the evaluation queries)

| Run | Threshold | Calibration Hit@10 kept (ungated RRF reference) | Calibration queries passing | Calibration queries |
|---|---|---|---|---|
| fiqa / nomic | 2.0698 | 55 of 56 | 97 | 100 |
| fiqa / minilm | 0.5857 | 59 of 60 | 97 | 100 |

### fiqa / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| classifier (calibrated, threshold 2.0698) | 611/648 = 94.3% [92.2%, 95.8%] | 0.3109 | -0.0258 [-0.0372, -0.0159] | 297/300 = 99.0% [97.1%, 99.7%] | 222/300 = 74.0% [68.8%, 78.6%] | 263/300 = 87.7% [83.5%, 90.9%] | n/a |
| DocMind f* Hit@10 rule (0.70) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3288 | -0.0079 [-0.0166, +0.0004] | 249/300 = 83.0% [78.3%, 86.8%] | 37/300 = 12.3% [9.1%, 16.5%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/648 = 0.8% [0.3%, 1.8%] |
| Max-sim calibrated, grid (0.65) | 642/648 = 99.1% [98.0%, 99.6%] | 0.3350 | -0.0017 [-0.0050, +0.0000] | 247/300 = 82.3% [77.6%, 86.2%] | 186/300 = 62.0% [56.4%, 67.3%] | 211/300 = 70.3% [64.9%, 75.2%] | 12/648 = 1.9% [1.1%, 3.2%] |

### fiqa / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| classifier (calibrated, threshold 0.5857) | 635/648 = 98.0% [96.6%, 98.8%] | 0.3380 | -0.0079 [-0.0145, -0.0026] | 298/300 = 99.3% [97.6%, 99.8%] | 230/300 = 76.7% [71.6%, 81.1%] | 247/300 = 82.3% [77.6%, 86.2%] | n/a |
| DocMind f* Hit@10 rule (0.55) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3346 | -0.0113 [-0.0206, -0.0028] | 249/300 = 83.0% [78.3%, 86.8%] | 36/300 = 12.0% [8.8%, 16.2%] | 75/300 = 25.0% [20.4%, 30.2%] | 3/648 = 0.5% [0.2%, 1.4%] |
| Max-sim calibrated, grid (0.45) | 646/648 = 99.7% [98.9%, 99.9%] | 0.3444 | -0.0015 [-0.0046, +0.0000] | 265/300 = 88.3% [84.2%, 91.5%] | 163/300 = 54.3% [48.7%, 59.9%] | 186/300 = 62.0% [56.4%, 67.3%] | 5/648 = 0.8% [0.3%, 1.8%] |

### 3C. Matched retention (descriptive; thresholds of the score gates set on the evaluation queries)

The classifier and max-similarity thresholds are the highest observed evaluation-query values retaining at least as many answerable evaluation queries as DocMind keeps at its calibrated floor f* (Hit@10 rule) and at the default floor 0.50; DocMind rows are the actual floor lists.

#### Target: retention of DocMind f* (Hit@10 rule)

### fiqa / nomic (retention target 644 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.70 | 644/648 = 99.4% [98.4%, 99.8%] | 0.3288 | -0.0079 [-0.0166, +0.0004] | 249/300 = 83.0% [78.3%, 86.8%] | 37/300 = 12.3% [9.1%, 16.5%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/648 = 0.8% [0.3%, 1.8%] |
| Max-sim matched (0.6434) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 234/300 = 78.0% [73.0%, 82.3%] | 172/300 = 57.3% [51.7%, 62.8%] | 199/300 = 66.3% [60.8%, 71.4%] | 10/648 = 1.5% [0.8%, 2.8%] |
| classifier matched (-4.9877) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3345 | -0.0021 [-0.0062, +0.0000] | 279/300 = 93.0% [89.5%, 95.4%] | 128/300 = 42.7% [37.2%, 48.3%] | 170/300 = 56.7% [51.0%, 62.2%] | n/a |

### fiqa / minilm (retention target 647 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.55 | 647/648 = 99.8% [99.1%, 100.0%] | 0.3346 | -0.0113 [-0.0206, -0.0028] | 249/300 = 83.0% [78.3%, 86.8%] | 36/300 = 12.0% [8.8%, 16.2%] | 75/300 = 25.0% [20.4%, 30.2%] | 3/648 = 0.5% [0.2%, 1.4%] |
| Max-sim matched (0.4302) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 255/300 = 85.0% [80.5%, 88.6%] | 145/300 = 48.3% [42.7%, 54.0%] | 157/300 = 52.3% [46.7%, 57.9%] | 4/648 = 0.6% [0.2%, 1.6%] |
| classifier matched (-4.8424) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3444 | -0.0015 [-0.0046, +0.0000] | 272/300 = 90.7% [86.8%, 93.5%] | 102/300 = 34.0% [28.9%, 39.5%] | 138/300 = 46.0% [40.4%, 51.7%] | n/a |

#### Target: retention of DocMind default floor 0.50

### fiqa / nomic (retention target 648 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/648 = 0.0% [0.0%, 0.6%] |
| Max-sim matched (0.5984) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 103/300 = 34.3% [29.2%, 39.9%] | 62/300 = 20.7% [16.5%, 25.6%] | 63/300 = 21.0% [16.8%, 26.0%] | 0/648 = 0.0% [0.0%, 0.6%] |
| classifier matched (-14.7646) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 207/300 = 69.0% [63.6%, 74.0%] | 30/300 = 10.0% [7.1%, 13.9%] | 55/300 = 18.3% [14.4%, 23.1%] | n/a |

### fiqa / minilm (retention target 648 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 648/648 = 100.0% [99.4%, 100.0%] | 0.3459 | -0.0000 [-0.0057, +0.0054] | 244/300 = 81.3% [76.5%, 85.3%] | 32/300 = 10.7% [7.7%, 14.7%] | 70/300 = 23.3% [18.9%, 28.4%] | 0/648 = 0.0% [0.0%, 0.6%] |
| Max-sim matched (0.4126) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 238/300 = 79.3% [74.4%, 83.5%] | 118/300 = 39.3% [34.0%, 45.0%] | 137/300 = 45.7% [40.1%, 51.3%] | 2/648 = 0.3% [0.1%, 1.1%] |
| classifier matched (-5.2587) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 269/300 = 89.7% [85.7%, 92.6%] | 94/300 = 31.3% [26.3%, 36.8%] | 129/300 = 43.0% [37.5%, 48.7%] | n/a |
