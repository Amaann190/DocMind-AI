# Calibrated retrieval-confidence classifier (selective-QA style)

Produced by `paper/analysis/round5/classifier.py`. Every number below is computed by that script.

Input files:
- `paper/results/round5/sweep-scifact-all-minilm-latest-round4-refill.json`
- `paper/results/round5/sweep-nfcorpus-all-minilm-latest-round4-refill.json`
- `paper/results/round5/sweep-scidocs-all-minilm-latest-round4-refill.json`
- `paper/results/round5/sweep-scifact-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round5/sweep-nfcorpus-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round5/sweep-scidocs-nomic-embed-text-latest-round4-refill.json`
- `data/benchmarks/<dataset>/qrels/*.tsv`


**Model.** Logistic regression (scikit-learn, L2, standardised features) on nine retrieval-score features computed from the saved top-10 traces: dense max, dense top1 − top2 gap, dense mean top-10, dense NQC, dense WIG, BM25 max, BM25 NQC, BM25 WIG, keyword evidence flag. NQC = population std / |mean| of the top-10 scores; WIG = top-10 mean minus the saved all-chunk corpus mean (as round four's `qpp_features`); the keyword flag is the saved `keyword_evidence` of the real query. **Training data.** Positives = the run's 100 calibration queries (answerable); negatives = the 300 `fiqa_train` queries (BEIR FiQA train split, disjoint from the FiQA test queries used elsewhere; the FiQA negatives of the evaluation are therefore in-distribution for the classifier, while Quora, SQuAD and the near-domain groups are not). No evaluation query, FiQA test query or other negative group enters training. C is chosen from 13 values in [1e-3, 1e3] by 5-fold stratified CV log-loss on the 400 training queries (seed 20261125). **Score.** The logit (decision function); evaluation scores come from the model refitted on all 400 training queries. **Threshold.** The same 98% Hit@10 rule as the max-similarity gate: the highest calibration score such that the calibration queries scoring at or above it still contain 98% of the ungated chunk RRF list's calibration hits. Calibration scores are out-of-fold (5-fold cross-fitting with the chosen C, same folds): each calibration query is scored by a model trained without it, so the threshold is not fit on in-sample predictions. (C itself was chosen on the same folds; the refitted model uses 400 rather than 320 queries per fit, so evaluation scores are not exactly on the out-of-fold scale.) **Gate.** Return the ungated chunk RRF list when score ≥ threshold, else an empty list (the max-similarity convention). Bootstrap intervals: 10,000 paired query resamples, seed 20261125. **Near-topic.** The saved `near_topic` signals contain only the leave-relevant-out max dense similarity and keyword flag, not the top-10 traces the other features need, so the classifier cannot score near-topic queries: marked n/a (the max-similarity AUROC is shown for reference).

## Fit

| Run | Training queries | C (CV) | CV log-loss | Out-of-fold AUROC, calibration (+) vs fiqa_train (−) | In-sample AUROC (same queries, for contrast) |
|---|---|---|---|---|---|
| scifact / minilm | 400 | 3.162 | 0.0468 | 0.999 | 0.999 |
| nfcorpus / minilm | 400 | 1 | 0.0687 | 0.997 | 0.999 |
| scidocs / minilm | 400 | 1 | 0.0658 | 0.997 | 0.999 |
| scifact / nomic | 400 | 31.62 | 0.0170 | 1.000 | 1.000 |
| nfcorpus / nomic | 400 | 1 | 0.0692 | 0.996 | 0.998 |
| scidocs / nomic | 400 | 3.162 | 0.0826 | 0.994 | 0.997 |

Standardised coefficients of the final model (positive = more answerable; intercept last):

| Run | dense max | dense top1 − top2 gap | dense mean top-10 | dense NQC | dense WIG | BM25 max | BM25 NQC | BM25 WIG | keyword evidence flag | intercept |
|---|---|---|---|---|---|---|---|---|---|---|
| scifact / minilm | +2.59 | -0.39 | +3.17 | -0.86 | -0.20 | +0.83 | -0.04 | -0.15 | +0.78 | -3.16 |
| nfcorpus / minilm | +0.92 | -0.06 | +1.12 | -0.51 | +2.22 | -1.95 | +1.00 | -0.27 | +0.36 | -3.42 |
| scidocs / minilm | +2.19 | +0.32 | +2.35 | -1.16 | +0.92 | +0.39 | +0.11 | +0.12 | +0.78 | -4.23 |
| scifact / nomic | +5.58 | +0.22 | +6.59 | -1.44 | +2.17 | +0.01 | -0.75 | +2.88 | +1.56 | -6.01 |
| nfcorpus / nomic | +1.20 | -0.47 | +1.36 | +0.41 | +2.10 | -1.60 | +0.58 | -0.62 | +0.49 | -3.15 |
| scidocs / nomic | +3.17 | +0.05 | +3.74 | -0.92 | +0.25 | -0.19 | +0.42 | -0.19 | +0.02 | -4.56 |

## A. AUROC: answerable evaluation queries (positive) against each negative group

| Run | Negative group | Negatives | AUROC classifier | AUROC max dense similarity |
|---|---|---|---|---|
| scifact / minilm | FiQA | 300 | 0.998 | 0.998 |
| scifact / minilm | Quora | 300 | 0.991 | 0.988 |
| scifact / minilm | SQuAD | 300 | 0.971 | 0.968 |
| scifact / minilm | Near-domain (nfcorpus queries) | 300 | 0.909 | 0.898 |
| scifact / minilm | Near-domain (scidocs queries) | 300 | 0.993 | 0.987 |
| scifact / minilm | Near-topic (relevant documents removed) | 300 | n/a | 0.650 |
| nfcorpus / minilm | FiQA | 300 | 0.992 | 0.953 |
| nfcorpus / minilm | Quora | 300 | 0.956 | 0.917 |
| nfcorpus / minilm | SQuAD | 300 | 0.956 | 0.891 |
| nfcorpus / minilm | Near-domain (scifact queries) | 300 | 0.867 | 0.610 |
| nfcorpus / minilm | Near-domain (scidocs queries) | 300 | 0.993 | 0.956 |
| nfcorpus / minilm | Near-topic (relevant documents removed) | 323 | n/a | 0.587 |
| scidocs / minilm | FiQA | 300 | 0.990 | 0.986 |
| scidocs / minilm | Quora | 300 | 0.983 | 0.975 |
| scidocs / minilm | SQuAD | 300 | 0.989 | 0.981 |
| scidocs / minilm | Near-domain (scifact queries) | 300 | 0.948 | 0.912 |
| scidocs / minilm | Near-domain (nfcorpus queries) | 300 | 0.976 | 0.933 |
| scidocs / minilm | Near-topic (relevant documents removed) | 900 | n/a | 0.547 |
| scifact / nomic | FiQA | 300 | 0.998 | 0.998 |
| scifact / nomic | Quora | 300 | 0.991 | 0.990 |
| scifact / nomic | SQuAD | 300 | 0.979 | 0.978 |
| scifact / nomic | Near-domain (nfcorpus queries) | 300 | 0.938 | 0.935 |
| scifact / nomic | Near-domain (scidocs queries) | 300 | 0.981 | 0.976 |
| scifact / nomic | Near-topic (relevant documents removed) | 300 | n/a | 0.693 |
| nfcorpus / nomic | FiQA | 300 | 0.990 | 0.939 |
| nfcorpus / nomic | Quora | 300 | 0.954 | 0.907 |
| nfcorpus / nomic | SQuAD | 300 | 0.952 | 0.865 |
| nfcorpus / nomic | Near-domain (scifact queries) | 300 | 0.877 | 0.533 |
| nfcorpus / nomic | Near-domain (scidocs queries) | 300 | 0.989 | 0.896 |
| nfcorpus / nomic | Near-topic (relevant documents removed) | 323 | n/a | 0.607 |
| scidocs / nomic | FiQA | 300 | 0.991 | 0.988 |
| scidocs / nomic | Quora | 300 | 0.980 | 0.977 |
| scidocs / nomic | SQuAD | 300 | 0.984 | 0.980 |
| scidocs / nomic | Near-domain (scifact queries) | 300 | 0.928 | 0.899 |
| scidocs / nomic | Near-domain (nfcorpus queries) | 300 | 0.968 | 0.955 |
| scidocs / nomic | Near-topic (relevant documents removed) | 900 | n/a | 0.548 |

## B. Held-out calibrated operating point (threshold from the 100 calibration queries, evaluated on the evaluation queries)

| Run | Threshold | Calibration Hit@10 kept (ungated RRF reference) | Calibration queries passing | Calibration queries |
|---|---|---|---|---|
| scifact / minilm | -0.6734 | 84 of 85 | 97 | 100 |
| nfcorpus / minilm | -0.0630 | 67 of 68 | 95 | 100 |
| scidocs / minilm | 0.8656 | 58 of 59 | 92 | 100 |
| scifact / nomic | -0.5128 | 87 of 88 | 99 | 100 |
| nfcorpus / nomic | -0.1512 | 69 of 70 | 93 | 100 |
| scidocs / nomic | -0.1173 | 55 of 56 | 93 | 100 |

### scifact / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| classifier (calibrated, threshold -0.6734) | 289/300 = 96.3% [93.6%, 97.9%] | 0.6698 | -0.0221 [-0.0396, -0.0067] | 298/300 = 99.3% [97.6%, 99.8%] | 278/300 = 92.7% [89.1%, 95.1%] | 259/300 = 86.3% [82.0%, 89.8%] | 151/300 = 50.3% [44.7%, 56.0%] | 286/300 = 95.3% [92.3%, 97.2%] | n/a |
| DocMind f* Hit@10 rule (0.40) | 299/300 = 99.7% [98.1%, 99.9%] | 0.6878 | -0.0041 [-0.0140, +0.0036] | 190/300 = 63.3% [57.7%, 68.6%] | 121/300 = 40.3% [34.9%, 46.0%] | 137/300 = 45.7% [40.1%, 51.3%] | 52/300 = 17.3% [13.5%, 22.0%] | 170/300 = 56.7% [51.0%, 62.2%] | 7/300 = 2.3% [1.1%, 4.7%] |
| Max-sim calibrated, grid (0.40) | 295/300 = 98.3% [96.2%, 99.3%] | 0.6865 | -0.0054 [-0.0142, +0.0000] | 291/300 = 97.0% [94.4%, 98.4%] | 263/300 = 87.7% [83.5%, 90.9%] | 240/300 = 80.0% [75.1%, 84.1%] | 119/300 = 39.7% [34.3%, 45.3%] | 248/300 = 82.7% [78.0%, 86.5%] | 13/300 = 4.3% [2.5%, 7.3%] |

### nfcorpus / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| classifier (calibrated, threshold -0.0630) | 299/323 = 92.6% [89.2%, 95.0%] | 0.3176 | -0.0102 [-0.0201, -0.0027] | 294/300 = 98.0% [95.7%, 99.1%] | 263/300 = 87.7% [83.5%, 90.9%] | 256/300 = 85.3% [80.9%, 88.9%] | 164/300 = 54.7% [49.0%, 60.2%] | 293/300 = 97.7% [95.3%, 98.9%] | n/a |
| DocMind f* Hit@10 rule (0.35) | 310/323 = 96.0% [93.2%, 97.6%] | 0.3242 | -0.0037 [-0.0087, +0.0007] | 195/300 = 65.0% [59.4%, 70.2%] | 121/300 = 40.3% [34.9%, 46.0%] | 142/300 = 47.3% [41.8%, 53.0%] | 14/300 = 4.7% [2.8%, 7.7%] | 217/300 = 72.3% [67.0%, 77.1%] | 27/323 = 8.4% [5.8%, 11.9%] |
| Max-sim calibrated, grid (none) | 323/323 = 100.0% [98.8%, 100.0%] | 0.3279 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/323 = 0.0% [0.0%, 1.2%] |

### scidocs / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| classifier (calibrated, threshold 0.8656) | 817/900 = 90.8% [88.7%, 92.5%] | 0.1796 | -0.0174 [-0.0236, -0.0118] | 294/300 = 98.0% [95.7%, 99.1%] | 287/300 = 95.7% [92.7%, 97.5%] | 293/300 = 97.7% [95.3%, 98.9%] | 254/300 = 84.7% [80.2%, 88.3%] | 287/300 = 95.7% [92.7%, 97.5%] | n/a |
| DocMind f* Hit@10 rule (0.40) | 898/900 = 99.8% [99.2%, 99.9%] | 0.1965 | -0.0006 [-0.0019, +0.0006] | 85/300 = 28.3% [23.5%, 33.7%] | 48/300 = 16.0% [12.3%, 20.6%] | 70/300 = 23.3% [18.9%, 28.4%] | 34/300 = 11.3% [8.2%, 15.4%] | 39/300 = 13.0% [9.7%, 17.3%] | 2/900 = 0.2% [0.1%, 0.8%] |
| Max-sim calibrated, grid (0.50) | 854/900 = 94.9% [93.2%, 96.1%] | 0.1903 | -0.0067 [-0.0107, -0.0034] | 284/300 = 94.7% [91.5%, 96.7%] | 269/300 = 89.7% [85.7%, 92.6%] | 276/300 = 92.0% [88.4%, 94.6%] | 200/300 = 66.7% [61.2%, 71.8%] | 230/300 = 76.7% [71.6%, 81.1%] | 57/900 = 6.3% [4.9%, 8.1%] |

### scifact / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| classifier (calibrated, threshold -0.5128) | 288/300 = 96.0% [93.1%, 97.7%] | 0.6965 | -0.0241 [-0.0420, -0.0088] | 297/300 = 99.0% [97.1%, 99.7%] | 279/300 = 93.0% [89.5%, 95.4%] | 254/300 = 84.7% [80.2%, 88.3%] | 179/300 = 59.7% [54.0%, 65.1%] | 250/300 = 83.3% [78.7%, 87.1%] | n/a |
| DocMind f* Hit@10 rule (0.60) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7135 | -0.0070 [-0.0167, +0.0000] | 180/300 = 60.0% [54.4%, 65.4%] | 108/300 = 36.0% [30.8%, 41.6%] | 114/300 = 38.0% [32.7%, 43.6%] | 44/300 = 14.7% [11.1%, 19.1%] | 96/300 = 32.0% [27.0%, 37.5%] | 2/300 = 0.7% [0.2%, 2.4%] |
| Max-sim calibrated, grid (0.60) | 298/300 = 99.3% [97.6%, 99.8%] | 0.7174 | -0.0031 [-0.0084, +0.0000] | 271/300 = 90.3% [86.5%, 93.2%] | 232/300 = 77.3% [72.3%, 81.7%] | 192/300 = 64.0% [58.4%, 69.2%] | 90/300 = 30.0% [25.1%, 35.4%] | 136/300 = 45.3% [39.8%, 51.0%] | 3/300 = 1.0% [0.3%, 2.9%] |

### nfcorpus / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| classifier (calibrated, threshold -0.1512) | 299/323 = 92.6% [89.2%, 95.0%] | 0.3242 | -0.0093 [-0.0183, -0.0027] | 293/300 = 97.7% [95.3%, 98.9%] | 259/300 = 86.3% [82.0%, 89.8%] | 255/300 = 85.0% [80.5%, 88.6%] | 182/300 = 60.7% [55.0%, 66.0%] | 290/300 = 96.7% [94.0%, 98.2%] | n/a |
| DocMind f* Hit@10 rule (0.55) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3344 | +0.0008 [-0.0003, +0.0024] | 153/300 = 51.0% [45.4%, 56.6%] | 82/300 = 27.3% [22.6%, 32.6%] | 52/300 = 17.3% [13.5%, 22.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 99/300 = 33.0% [27.9%, 38.5%] | 14/323 = 4.3% [2.6%, 7.1%] |
| Max-sim calibrated, grid (0.55) | 303/323 = 93.8% [90.6%, 96.0%] | 0.3276 | -0.0059 [-0.0141, -0.0009] | 206/300 = 68.7% [63.2%, 73.7%] | 164/300 = 54.7% [49.0%, 60.2%] | 93/300 = 31.0% [26.0%, 36.4%] | 1/300 = 0.3% [0.1%, 1.9%] | 125/300 = 41.7% [36.2%, 47.3%] | 24/323 = 7.4% [5.0%, 10.8%] |

### scidocs / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| classifier (calibrated, threshold -0.1173) | 853/900 = 94.8% [93.1%, 96.1%] | 0.1833 | -0.0069 [-0.0104, -0.0038] | 295/300 = 98.3% [96.2%, 99.3%] | 279/300 = 93.0% [89.5%, 95.4%] | 281/300 = 93.7% [90.3%, 95.9%] | 206/300 = 68.7% [63.2%, 73.7%] | 264/300 = 88.0% [83.8%, 91.2%] | n/a |
| DocMind f* Hit@10 rule (0.65) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1869 | -0.0033 [-0.0057, -0.0012] | 106/300 = 35.3% [30.1%, 40.9%] | 58/300 = 19.3% [15.3%, 24.2%] | 88/300 = 29.3% [24.5%, 34.7%] | 43/300 = 14.3% [10.8%, 18.8%] | 56/300 = 18.7% [14.7%, 23.5%] | 5/900 = 0.6% [0.2%, 1.3%] |
| Max-sim calibrated, grid (0.65) | 885/900 = 98.3% [97.3%, 99.0%] | 0.1881 | -0.0022 [-0.0043, -0.0004] | 256/300 = 85.3% [80.9%, 88.9%] | 235/300 = 78.3% [73.3%, 82.6%] | 245/300 = 81.7% [76.9%, 85.6%] | 88/300 = 29.3% [24.5%, 34.7%] | 196/300 = 65.3% [59.8%, 70.5%] | 18/900 = 2.0% [1.3%, 3.1%] |

## C. Matched retention (descriptive; thresholds of the score gates set on the evaluation queries)

The classifier and max-similarity thresholds are the highest observed evaluation-query values retaining at least as many answerable evaluation queries as DocMind keeps at its calibrated floor f* (Hit@10 rule) and at the default floor 0.50; DocMind rows are the actual floor lists.

#### Target: retention of DocMind f* (Hit@10 rule)

### scifact / minilm (retention target 299 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.40 | 299/300 = 99.7% [98.1%, 99.9%] | 0.6878 | -0.0041 [-0.0140, +0.0036] | 190/300 = 63.3% [57.7%, 68.6%] | 121/300 = 40.3% [34.9%, 46.0%] | 137/300 = 45.7% [40.1%, 51.3%] | 52/300 = 17.3% [13.5%, 22.0%] | 170/300 = 56.7% [51.0%, 62.2%] | 7/300 = 2.3% [1.1%, 4.7%] |
| Max-sim matched (0.3441) | 299/300 = 99.7% [98.1%, 99.9%] | 0.6919 | +0.0000 [+0.0000, +0.0000] | 277/300 = 92.3% [88.8%, 94.8%] | 226/300 = 75.3% [70.2%, 79.9%] | 200/300 = 66.7% [61.2%, 71.8%] | 72/300 = 24.0% [19.5%, 29.1%] | 206/300 = 68.7% [63.2%, 73.7%] | 5/300 = 1.7% [0.7%, 3.8%] |
| classifier matched (-3.5227) | 299/300 = 99.7% [98.1%, 99.9%] | 0.6886 | -0.0033 [-0.0100, +0.0000] | 282/300 = 94.0% [90.7%, 96.2%] | 248/300 = 82.7% [78.0%, 86.5%] | 220/300 = 73.3% [68.1%, 78.0%] | 91/300 = 30.3% [25.4%, 35.8%] | 236/300 = 78.7% [73.7%, 82.9%] | n/a |

### nfcorpus / minilm (retention target 310 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.35 | 310/323 = 96.0% [93.2%, 97.6%] | 0.3242 | -0.0037 [-0.0087, +0.0007] | 195/300 = 65.0% [59.4%, 70.2%] | 121/300 = 40.3% [34.9%, 46.0%] | 142/300 = 47.3% [41.8%, 53.0%] | 14/300 = 4.7% [2.8%, 7.7%] | 217/300 = 72.3% [67.0%, 77.1%] | 27/323 = 8.4% [5.8%, 11.9%] |
| Max-sim matched (0.2285) | 310/323 = 96.0% [93.2%, 97.6%] | 0.3279 | +0.0000 [+0.0000, +0.0000] | 158/300 = 52.7% [47.0%, 58.2%] | 138/300 = 46.0% [40.4%, 51.7%] | 88/300 = 29.3% [24.5%, 34.7%] | 1/300 = 0.3% [0.1%, 1.9%] | 187/300 = 62.3% [56.7%, 67.6%] | 15/323 = 4.6% [2.8%, 7.5%] |
| classifier matched (-1.1382) | 310/323 = 96.0% [93.2%, 97.6%] | 0.3217 | -0.0062 [-0.0147, -0.0003] | 289/300 = 96.3% [93.6%, 97.9%] | 242/300 = 80.7% [75.8%, 84.7%] | 237/300 = 79.0% [74.0%, 83.2%] | 130/300 = 43.3% [37.8%, 49.0%] | 292/300 = 97.3% [94.8%, 98.6%] | n/a |

### scidocs / minilm (retention target 898 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.40 | 898/900 = 99.8% [99.2%, 99.9%] | 0.1965 | -0.0006 [-0.0019, +0.0006] | 85/300 = 28.3% [23.5%, 33.7%] | 48/300 = 16.0% [12.3%, 20.6%] | 70/300 = 23.3% [18.9%, 28.4%] | 34/300 = 11.3% [8.2%, 15.4%] | 39/300 = 13.0% [9.7%, 17.3%] | 2/900 = 0.2% [0.1%, 0.8%] |
| Max-sim matched (0.3830) | 898/900 = 99.8% [99.2%, 99.9%] | 0.1967 | -0.0004 [-0.0011, +0.0000] | 178/300 = 59.3% [53.7%, 64.7%] | 138/300 = 46.0% [40.4%, 51.7%] | 155/300 = 51.7% [46.0%, 57.3%] | 30/300 = 10.0% [7.1%, 13.9%] | 95/300 = 31.7% [26.7%, 37.1%] | 3/900 = 0.3% [0.1%, 1.0%] |
| classifier matched (-6.2303) | 898/900 = 99.8% [99.2%, 99.9%] | 0.1968 | -0.0002 [-0.0007, +0.0000] | 183/300 = 61.0% [55.4%, 66.3%] | 160/300 = 53.3% [47.7%, 58.9%] | 181/300 = 60.3% [54.7%, 65.7%] | 42/300 = 14.0% [10.5%, 18.4%] | 124/300 = 41.3% [35.9%, 47.0%] | n/a |

### scifact / nomic (retention target 299 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.60 | 299/300 = 99.7% [98.1%, 99.9%] | 0.7135 | -0.0070 [-0.0167, +0.0000] | 180/300 = 60.0% [54.4%, 65.4%] | 108/300 = 36.0% [30.8%, 41.6%] | 114/300 = 38.0% [32.7%, 43.6%] | 44/300 = 14.7% [11.1%, 19.1%] | 96/300 = 32.0% [27.0%, 37.5%] | 2/300 = 0.7% [0.2%, 2.4%] |
| Max-sim matched (0.5979) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7184 | -0.0021 [-0.0063, +0.0000] | 268/300 = 89.3% [85.3%, 92.3%] | 228/300 = 76.0% [70.9%, 80.5%] | 188/300 = 62.7% [57.1%, 67.9%] | 88/300 = 29.3% [24.5%, 34.7%] | 131/300 = 43.7% [38.2%, 49.3%] | 1/300 = 0.3% [0.1%, 1.9%] |
| classifier matched (-9.8914) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7195 | -0.0010 [-0.0030, +0.0000] | 254/300 = 84.7% [80.2%, 88.3%] | 207/300 = 69.0% [63.6%, 74.0%] | 168/300 = 56.0% [50.3%, 61.5%] | 97/300 = 32.3% [27.3%, 37.8%] | 93/300 = 31.0% [26.0%, 36.4%] | n/a |

### nfcorpus / nomic (retention target 315 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.55 | 315/323 = 97.5% [95.2%, 98.7%] | 0.3344 | +0.0008 [-0.0003, +0.0024] | 153/300 = 51.0% [45.4%, 56.6%] | 82/300 = 27.3% [22.6%, 32.6%] | 52/300 = 17.3% [13.5%, 22.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 99/300 = 33.0% [27.9%, 38.5%] | 14/323 = 4.3% [2.6%, 7.1%] |
| Max-sim matched (0.5013) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3316 | -0.0019 [-0.0048, +0.0000] | 45/300 = 15.0% [11.4%, 19.5%] | 45/300 = 15.0% [11.4%, 19.5%] | 10/300 = 3.3% [1.8%, 6.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 15/300 = 5.0% [3.1%, 8.1%] | 8/323 = 2.5% [1.3%, 4.8%] |
| classifier matched (-2.5027) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3322 | -0.0013 [-0.0037, +0.0000] | 281/300 = 93.7% [90.3%, 95.9%] | 195/300 = 65.0% [59.4%, 70.2%] | 186/300 = 62.0% [56.4%, 67.3%] | 86/300 = 28.7% [23.8%, 34.0%] | 269/300 = 89.7% [85.7%, 92.6%] | n/a |

### scidocs / nomic (retention target 896 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.65 | 896/900 = 99.6% [98.9%, 99.8%] | 0.1869 | -0.0033 [-0.0057, -0.0012] | 106/300 = 35.3% [30.1%, 40.9%] | 58/300 = 19.3% [15.3%, 24.2%] | 88/300 = 29.3% [24.5%, 34.7%] | 43/300 = 14.3% [10.8%, 18.8%] | 56/300 = 18.7% [14.7%, 23.5%] | 5/900 = 0.6% [0.2%, 1.3%] |
| Max-sim matched (0.6140) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1897 | -0.0005 [-0.0015, +0.0000] | 185/300 = 61.7% [56.1%, 67.0%] | 155/300 = 51.7% [46.0%, 57.3%] | 161/300 = 53.7% [48.0%, 59.2%] | 18/300 = 6.0% [3.8%, 9.3%] | 126/300 = 42.0% [36.6%, 47.7%] | 4/900 = 0.4% [0.2%, 1.1%] |
| classifier matched (-6.3765) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 185/300 = 61.7% [56.1%, 67.0%] | 159/300 = 53.0% [47.3%, 58.6%] | 159/300 = 53.0% [47.3%, 58.6%] | 13/300 = 4.3% [2.5%, 7.3%] | 113/300 = 37.7% [32.4%, 43.3%] | n/a |

#### Target: retention of DocMind default floor 0.50

### scifact / minilm (retention target 289 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 289/300 = 96.3% [93.6%, 97.9%] | 0.6445 | -0.0474 [-0.0696, -0.0273] | 193/300 = 64.3% [58.8%, 69.5%] | 129/300 = 43.0% [37.5%, 48.7%] | 150/300 = 50.0% [44.4%, 55.6%] | 64/300 = 21.3% [17.1%, 26.3%] | 195/300 = 65.0% [59.4%, 70.2%] | 20/300 = 6.7% [4.4%, 10.1%] |
| Max-sim matched (0.4264) | 289/300 = 96.3% [93.6%, 97.9%] | 0.6798 | -0.0121 [-0.0245, -0.0021] | 293/300 = 97.7% [95.3%, 98.9%] | 273/300 = 91.0% [87.2%, 93.7%] | 253/300 = 84.3% [79.8%, 88.0%] | 145/300 = 48.3% [42.7%, 54.0%] | 266/300 = 88.7% [84.6%, 91.8%] | 21/300 = 7.0% [4.6%, 10.5%] |
| classifier matched (-0.6507) | 289/300 = 96.3% [93.6%, 97.9%] | 0.6698 | -0.0221 [-0.0396, -0.0067] | 298/300 = 99.3% [97.6%, 99.8%] | 278/300 = 92.7% [89.1%, 95.1%] | 259/300 = 86.3% [82.0%, 89.8%] | 151/300 = 50.3% [44.7%, 56.0%] | 287/300 = 95.7% [92.7%, 97.5%] | n/a |

### nfcorpus / minilm (retention target 298 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 298/323 = 92.3% [88.8%, 94.7%] | 0.3192 | -0.0087 [-0.0189, +0.0008] | 199/300 = 66.3% [60.8%, 71.4%] | 134/300 = 44.7% [39.1%, 50.3%] | 160/300 = 53.3% [47.7%, 58.9%] | 126/300 = 42.0% [36.6%, 47.7%] | 230/300 = 76.7% [71.6%, 81.1%] | 53/323 = 16.4% [12.8%, 20.8%] |
| Max-sim matched (0.2758) | 298/323 = 92.3% [88.8%, 94.7%] | 0.3216 | -0.0063 [-0.0139, -0.0009] | 242/300 = 80.7% [75.8%, 84.7%] | 204/300 = 68.0% [62.5%, 73.0%] | 164/300 = 54.7% [49.0%, 60.2%] | 6/300 = 2.0% [0.9%, 4.3%] | 238/300 = 79.3% [74.4%, 83.5%] | 31/323 = 9.6% [6.8%, 13.3%] |
| classifier matched (-0.0054) | 298/323 = 92.3% [88.8%, 94.7%] | 0.3176 | -0.0102 [-0.0201, -0.0027] | 294/300 = 98.0% [95.7%, 99.1%] | 264/300 = 88.0% [83.8%, 91.2%] | 256/300 = 85.3% [80.9%, 88.9%] | 165/300 = 55.0% [49.3%, 60.5%] | 293/300 = 97.7% [95.3%, 98.9%] | n/a |

### scidocs / minilm (retention target 891 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 891/900 = 99.0% [98.1%, 99.5%] | 0.1901 | -0.0069 [-0.0104, -0.0036] | 111/300 = 37.0% [31.7%, 42.6%] | 61/300 = 20.3% [16.2%, 25.2%] | 96/300 = 32.0% [27.0%, 37.5%] | 126/300 = 42.0% [36.6%, 47.7%] | 61/300 = 20.3% [16.2%, 25.2%] | 13/900 = 1.4% [0.8%, 2.5%] |
| Max-sim matched (0.4337) | 891/900 = 99.0% [98.1%, 99.5%] | 0.1964 | -0.0007 [-0.0017, +0.0000] | 240/300 = 80.0% [75.1%, 84.1%] | 206/300 = 68.7% [63.2%, 73.7%] | 225/300 = 75.0% [69.8%, 79.6%] | 108/300 = 36.0% [30.8%, 41.6%] | 149/300 = 49.7% [44.0%, 55.3%] | 13/900 = 1.4% [0.8%, 2.5%] |
| classifier matched (-4.4180) | 891/900 = 99.0% [98.1%, 99.5%] | 0.1954 | -0.0017 [-0.0035, -0.0002] | 242/300 = 80.7% [75.8%, 84.7%] | 212/300 = 70.7% [65.3%, 75.5%] | 228/300 = 76.0% [70.9%, 80.5%] | 90/300 = 30.0% [25.1%, 35.4%] | 172/300 = 57.3% [51.7%, 62.8%] | n/a |

### scifact / nomic (retention target 300 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 300/300 = 100.0% [98.7%, 100.0%] | 0.7183 | -0.0022 [-0.0058, +0.0001] | 13/300 = 4.3% [2.5%, 7.3%] | 11/300 = 3.7% [2.1%, 6.4%] | 2/300 = 0.7% [0.2%, 2.4%] | 7/300 = 2.3% [1.1%, 4.7%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] |
| Max-sim matched (0.5860) | 300/300 = 100.0% [98.7%, 100.0%] | 0.7206 | +0.0000 [+0.0000, +0.0000] | 251/300 = 83.7% [79.1%, 87.4%] | 208/300 = 69.3% [63.9%, 74.3%] | 159/300 = 53.0% [47.3%, 58.6%] | 76/300 = 25.3% [20.7%, 30.5%] | 94/300 = 31.3% [26.3%, 36.8%] | 1/300 = 0.3% [0.1%, 1.9%] |
| classifier matched (-9.9637) | 300/300 = 100.0% [98.7%, 100.0%] | 0.7206 | +0.0000 [+0.0000, +0.0000] | 254/300 = 84.7% [80.2%, 88.3%] | 206/300 = 68.7% [63.2%, 73.7%] | 168/300 = 56.0% [50.3%, 61.5%] | 97/300 = 32.3% [27.3%, 37.8%] | 92/300 = 30.7% [25.7%, 36.1%] | n/a |

### nfcorpus / nomic (retention target 320 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 320/323 = 99.1% [97.3%, 99.7%] | 0.3333 | -0.0003 [-0.0008, +0.0000] | 32/300 = 10.7% [7.7%, 14.7%] | 22/300 = 7.3% [4.9%, 10.9%] | 5/300 = 1.7% [0.7%, 3.8%] | 0/300 = 0.0% [0.0%, 1.3%] | 12/300 = 4.0% [2.3%, 6.9%] | 4/323 = 1.2% [0.5%, 3.1%] |
| Max-sim matched (0.4813) | 320/323 = 99.1% [97.3%, 99.7%] | 0.3326 | -0.0009 [-0.0028, +0.0000] | 16/300 = 5.3% [3.3%, 8.5%] | 15/300 = 5.0% [3.1%, 8.1%] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 7/300 = 2.3% [1.1%, 4.7%] | 3/323 = 0.9% [0.3%, 2.7%] |
| classifier matched (-3.8982) | 320/323 = 99.1% [97.3%, 99.7%] | 0.3332 | -0.0003 [-0.0008, +0.0000] | 239/300 = 79.7% [74.8%, 83.8%] | 130/300 = 43.3% [37.8%, 49.0%] | 130/300 = 43.3% [37.8%, 49.0%] | 53/300 = 17.7% [13.8%, 22.4%] | 243/300 = 81.0% [76.2%, 85.0%] | n/a |

### scidocs / nomic (retention target 900 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 6/300 = 2.0% [0.9%, 4.3%] | 0/900 = 0.0% [0.0%, 0.4%] |
| Max-sim matched (0.5612) | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 45/300 = 15.0% [11.4%, 19.5%] | 42/300 = 14.0% [10.5%, 18.4%] | 27/300 = 9.0% [6.3%, 12.8%] | 0/300 = 0.0% [0.0%, 1.3%] | 40/300 = 13.3% [9.9%, 17.6%] | 0/900 = 0.0% [0.0%, 0.4%] |
| classifier matched (-9.4600) | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 94/300 = 31.3% [26.3%, 36.8%] | 73/300 = 24.3% [19.8%, 29.5%] | 69/300 = 23.0% [18.6%, 28.1%] | 2/300 = 0.7% [0.2%, 2.4%] | 54/300 = 18.0% [14.1%, 22.7%] | n/a |
