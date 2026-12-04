# LLM context-sufficiency gate (llama3.1:8b, nomic)

Produced by `paper/analysis/round5/sufficiency_gate.py`. Every number below is computed by that script.

Input files:
- `paper/results/round6/sufficiency-scifact-llama3.1-8b.jsonl`
- `paper/results/round6/sufficiency-scifact-llama3.1-8b.done.json (present)`
- `paper/results/round5/sweep-scifact-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round6/sufficiency-nfcorpus-llama3.1-8b.jsonl`
- `paper/results/round6/sufficiency-nfcorpus-llama3.1-8b.done.json (present)`
- `paper/results/round5/sweep-nfcorpus-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round6/sufficiency-scidocs-llama3.1-8b.jsonl`
- `paper/results/round6/sufficiency-scidocs-llama3.1-8b.done.json (present)`
- `paper/results/round5/sweep-scidocs-nomic-embed-text-latest-round4-refill.json`
- `data/benchmarks/<dataset>/qrels/*.tsv`


**Score.** For every query an LLM (`llama3.1:8b` through Ollama, temperature 0, seed 0, one generated token, 120 words per document, produced by `evaluation/sufficiency.py`) was shown the **top-5 documents only** of the saved `refill_hybrid_no_floor` list (the other gates in this directory see the top-10 or the whole list) and asked whether they contain enough information to answer the question or to support or refute the claim. The saved `p_yes` = P(yes)/(P(yes)+P(no)) from the first-token log-probabilities saturates near 0 and 1, so the **score is the log-odds** log(p/(1−p)) with p clipped to [1e-12, 1−1e-12]. A query whose list is empty (no model call, `p_yes` null) or whose first token was neither yes nor no scores −inf and is always rejected. Ties (from clipping or equal log-probabilities) count half in the AUROC. **Near-topic.** The saved `near_topic` group: the answerable test queries again with their judged documents removed from the ranking and the top five of the remainder shown to the model (fewer than five, or none, when the list runs out); the max-similarity reference is the sweep's own leave-relevant-out signal. **Threshold.** The 98% Hit@10 rule on the 100 calibration queries (ungated chunk RRF hits as reference): the highest calibration log-odds such that calibration queries at or above it keep 98% of those hits; no training, so no cross-fitting. **Gate.** Return the ungated chunk RRF list when the score reaches the threshold, else an empty list (the max-similarity convention; the LLM only decides the gate). Bootstrap intervals: 10,000 paired query resamples, seed 20261125. Matched retention (section C) is descriptive.

## Latency (Ollama call per query, from the saved `latency_ms`)

Queries with no documents (no model call) are counted under 'No call'; mean and median are over queries with a call, in seconds per query, total in minutes. The first query of each file includes model loading.

| Collection | Group | Queries | Model calls | No call | Mean s/query | Median s/query | Total min |
|---|---|---|---|---|---|---|---|
| scifact | test | 300 | 300 | 0 | 3.13 | 3.06 | 15.7 |
| scifact | calib | 100 | 100 | 0 | 3.15 | 3.10 | 5.3 |
| scifact | offtopic | 300 | 300 | 0 | 8.96 | 3.01 | 44.8 |
| scifact | neg_quora | 300 | 300 | 0 | 41.34 | 2.98 | 206.7 |
| scifact | neg_squad | 300 | 300 | 0 | 9.93 | 2.80 | 49.6 |
| scifact | neg_near_nfcorpus | 300 | 300 | 0 | 8.84 | 2.84 | 44.2 |
| scifact | neg_near_scidocs | 300 | 300 | 0 | 8.00 | 2.79 | 40.0 |
| scifact | near_topic | 300 | 300 | 0 | 8.66 | 2.86 | 43.3 |
| scifact | all groups | 2200 | 2200 | 0 | 12.26 | 2.93 | 449.6 |
| nfcorpus | test | 323 | 323 | 0 | 14.52 | 2.82 | 78.2 |
| nfcorpus | calib | 100 | 100 | 0 | 9.53 | 2.83 | 15.9 |
| nfcorpus | offtopic | 300 | 300 | 0 | 8.27 | 2.81 | 41.3 |
| nfcorpus | neg_quora | 300 | 300 | 0 | 7.77 | 2.80 | 38.9 |
| nfcorpus | neg_squad | 300 | 300 | 0 | 9.61 | 2.86 | 48.0 |
| nfcorpus | neg_near_scifact | 300 | 300 | 0 | 24.61 | 2.99 | 123.1 |
| nfcorpus | neg_near_scidocs | 300 | 300 | 0 | 11.02 | 2.81 | 55.1 |
| nfcorpus | near_topic | 323 | 313 | 10 | 6.73 | 2.82 | 35.1 |
| nfcorpus | all groups | 2246 | 2236 | 10 | 11.69 | 2.83 | 435.5 |
| scidocs | test | 900 | 900 | 0 | 13.70 | 2.80 | 205.5 |
| scidocs | calib | 100 | 100 | 0 | 3.84 | 2.93 | 6.4 |
| scidocs | offtopic | 300 | 300 | 0 | 3.60 | 2.91 | 18.0 |
| scidocs | neg_quora | 300 | 300 | 0 | 3.76 | 2.93 | 18.8 |
| scidocs | neg_squad | 300 | 300 | 0 | 3.80 | 2.94 | 19.0 |
| scidocs | neg_near_scifact | 300 | 300 | 0 | 3.73 | 2.99 | 18.6 |
| scidocs | neg_near_nfcorpus | 300 | 300 | 0 | 3.78 | 2.97 | 18.9 |
| scidocs | near_topic | 900 | 900 | 0 | 3.61 | 2.93 | 54.1 |
| scidocs | all groups | 3400 | 3400 | 0 | 6.34 | 2.92 | 359.4 |

All groups, all collections: 7836 model calls, mean 9.53 s, median 2.90 s, total 20.74 h.

## Score diagnostics (saturation and ties)

`p_yes` summaries per group over queries with a score; 'Clipped' = p outside [1e-12, 1−1e-12] before clipping; 'Distinct' = distinct log-odds values / scored queries.

| Collection | Group | Queries | Scored | Median p_yes | p ≥ 0.5 | p ≥ 0.99 | p ≤ 0.01 | Clipped | Distinct | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| scifact | test | 300 | 300 | 0.299 | 42.0% | 15.3% | 17.0% | 0 | 300/300 | logprobs: 300 |
| scifact | calib | 100 | 100 | 0.234 | 42.0% | 21.0% | 21.0% | 0 | 100/100 | logprobs: 100 |
| scifact | offtopic | 300 | 300 | 1.73e-05 | 0.0% | 0.0% | 97.0% | 0 | 300/300 | logprobs: 300 |
| scifact | neg_quora | 300 | 300 | 1.28e-05 | 2.0% | 0.0% | 91.0% | 0 | 300/300 | logprobs: 300 |
| scifact | neg_squad | 300 | 300 | 1.15e-05 | 2.3% | 0.3% | 87.0% | 0 | 300/300 | logprobs: 300 |
| scifact | neg_near_nfcorpus | 300 | 300 | 0.0291 | 28.3% | 2.3% | 42.3% | 0 | 300/300 | logprobs: 300 |
| scifact | neg_near_scidocs | 300 | 300 | 0.000283 | 1.3% | 0.0% | 86.3% | 0 | 300/300 | logprobs: 300 |
| scifact | near_topic | 300 | 300 | 0.0169 | 16.3% | 3.3% | 45.7% | 0 | 300/300 | logprobs: 300 |
| nfcorpus | test | 323 | 323 | 0.834 | 65.0% | 10.8% | 12.4% | 0 | 323/323 | logprobs: 323 |
| nfcorpus | calib | 100 | 100 | 0.837 | 72.0% | 6.0% | 6.0% | 0 | 100/100 | logprobs: 100 |
| nfcorpus | offtopic | 300 | 300 | 1.44e-05 | 0.0% | 0.0% | 94.7% | 0 | 300/300 | logprobs: 300 |
| nfcorpus | neg_quora | 300 | 300 | 6.69e-06 | 1.3% | 0.0% | 92.0% | 0 | 300/300 | logprobs: 300 |
| nfcorpus | neg_squad | 300 | 300 | 7.82e-06 | 1.7% | 0.0% | 86.7% | 0 | 300/300 | logprobs: 300 |
| nfcorpus | neg_near_scifact | 300 | 300 | 0.000605 | 5.3% | 1.3% | 74.0% | 0 | 300/300 | logprobs: 300 |
| nfcorpus | neg_near_scidocs | 300 | 300 | 2.5e-05 | 0.3% | 0.0% | 93.0% | 0 | 300/300 | logprobs: 300 |
| nfcorpus | near_topic | 323 | 313 | 0.259 | 43.8% | 3.5% | 25.2% | 0 | 313/313 | logprobs: 313, no_documents: 10 |
| scidocs | test | 900 | 900 | 0.35 | 42.6% | 3.3% | 7.9% | 0 | 900/900 | logprobs: 900 |
| scidocs | calib | 100 | 100 | 0.32 | 43.0% | 5.0% | 11.0% | 0 | 100/100 | logprobs: 100 |
| scidocs | offtopic | 300 | 300 | 0.000841 | 3.0% | 0.0% | 76.7% | 0 | 300/300 | logprobs: 300 |
| scidocs | neg_quora | 300 | 300 | 0.000293 | 7.3% | 0.0% | 74.3% | 0 | 300/300 | logprobs: 300 |
| scidocs | neg_squad | 300 | 300 | 4.93e-05 | 2.7% | 0.3% | 84.0% | 0 | 300/300 | logprobs: 300 |
| scidocs | neg_near_scifact | 300 | 300 | 0.00142 | 4.0% | 0.7% | 73.7% | 0 | 300/300 | logprobs: 300 |
| scidocs | neg_near_nfcorpus | 300 | 300 | 0.00878 | 22.0% | 1.3% | 52.3% | 0 | 300/300 | logprobs: 300 |
| scidocs | near_topic | 900 | 900 | 0.26 | 37.4% | 2.7% | 10.4% | 0 | 900/900 | logprobs: 900 |

## A. AUROC: answerable evaluation queries (positive) against each negative group

| Run | Negative group | Negatives | AUROC sufficiency (log-odds) | AUROC max dense similarity |
|---|---|---|---|---|
| scifact / nomic | FiQA | 300 | 0.981 | 0.998 |
| scifact / nomic | Quora | 300 | 0.949 | 0.990 |
| scifact / nomic | SQuAD | 300 | 0.933 | 0.978 |
| scifact / nomic | Near-domain (nfcorpus queries) | 300 | 0.669 | 0.935 |
| scifact / nomic | Near-domain (scidocs queries) | 300 | 0.924 | 0.976 |
| scifact / nomic | Near-topic (relevant documents removed) | 300 | 0.716 | 0.693 |
| nfcorpus / nomic | FiQA | 300 | 0.973 | 0.939 |
| nfcorpus / nomic | Quora | 300 | 0.968 | 0.907 |
| nfcorpus / nomic | SQuAD | 300 | 0.960 | 0.865 |
| nfcorpus / nomic | Near-domain (scifact queries) | 300 | 0.895 | 0.533 |
| nfcorpus / nomic | Near-domain (scidocs queries) | 300 | 0.970 | 0.896 |
| nfcorpus / nomic | Near-topic (relevant documents removed) | 323 | 0.676 | 0.607 |
| scidocs / nomic | FiQA | 300 | 0.920 | 0.988 |
| scidocs / nomic | Quora | 300 | 0.892 | 0.977 |
| scidocs / nomic | SQuAD | 300 | 0.936 | 0.980 |
| scidocs / nomic | Near-domain (scifact queries) | 300 | 0.902 | 0.899 |
| scidocs / nomic | Near-domain (nfcorpus queries) | 300 | 0.746 | 0.955 |
| scidocs / nomic | Near-topic (relevant documents removed) | 900 | 0.539 | 0.548 |

## B. Held-out calibrated operating point (threshold from the 100 calibration queries, evaluated on the evaluation queries)

| Run | Threshold | Calibration Hit@10 kept (ungated RRF reference) | Calibration queries passing | Calibration queries |
|---|---|---|---|---|
| scifact / nomic | -7.8563 | 87 of 88 | 99 | 100 |
| nfcorpus / nomic | -4.4114 | 69 of 70 | 94 | 100 |
| scidocs / nomic | -7.0933 | 55 of 56 | 99 | 100 |

### scifact / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| sufficiency (log-odds) (calibrated, threshold -7.8563) | 292/300 = 97.3% [94.8%, 98.6%] | 0.7054 | -0.0151 [-0.0279, -0.0050] | 252/300 = 84.0% [79.4%, 87.7%] | 234/300 = 78.0% [73.0%, 82.3%] | 228/300 = 76.0% [70.9%, 80.5%] | 62/300 = 20.7% [16.5%, 25.6%] | 165/300 = 55.0% [49.3%, 60.5%] | 37/300 = 12.3% [9.1%, 16.5%] |
| DocMind f* Hit@10 rule (0.60) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7135 | -0.0070 [-0.0167, +0.0000] | 180/300 = 60.0% [54.4%, 65.4%] | 108/300 = 36.0% [30.8%, 41.6%] | 114/300 = 38.0% [32.7%, 43.6%] | 44/300 = 14.7% [11.1%, 19.1%] | 96/300 = 32.0% [27.0%, 37.5%] | 2/300 = 0.7% [0.2%, 2.4%] |
| Max-sim calibrated, grid (0.60) | 298/300 = 99.3% [97.6%, 99.8%] | 0.7174 | -0.0031 [-0.0084, +0.0000] | 271/300 = 90.3% [86.5%, 93.2%] | 232/300 = 77.3% [72.3%, 81.7%] | 192/300 = 64.0% [58.4%, 69.2%] | 90/300 = 30.0% [25.1%, 35.4%] | 136/300 = 45.3% [39.8%, 51.0%] | 3/300 = 1.0% [0.3%, 2.9%] |

### nfcorpus / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| sufficiency (log-odds) (calibrated, threshold -4.4114) | 281/323 = 87.0% [82.9%, 90.2%] | 0.3190 | -0.0145 [-0.0242, -0.0068] | 285/300 = 95.0% [91.9%, 96.9%] | 277/300 = 92.3% [88.8%, 94.8%] | 263/300 = 87.7% [83.5%, 90.9%] | 226/300 = 75.3% [70.2%, 79.9%] | 282/300 = 94.0% [90.7%, 96.2%] | 90/323 = 27.9% [23.3%, 33.0%] |
| DocMind f* Hit@10 rule (0.55) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3344 | +0.0008 [-0.0003, +0.0024] | 153/300 = 51.0% [45.4%, 56.6%] | 82/300 = 27.3% [22.6%, 32.6%] | 52/300 = 17.3% [13.5%, 22.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 99/300 = 33.0% [27.9%, 38.5%] | 14/323 = 4.3% [2.6%, 7.1%] |
| Max-sim calibrated, grid (0.55) | 303/323 = 93.8% [90.6%, 96.0%] | 0.3276 | -0.0059 [-0.0141, -0.0009] | 206/300 = 68.7% [63.2%, 73.7%] | 164/300 = 54.7% [49.0%, 60.2%] | 93/300 = 31.0% [26.0%, 36.4%] | 1/300 = 0.3% [0.1%, 1.9%] | 125/300 = 41.7% [36.2%, 47.3%] | 24/323 = 7.4% [5.0%, 10.8%] |

### scidocs / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| sufficiency (log-odds) (calibrated, threshold -7.0933) | 888/900 = 98.7% [97.7%, 99.2%] | 0.1882 | -0.0021 [-0.0045, -0.0004] | 149/300 = 49.7% [44.0%, 55.3%] | 180/300 = 60.0% [54.4%, 65.4%] | 215/300 = 71.7% [66.3%, 76.5%] | 122/300 = 40.7% [35.3%, 46.3%] | 102/300 = 34.0% [28.9%, 39.5%] | 15/900 = 1.7% [1.0%, 2.7%] |
| DocMind f* Hit@10 rule (0.65) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1869 | -0.0033 [-0.0057, -0.0012] | 106/300 = 35.3% [30.1%, 40.9%] | 58/300 = 19.3% [15.3%, 24.2%] | 88/300 = 29.3% [24.5%, 34.7%] | 43/300 = 14.3% [10.8%, 18.8%] | 56/300 = 18.7% [14.7%, 23.5%] | 5/900 = 0.6% [0.2%, 1.3%] |
| Max-sim calibrated, grid (0.65) | 885/900 = 98.3% [97.3%, 99.0%] | 0.1881 | -0.0022 [-0.0043, -0.0004] | 256/300 = 85.3% [80.9%, 88.9%] | 235/300 = 78.3% [73.3%, 82.6%] | 245/300 = 81.7% [76.9%, 85.6%] | 88/300 = 29.3% [24.5%, 34.7%] | 196/300 = 65.3% [59.8%, 70.5%] | 18/900 = 2.0% [1.3%, 3.1%] |

## C. Matched retention (descriptive; thresholds of the score gates set on the evaluation queries)

The sufficiency (log-odds) and max-similarity thresholds are the highest observed evaluation-query values retaining at least as many answerable evaluation queries as DocMind keeps at its calibrated floor f* (Hit@10 rule) and at the default floor 0.50; DocMind rows are the actual floor lists.

#### Target: retention of DocMind f* (Hit@10 rule)

### scifact / nomic (retention target 299 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.60 | 299/300 = 99.7% [98.1%, 99.9%] | 0.7135 | -0.0070 [-0.0167, +0.0000] | 180/300 = 60.0% [54.4%, 65.4%] | 108/300 = 36.0% [30.8%, 41.6%] | 114/300 = 38.0% [32.7%, 43.6%] | 44/300 = 14.7% [11.1%, 19.1%] | 96/300 = 32.0% [27.0%, 37.5%] | 2/300 = 0.7% [0.2%, 2.4%] |
| Max-sim matched (0.5979) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7184 | -0.0021 [-0.0063, +0.0000] | 268/300 = 89.3% [85.3%, 92.3%] | 228/300 = 76.0% [70.9%, 80.5%] | 188/300 = 62.7% [57.1%, 67.9%] | 88/300 = 29.3% [24.5%, 34.7%] | 131/300 = 43.7% [38.2%, 49.3%] | 1/300 = 0.3% [0.1%, 1.9%] |
| sufficiency (log-odds) matched (-9.6235) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7172 | -0.0033 [-0.0100, +0.0000] | 209/300 = 69.7% [64.2%, 74.6%] | 201/300 = 67.0% [61.5%, 72.1%] | 202/300 = 67.3% [61.8%, 72.4%] | 35/300 = 11.7% [8.5%, 15.8%] | 95/300 = 31.7% [26.7%, 37.1%] | 7/300 = 2.3% [1.1%, 4.7%] |

### nfcorpus / nomic (retention target 315 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.55 | 315/323 = 97.5% [95.2%, 98.7%] | 0.3344 | +0.0008 [-0.0003, +0.0024] | 153/300 = 51.0% [45.4%, 56.6%] | 82/300 = 27.3% [22.6%, 32.6%] | 52/300 = 17.3% [13.5%, 22.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 99/300 = 33.0% [27.9%, 38.5%] | 14/323 = 4.3% [2.6%, 7.1%] |
| Max-sim matched (0.5013) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3316 | -0.0019 [-0.0048, +0.0000] | 45/300 = 15.0% [11.4%, 19.5%] | 45/300 = 15.0% [11.4%, 19.5%] | 10/300 = 3.3% [1.8%, 6.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 15/300 = 5.0% [3.1%, 8.1%] | 8/323 = 2.5% [1.3%, 4.8%] |
| sufficiency (log-odds) matched (-9.9948) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3324 | -0.0012 [-0.0031, +0.0000] | 191/300 = 63.7% [58.1%, 68.9%] | 218/300 = 72.7% [67.4%, 77.4%] | 209/300 = 69.7% [64.2%, 74.6%] | 64/300 = 21.3% [17.1%, 26.3%] | 189/300 = 63.0% [57.4%, 68.3%] | 26/323 = 8.0% [5.6%, 11.5%] |

### scidocs / nomic (retention target 896 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.65 | 896/900 = 99.6% [98.9%, 99.8%] | 0.1869 | -0.0033 [-0.0057, -0.0012] | 106/300 = 35.3% [30.1%, 40.9%] | 58/300 = 19.3% [15.3%, 24.2%] | 88/300 = 29.3% [24.5%, 34.7%] | 43/300 = 14.3% [10.8%, 18.8%] | 56/300 = 18.7% [14.7%, 23.5%] | 5/900 = 0.6% [0.2%, 1.3%] |
| Max-sim matched (0.6140) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1897 | -0.0005 [-0.0015, +0.0000] | 185/300 = 61.7% [56.1%, 67.0%] | 155/300 = 51.7% [46.0%, 57.3%] | 161/300 = 53.7% [48.0%, 59.2%] | 18/300 = 6.0% [3.8%, 9.3%] | 126/300 = 42.0% [36.6%, 47.7%] | 4/900 = 0.4% [0.2%, 1.1%] |
| sufficiency (log-odds) matched (-7.8480) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1900 | -0.0003 [-0.0007, +0.0000] | 125/300 = 41.7% [36.2%, 47.3%] | 155/300 = 51.7% [46.0%, 57.3%] | 200/300 = 66.7% [61.2%, 71.8%] | 100/300 = 33.3% [28.2%, 38.8%] | 86/300 = 28.7% [23.8%, 34.0%] | 5/900 = 0.6% [0.2%, 1.3%] |

#### Target: retention of DocMind default floor 0.50

### scifact / nomic (retention target 300 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 300/300 = 100.0% [98.7%, 100.0%] | 0.7183 | -0.0022 [-0.0058, +0.0001] | 13/300 = 4.3% [2.5%, 7.3%] | 11/300 = 3.7% [2.1%, 6.4%] | 2/300 = 0.7% [0.2%, 2.4%] | 7/300 = 2.3% [1.1%, 4.7%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] |
| Max-sim matched (0.5860) | 300/300 = 100.0% [98.7%, 100.0%] | 0.7206 | +0.0000 [+0.0000, +0.0000] | 251/300 = 83.7% [79.1%, 87.4%] | 208/300 = 69.3% [63.9%, 74.3%] | 159/300 = 53.0% [47.3%, 58.6%] | 76/300 = 25.3% [20.7%, 30.5%] | 94/300 = 31.3% [26.3%, 36.8%] | 1/300 = 0.3% [0.1%, 1.9%] |
| sufficiency (log-odds) matched (-10.0063) | 300/300 = 100.0% [98.7%, 100.0%] | 0.7206 | +0.0000 [+0.0000, +0.0000] | 194/300 = 64.7% [59.1%, 69.9%] | 193/300 = 64.3% [58.8%, 69.5%] | 193/300 = 64.3% [58.8%, 69.5%] | 33/300 = 11.0% [7.9%, 15.0%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/300 = 1.7% [0.7%, 3.8%] |

### nfcorpus / nomic (retention target 320 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 320/323 = 99.1% [97.3%, 99.7%] | 0.3333 | -0.0003 [-0.0008, +0.0000] | 32/300 = 10.7% [7.7%, 14.7%] | 22/300 = 7.3% [4.9%, 10.9%] | 5/300 = 1.7% [0.7%, 3.8%] | 0/300 = 0.0% [0.0%, 1.3%] | 12/300 = 4.0% [2.3%, 6.9%] | 4/323 = 1.2% [0.5%, 3.1%] |
| Max-sim matched (0.4813) | 320/323 = 99.1% [97.3%, 99.7%] | 0.3326 | -0.0009 [-0.0028, +0.0000] | 16/300 = 5.3% [3.3%, 8.5%] | 15/300 = 5.0% [3.1%, 8.1%] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 7/300 = 2.3% [1.1%, 4.7%] | 3/323 = 0.9% [0.3%, 2.7%] |
| sufficiency (log-odds) matched (-10.4658) | 320/323 = 99.1% [97.3%, 99.7%] | 0.3328 | -0.0008 [-0.0023, +0.0000] | 179/300 = 59.7% [54.0%, 65.1%] | 201/300 = 67.0% [61.5%, 72.1%] | 194/300 = 64.7% [59.1%, 69.9%] | 46/300 = 15.3% [11.7%, 19.8%] | 164/300 = 54.7% [49.0%, 60.2%] | 20/323 = 6.2% [4.0%, 9.4%] |

### scidocs / nomic (retention target 900 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 6/300 = 2.0% [0.9%, 4.3%] | 0/900 = 0.0% [0.0%, 0.4%] |
| Max-sim matched (0.5612) | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 45/300 = 15.0% [11.4%, 19.5%] | 42/300 = 14.0% [10.5%, 18.4%] | 27/300 = 9.0% [6.3%, 12.8%] | 0/300 = 0.0% [0.0%, 1.3%] | 40/300 = 13.3% [9.9%, 17.6%] | 0/900 = 0.0% [0.0%, 0.4%] |
| sufficiency (log-odds) matched (-9.8858) | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 54/300 = 18.0% [14.1%, 22.7%] | 102/300 = 34.0% [28.9%, 39.5%] | 152/300 = 50.7% [45.0%, 56.3%] | 32/300 = 10.7% [7.7%, 14.7%] | 35/300 = 11.7% [8.5%, 15.8%] | 0/900 = 0.0% [0.0%, 0.4%] |

## D. Complement check: max similarity, sufficiency and their rank average

AUROC of the answerable evaluation queries (positive) against the hardest negatives. 'Rank average' = the mean of the two scores' ranks pooled over positives and negatives of the comparison (ties averaged), then AUROC; no fitting, no threshold. Near-topic uses the same queries on both sides (with and without their judged documents).

| Collection | Negative group | Negatives | AUROC max dense similarity | AUROC sufficiency | AUROC rank average |
|---|---|---|---|---|---|
| scifact | Near-topic (relevant documents removed) | 300 | 0.693 | 0.716 | 0.737 |
| scifact | Near-domain (nfcorpus queries) | 300 | 0.935 | 0.669 | 0.846 |
| scifact | Near-domain (scidocs queries) | 300 | 0.976 | 0.924 | 0.971 |
| nfcorpus | Near-topic (relevant documents removed) | 323 | 0.607 | 0.676 | 0.664 |
| nfcorpus | Near-domain (scifact queries) | 300 | 0.533 | 0.895 | 0.757 |
| nfcorpus | Near-domain (scidocs queries) | 300 | 0.896 | 0.970 | 0.956 |
| scidocs | Near-topic (relevant documents removed) | 900 | 0.548 | 0.539 | 0.552 |
| scidocs | Near-domain (scifact queries) | 300 | 0.899 | 0.902 | 0.932 |
| scidocs | Near-domain (nfcorpus queries) | 300 | 0.955 | 0.746 | 0.886 |
