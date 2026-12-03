# Cross-encoder max-score gate

Produced by `paper/analysis/round5/cross_encoder_gate.py`. Every number below is computed by that script.

Input files:
- `paper/results/round5/sweep-scifact-all-minilm-latest-round4-refill.json`
- `paper/results/round5/sweep-nfcorpus-all-minilm-latest-round4-refill.json`
- `paper/results/round5/sweep-scidocs-all-minilm-latest-round4-refill.json`
- `paper/results/round5/sweep-scifact-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round5/sweep-nfcorpus-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round5/sweep-scidocs-nomic-embed-text-latest-round4-refill.json`
- `paper/analysis/round5/out/cache/ce_scores.jsonl`
- `paper/analysis/round5/out/cache/ce_timing.jsonl`
- `paper/analysis/round5/out/cache/ce_sample.json (only if present)`
- `data/benchmarks/<dataset>/corpus.jsonl`
- `data/benchmarks/<dataset>/qrels/test.tsv`
- `cross-encoder/ms-marco-MiniLM-L-6-v2 (local Hugging Face cache, loaded offline)`


**Score.** `cross-encoder/ms-marco-MiniLM-L-6-v2` (local cache, `local_files_only=True`, CPU, max length 512) scores (query, title + text) for each document in the top-10 of `refill_hybrid_no_floor` (the saved document list, up to 10 documents, possibly fewer or empty when the cutoff-0.3 hybrid already returns less); the confidence is the maximum score (an empty list scores −inf and is always rejected). Near-topic: the same list for the answerable evaluation query with its judged documents removed, no back-filling, so it has at most 10 documents (an empty remainder scores −inf). This is an approximation of the sweep's leave-relevant-out retrieval, which re-ran retrieval without the relevant chunks. Near-domain, Quora, SQuAD and FiQA groups are scored on their own lists. **Gate.** Return the ungated chunk RRF list when the score reaches the threshold, else an empty list (the max-similarity convention; the CE only decides the gate). **Threshold.** The 98% Hit@10 rule on the 100 calibration queries (reference: ungated RRF hits), highest observed calibration CE score; no training, so no cross-fitting. Bootstrap: 10,000 paired query resamples, seed 20261125. Scores are cached per (collection, embedder, group, qid); (query, document) pairs repeated across embedders are scored once.

## Timing (CPU, 4 threads; from the sidecar timing file of the scoring runs)

Timed on the first 50 pending queries of each sweep, then projected for the remaining uncached pairs. Pairs already scored for another embedder are not rescored, so later sweeps are shorter. A sweep restarted from a partly filled cache reports only its last invocation.

| Run | Timing probe (first 50 queries) | Remaining uncached pairs | Projected minutes for the rest | Measured minutes (probe + rest) |
|---|---|---|---|---|
| scifact / minilm | 480 pairs in 45.2s (10.6 pairs/s) | 10141 | 15.9 | 28.9 |
| nfcorpus / minilm | 479 pairs in 53.8s (8.9 pairs/s) | 9537 | 17.9 | 25.0 |
| scidocs / minilm | 500 pairs in 60.3s (8.3 pairs/s) | 21900 | 44.0 | 35.8 |
| scifact / nomic | 198 pairs in 14.5s (13.6 pairs/s) | 13180 | 16.1 | 20.5 |
| nfcorpus / nomic | 196 pairs in 18.5s (10.6 pairs/s) | 14007 | 22.1 | 22.5 |
| scidocs / nomic | 187 pairs in 13.7s (13.7 pairs/s) | 12467 | 15.2 | 16.1 |

## Empty lists (score -inf, always rejected)

Queries whose `refill_hybrid_no_floor` list is empty (for near-topic: empty after removing the judged documents):

| Run | Group | Empty lists / queries |
|---|---|---|
| scifact / minilm | Test (answerable) | 0/300 |
| scifact / minilm | Calibration | 0/100 |
| scifact / minilm | FiQA | 151/300 |
| scifact / minilm | Quora | 91/300 |
| scifact / minilm | SQuAD | 92/300 |
| scifact / minilm | Near-domain (nfcorpus queries) | 25/300 |
| scifact / minilm | Near-domain (scidocs queries) | 103/300 |
| scifact / minilm | Near-topic | 1/300 |
| nfcorpus / minilm | Test (answerable) | 12/323 |
| nfcorpus / minilm | Calibration | 3/100 |
| nfcorpus / minilm | FiQA | 188/300 |
| nfcorpus / minilm | Quora | 107/300 |
| nfcorpus / minilm | SQuAD | 121/300 |
| nfcorpus / minilm | Near-domain (scifact queries) | 4/300 |
| nfcorpus / minilm | Near-domain (scidocs queries) | 205/300 |
| nfcorpus / minilm | Near-topic | 30/323 |
| scidocs / minilm | Test (answerable) | 0/900 |
| scidocs / minilm | Calibration | 0/100 |
| scidocs / minilm | FiQA | 14/300 |
| scidocs / minilm | Quora | 10/300 |
| scidocs / minilm | SQuAD | 22/300 |
| scidocs / minilm | Near-domain (scifact queries) | 0/300 |
| scidocs / minilm | Near-domain (nfcorpus queries) | 14/300 |
| scidocs / minilm | Near-topic | 0/900 |
| scifact / nomic | Test (answerable) | 0/300 |
| scifact / nomic | Calibration | 0/100 |
| scifact / nomic | FiQA | 0/300 |
| scifact / nomic | Quora | 0/300 |
| scifact / nomic | SQuAD | 0/300 |
| scifact / nomic | Near-domain (nfcorpus queries) | 0/300 |
| scifact / nomic | Near-domain (scidocs queries) | 0/300 |
| scifact / nomic | Near-topic | 0/300 |
| nfcorpus / nomic | Test (answerable) | 0/323 |
| nfcorpus / nomic | Calibration | 0/100 |
| nfcorpus / nomic | FiQA | 0/300 |
| nfcorpus / nomic | Quora | 0/300 |
| nfcorpus / nomic | SQuAD | 0/300 |
| nfcorpus / nomic | Near-domain (scifact queries) | 0/300 |
| nfcorpus / nomic | Near-domain (scidocs queries) | 0/300 |
| nfcorpus / nomic | Near-topic | 10/323 |
| scidocs / nomic | Test (answerable) | 0/900 |
| scidocs / nomic | Calibration | 0/100 |
| scidocs / nomic | FiQA | 0/300 |
| scidocs / nomic | Quora | 0/300 |
| scidocs / nomic | SQuAD | 0/300 |
| scidocs / nomic | Near-domain (scifact queries) | 0/300 |
| scidocs / nomic | Near-domain (nfcorpus queries) | 0/300 |
| scidocs / nomic | Near-topic | 0/900 |

## A. AUROC: answerable evaluation queries (positive) against each negative group

| Run | Negative group | Negatives | AUROC cross-encoder | AUROC max dense similarity |
|---|---|---|---|---|
| scifact / minilm | FiQA | 300 | 0.997 | 0.998 |
| scifact / minilm | Quora | 300 | 0.990 | 0.988 |
| scifact / minilm | SQuAD | 300 | 0.984 | 0.968 |
| scifact / minilm | Near-domain (nfcorpus queries) | 300 | 0.878 | 0.898 |
| scifact / minilm | Near-domain (scidocs queries) | 300 | 0.987 | 0.987 |
| scifact / minilm | Near-topic (relevant documents removed) | 300 | 0.706 | 0.650 |
| nfcorpus / minilm | FiQA | 300 | 0.971 | 0.953 |
| nfcorpus / minilm | Quora | 300 | 0.947 | 0.917 |
| nfcorpus / minilm | SQuAD | 300 | 0.948 | 0.891 |
| nfcorpus / minilm | Near-domain (scifact queries) | 300 | 0.756 | 0.610 |
| nfcorpus / minilm | Near-domain (scidocs queries) | 300 | 0.966 | 0.956 |
| nfcorpus / minilm | Near-topic (relevant documents removed) | 323 | 0.670 | 0.587 |
| scidocs / minilm | FiQA | 300 | 0.983 | 0.986 |
| scidocs / minilm | Quora | 300 | 0.948 | 0.975 |
| scidocs / minilm | SQuAD | 300 | 0.978 | 0.981 |
| scidocs / minilm | Near-domain (scifact queries) | 300 | 0.928 | 0.912 |
| scidocs / minilm | Near-domain (nfcorpus queries) | 300 | 0.893 | 0.933 |
| scidocs / minilm | Near-topic (relevant documents removed) | 900 | 0.545 | 0.547 |
| scifact / nomic | FiQA | 300 | 0.997 | 0.998 |
| scifact / nomic | Quora | 300 | 0.989 | 0.990 |
| scifact / nomic | SQuAD | 300 | 0.983 | 0.978 |
| scifact / nomic | Near-domain (nfcorpus queries) | 300 | 0.874 | 0.935 |
| scifact / nomic | Near-domain (scidocs queries) | 300 | 0.983 | 0.976 |
| scifact / nomic | Near-topic (relevant documents removed) | 300 | 0.705 | 0.693 |
| nfcorpus / nomic | FiQA | 300 | 0.991 | 0.939 |
| nfcorpus / nomic | Quora | 300 | 0.968 | 0.907 |
| nfcorpus / nomic | SQuAD | 300 | 0.968 | 0.865 |
| nfcorpus / nomic | Near-domain (scifact queries) | 300 | 0.761 | 0.533 |
| nfcorpus / nomic | Near-domain (scidocs queries) | 300 | 0.979 | 0.896 |
| nfcorpus / nomic | Near-topic (relevant documents removed) | 323 | 0.669 | 0.607 |
| scidocs / nomic | FiQA | 300 | 0.984 | 0.988 |
| scidocs / nomic | Quora | 300 | 0.948 | 0.977 |
| scidocs / nomic | SQuAD | 300 | 0.978 | 0.980 |
| scidocs / nomic | Near-domain (scifact queries) | 300 | 0.931 | 0.899 |
| scidocs / nomic | Near-domain (nfcorpus queries) | 300 | 0.896 | 0.955 |
| scidocs / nomic | Near-topic (relevant documents removed) | 900 | 0.545 | 0.548 |

## B. Held-out calibrated operating point (threshold from the 100 calibration queries, evaluated on the evaluation queries)

| Run | Threshold | Calibration Hit@10 kept (ungated RRF reference) | Calibration queries passing | Calibration queries |
|---|---|---|---|---|
| scifact / minilm | -4.4232 | 84 of 85 | 96 | 100 |
| nfcorpus / minilm | -6.5201 | 67 of 68 | 89 | 100 |
| scidocs / minilm | -3.8542 | 58 of 59 | 97 | 100 |
| scifact / nomic | -5.7046 | 87 of 88 | 98 | 100 |
| nfcorpus / nomic | -5.8234 | 69 of 70 | 93 | 100 |
| scidocs / nomic | -1.2376 | 55 of 56 | 87 | 100 |

### scifact / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| cross-encoder (calibrated, threshold -4.4232) | 287/300 = 95.7% [92.7%, 97.5%] | 0.6752 | -0.0167 [-0.0333, -0.0033] | 295/300 = 98.3% [96.2%, 99.3%] | 277/300 = 92.3% [88.8%, 94.8%] | 274/300 = 91.3% [87.6%, 94.0%] | 139/300 = 46.3% [40.8%, 52.0%] | 274/300 = 91.3% [87.6%, 94.0%] | 23/300 = 7.7% [5.2%, 11.2%] |
| DocMind f* Hit@10 rule (0.40) | 299/300 = 99.7% [98.1%, 99.9%] | 0.6878 | -0.0041 [-0.0140, +0.0036] | 190/300 = 63.3% [57.7%, 68.6%] | 121/300 = 40.3% [34.9%, 46.0%] | 137/300 = 45.7% [40.1%, 51.3%] | 52/300 = 17.3% [13.5%, 22.0%] | 170/300 = 56.7% [51.0%, 62.2%] | 7/300 = 2.3% [1.1%, 4.7%] |
| Max-sim calibrated, grid (0.40) | 295/300 = 98.3% [96.2%, 99.3%] | 0.6865 | -0.0054 [-0.0142, +0.0000] | 291/300 = 97.0% [94.4%, 98.4%] | 263/300 = 87.7% [83.5%, 90.9%] | 240/300 = 80.0% [75.1%, 84.1%] | 119/300 = 39.7% [34.3%, 45.3%] | 248/300 = 82.7% [78.0%, 86.5%] | 13/300 = 4.3% [2.5%, 7.3%] |

### nfcorpus / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| cross-encoder (calibrated, threshold -6.5201) | 298/323 = 92.3% [88.8%, 94.7%] | 0.3254 | -0.0024 [-0.0061, -0.0001] | 292/300 = 97.3% [94.8%, 98.6%] | 266/300 = 88.7% [84.6%, 91.8%] | 270/300 = 90.0% [86.1%, 92.9%] | 68/300 = 22.7% [18.3%, 27.7%] | 281/300 = 93.7% [90.3%, 95.9%] | 62/323 = 19.2% [15.3%, 23.8%] |
| DocMind f* Hit@10 rule (0.35) | 310/323 = 96.0% [93.2%, 97.6%] | 0.3242 | -0.0037 [-0.0087, +0.0007] | 195/300 = 65.0% [59.4%, 70.2%] | 121/300 = 40.3% [34.9%, 46.0%] | 142/300 = 47.3% [41.8%, 53.0%] | 14/300 = 4.7% [2.8%, 7.7%] | 217/300 = 72.3% [67.0%, 77.1%] | 27/323 = 8.4% [5.8%, 11.9%] |
| Max-sim calibrated, grid (none) | 323/323 = 100.0% [98.8%, 100.0%] | 0.3279 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/323 = 0.0% [0.0%, 1.2%] |

### scidocs / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| cross-encoder (calibrated, threshold -3.8542) | 873/900 = 97.0% [95.7%, 97.9%] | 0.1932 | -0.0039 [-0.0066, -0.0016] | 271/300 = 90.3% [86.5%, 93.2%] | 221/300 = 73.7% [68.4%, 78.3%] | 262/300 = 87.3% [83.1%, 90.6%] | 165/300 = 55.0% [49.3%, 60.5%] | 176/300 = 58.7% [53.0%, 64.1%] | 40/900 = 4.4% [3.3%, 6.0%] |
| DocMind f* Hit@10 rule (0.40) | 898/900 = 99.8% [99.2%, 99.9%] | 0.1965 | -0.0006 [-0.0019, +0.0006] | 85/300 = 28.3% [23.5%, 33.7%] | 48/300 = 16.0% [12.3%, 20.6%] | 70/300 = 23.3% [18.9%, 28.4%] | 34/300 = 11.3% [8.2%, 15.4%] | 39/300 = 13.0% [9.7%, 17.3%] | 2/900 = 0.2% [0.1%, 0.8%] |
| Max-sim calibrated, grid (0.50) | 854/900 = 94.9% [93.2%, 96.1%] | 0.1903 | -0.0067 [-0.0107, -0.0034] | 284/300 = 94.7% [91.5%, 96.7%] | 269/300 = 89.7% [85.7%, 92.6%] | 276/300 = 92.0% [88.4%, 94.6%] | 200/300 = 66.7% [61.2%, 71.8%] | 230/300 = 76.7% [71.6%, 81.1%] | 57/900 = 6.3% [4.9%, 8.1%] |

### scifact / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| cross-encoder (calibrated, threshold -5.7046) | 294/300 = 98.0% [95.7%, 99.1%] | 0.7139 | -0.0067 [-0.0167, +0.0000] | 293/300 = 97.7% [95.3%, 98.9%] | 255/300 = 85.0% [80.5%, 88.6%] | 257/300 = 85.7% [81.2%, 89.2%] | 102/300 = 34.0% [28.9%, 39.5%] | 234/300 = 78.0% [73.0%, 82.3%] | 12/300 = 4.0% [2.3%, 6.9%] |
| DocMind f* Hit@10 rule (0.60) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7135 | -0.0070 [-0.0167, +0.0000] | 180/300 = 60.0% [54.4%, 65.4%] | 108/300 = 36.0% [30.8%, 41.6%] | 114/300 = 38.0% [32.7%, 43.6%] | 44/300 = 14.7% [11.1%, 19.1%] | 96/300 = 32.0% [27.0%, 37.5%] | 2/300 = 0.7% [0.2%, 2.4%] |
| Max-sim calibrated, grid (0.60) | 298/300 = 99.3% [97.6%, 99.8%] | 0.7174 | -0.0031 [-0.0084, +0.0000] | 271/300 = 90.3% [86.5%, 93.2%] | 232/300 = 77.3% [72.3%, 81.7%] | 192/300 = 64.0% [58.4%, 69.2%] | 90/300 = 30.0% [25.1%, 35.4%] | 136/300 = 45.3% [39.8%, 51.0%] | 3/300 = 1.0% [0.3%, 2.9%] |

### nfcorpus / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| cross-encoder (calibrated, threshold -5.8234) | 294/323 = 91.0% [87.4%, 93.7%] | 0.3268 | -0.0067 [-0.0129, -0.0019] | 293/300 = 97.7% [95.3%, 98.9%] | 276/300 = 92.0% [88.4%, 94.6%] | 271/300 = 90.3% [86.5%, 93.2%] | 84/300 = 28.0% [23.2%, 33.3%] | 282/300 = 94.0% [90.7%, 96.2%] | 65/323 = 20.1% [16.1%, 24.8%] |
| DocMind f* Hit@10 rule (0.55) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3344 | +0.0008 [-0.0003, +0.0024] | 153/300 = 51.0% [45.4%, 56.6%] | 82/300 = 27.3% [22.6%, 32.6%] | 52/300 = 17.3% [13.5%, 22.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 99/300 = 33.0% [27.9%, 38.5%] | 14/323 = 4.3% [2.6%, 7.1%] |
| Max-sim calibrated, grid (0.55) | 303/323 = 93.8% [90.6%, 96.0%] | 0.3276 | -0.0059 [-0.0141, -0.0009] | 206/300 = 68.7% [63.2%, 73.7%] | 164/300 = 54.7% [49.0%, 60.2%] | 93/300 = 31.0% [26.0%, 36.4%] | 1/300 = 0.3% [0.1%, 1.9%] | 125/300 = 41.7% [36.2%, 47.3%] | 24/323 = 7.4% [5.0%, 10.8%] |

### scidocs / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| cross-encoder (calibrated, threshold -1.2376) | 806/900 = 89.6% [87.4%, 91.4%] | 0.1769 | -0.0134 [-0.0184, -0.0089] | 289/300 = 96.3% [93.6%, 97.9%] | 263/300 = 87.7% [83.5%, 90.9%] | 286/300 = 95.3% [92.3%, 97.2%] | 241/300 = 80.3% [75.5%, 84.4%] | 217/300 = 72.3% [67.0%, 77.1%] | 126/900 = 14.0% [11.9%, 16.4%] |
| DocMind f* Hit@10 rule (0.65) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1869 | -0.0033 [-0.0057, -0.0012] | 106/300 = 35.3% [30.1%, 40.9%] | 58/300 = 19.3% [15.3%, 24.2%] | 88/300 = 29.3% [24.5%, 34.7%] | 43/300 = 14.3% [10.8%, 18.8%] | 56/300 = 18.7% [14.7%, 23.5%] | 5/900 = 0.6% [0.2%, 1.3%] |
| Max-sim calibrated, grid (0.65) | 885/900 = 98.3% [97.3%, 99.0%] | 0.1881 | -0.0022 [-0.0043, -0.0004] | 256/300 = 85.3% [80.9%, 88.9%] | 235/300 = 78.3% [73.3%, 82.6%] | 245/300 = 81.7% [76.9%, 85.6%] | 88/300 = 29.3% [24.5%, 34.7%] | 196/300 = 65.3% [59.8%, 70.5%] | 18/900 = 2.0% [1.3%, 3.1%] |

## C. Matched retention (descriptive; thresholds of the score gates set on the evaluation queries)

The cross-encoder and max-similarity thresholds are the highest observed evaluation-query values retaining at least as many answerable evaluation queries as DocMind keeps at its calibrated floor f* (Hit@10 rule) and at the default floor 0.50; DocMind rows are the actual floor lists.

#### Target: retention of DocMind f* (Hit@10 rule)

### scifact / minilm (retention target 299 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.40 | 299/300 = 99.7% [98.1%, 99.9%] | 0.6878 | -0.0041 [-0.0140, +0.0036] | 190/300 = 63.3% [57.7%, 68.6%] | 121/300 = 40.3% [34.9%, 46.0%] | 137/300 = 45.7% [40.1%, 51.3%] | 52/300 = 17.3% [13.5%, 22.0%] | 170/300 = 56.7% [51.0%, 62.2%] | 7/300 = 2.3% [1.1%, 4.7%] |
| Max-sim matched (0.3441) | 299/300 = 99.7% [98.1%, 99.9%] | 0.6919 | +0.0000 [+0.0000, +0.0000] | 277/300 = 92.3% [88.8%, 94.8%] | 226/300 = 75.3% [70.2%, 79.9%] | 200/300 = 66.7% [61.2%, 71.8%] | 72/300 = 24.0% [19.5%, 29.1%] | 206/300 = 68.7% [63.2%, 73.7%] | 5/300 = 1.7% [0.7%, 3.8%] |
| cross-encoder matched (-7.8535) | 299/300 = 99.7% [98.1%, 99.9%] | 0.6919 | +0.0000 [+0.0000, +0.0000] | 279/300 = 93.0% [89.5%, 95.4%] | 221/300 = 73.7% [68.4%, 78.3%] | 232/300 = 77.3% [72.3%, 81.7%] | 61/300 = 20.3% [16.2%, 25.2%] | 219/300 = 73.0% [67.7%, 77.7%] | 5/300 = 1.7% [0.7%, 3.8%] |

### nfcorpus / minilm (retention target 310 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.35 | 310/323 = 96.0% [93.2%, 97.6%] | 0.3242 | -0.0037 [-0.0087, +0.0007] | 195/300 = 65.0% [59.4%, 70.2%] | 121/300 = 40.3% [34.9%, 46.0%] | 142/300 = 47.3% [41.8%, 53.0%] | 14/300 = 4.7% [2.8%, 7.7%] | 217/300 = 72.3% [67.0%, 77.1%] | 27/323 = 8.4% [5.8%, 11.9%] |
| Max-sim matched (0.2285) | 310/323 = 96.0% [93.2%, 97.6%] | 0.3279 | +0.0000 [+0.0000, +0.0000] | 158/300 = 52.7% [47.0%, 58.2%] | 138/300 = 46.0% [40.4%, 51.7%] | 88/300 = 29.3% [24.5%, 34.7%] | 1/300 = 0.3% [0.1%, 1.9%] | 187/300 = 62.3% [56.7%, 67.6%] | 15/323 = 4.6% [2.8%, 7.5%] |
| cross-encoder matched (-9.1152) | 310/323 = 96.0% [93.2%, 97.6%] | 0.3279 | +0.0000 [+0.0000, +0.0000] | 268/300 = 89.3% [85.3%, 92.3%] | 201/300 = 67.0% [61.5%, 72.1%] | 214/300 = 71.3% [66.0%, 76.2%] | 16/300 = 5.3% [3.3%, 8.5%] | 256/300 = 85.3% [80.9%, 88.9%] | 34/323 = 10.5% [7.6%, 14.3%] |

### scidocs / minilm (retention target 898 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.40 | 898/900 = 99.8% [99.2%, 99.9%] | 0.1965 | -0.0006 [-0.0019, +0.0006] | 85/300 = 28.3% [23.5%, 33.7%] | 48/300 = 16.0% [12.3%, 20.6%] | 70/300 = 23.3% [18.9%, 28.4%] | 34/300 = 11.3% [8.2%, 15.4%] | 39/300 = 13.0% [9.7%, 17.3%] | 2/900 = 0.2% [0.1%, 0.8%] |
| Max-sim matched (0.3830) | 898/900 = 99.8% [99.2%, 99.9%] | 0.1967 | -0.0004 [-0.0011, +0.0000] | 178/300 = 59.3% [53.7%, 64.7%] | 138/300 = 46.0% [40.4%, 51.7%] | 155/300 = 51.7% [46.0%, 57.3%] | 30/300 = 10.0% [7.1%, 13.9%] | 95/300 = 31.7% [26.7%, 37.1%] | 3/900 = 0.3% [0.1%, 1.0%] |
| cross-encoder matched (-7.7879) | 898/900 = 99.8% [99.2%, 99.9%] | 0.1967 | -0.0004 [-0.0011, +0.0000] | 162/300 = 54.0% [48.3%, 59.6%] | 118/300 = 39.3% [34.0%, 45.0%] | 176/300 = 58.7% [53.0%, 64.1%] | 31/300 = 10.3% [7.4%, 14.3%] | 61/300 = 20.3% [16.2%, 25.2%] | 6/900 = 0.7% [0.3%, 1.4%] |

### scifact / nomic (retention target 299 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.60 | 299/300 = 99.7% [98.1%, 99.9%] | 0.7135 | -0.0070 [-0.0167, +0.0000] | 180/300 = 60.0% [54.4%, 65.4%] | 108/300 = 36.0% [30.8%, 41.6%] | 114/300 = 38.0% [32.7%, 43.6%] | 44/300 = 14.7% [11.1%, 19.1%] | 96/300 = 32.0% [27.0%, 37.5%] | 2/300 = 0.7% [0.2%, 2.4%] |
| Max-sim matched (0.5979) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7184 | -0.0021 [-0.0063, +0.0000] | 268/300 = 89.3% [85.3%, 92.3%] | 228/300 = 76.0% [70.9%, 80.5%] | 188/300 = 62.7% [57.1%, 67.9%] | 88/300 = 29.3% [24.5%, 34.7%] | 131/300 = 43.7% [38.2%, 49.3%] | 1/300 = 0.3% [0.1%, 1.9%] |
| cross-encoder matched (-7.1996) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7206 | +0.0000 [+0.0000, +0.0000] | 275/300 = 91.7% [88.0%, 94.3%] | 215/300 = 71.7% [66.3%, 76.5%] | 236/300 = 78.7% [73.7%, 82.9%] | 57/300 = 19.0% [15.0%, 23.8%] | 186/300 = 62.0% [56.4%, 67.3%] | 3/300 = 1.0% [0.3%, 2.9%] |

### nfcorpus / nomic (retention target 315 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.55 | 315/323 = 97.5% [95.2%, 98.7%] | 0.3344 | +0.0008 [-0.0003, +0.0024] | 153/300 = 51.0% [45.4%, 56.6%] | 82/300 = 27.3% [22.6%, 32.6%] | 52/300 = 17.3% [13.5%, 22.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 99/300 = 33.0% [27.9%, 38.5%] | 14/323 = 4.3% [2.6%, 7.1%] |
| Max-sim matched (0.5013) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3316 | -0.0019 [-0.0048, +0.0000] | 45/300 = 15.0% [11.4%, 19.5%] | 45/300 = 15.0% [11.4%, 19.5%] | 10/300 = 3.3% [1.8%, 6.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 15/300 = 5.0% [3.1%, 8.1%] | 8/323 = 2.5% [1.3%, 4.8%] |
| cross-encoder matched (-8.2624) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3334 | -0.0001 [-0.0003, +0.0000] | 270/300 = 90.0% [86.1%, 92.9%] | 216/300 = 72.0% [66.7%, 76.8%] | 220/300 = 73.3% [68.1%, 78.0%] | 18/300 = 6.0% [3.8%, 9.3%] | 243/300 = 81.0% [76.2%, 85.0%] | 22/323 = 6.8% [4.5%, 10.1%] |

### scidocs / nomic (retention target 896 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.65 | 896/900 = 99.6% [98.9%, 99.8%] | 0.1869 | -0.0033 [-0.0057, -0.0012] | 106/300 = 35.3% [30.1%, 40.9%] | 58/300 = 19.3% [15.3%, 24.2%] | 88/300 = 29.3% [24.5%, 34.7%] | 43/300 = 14.3% [10.8%, 18.8%] | 56/300 = 18.7% [14.7%, 23.5%] | 5/900 = 0.6% [0.2%, 1.3%] |
| Max-sim matched (0.6140) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1897 | -0.0005 [-0.0015, +0.0000] | 185/300 = 61.7% [56.1%, 67.0%] | 155/300 = 51.7% [46.0%, 57.3%] | 161/300 = 53.7% [48.0%, 59.2%] | 18/300 = 6.0% [3.8%, 9.3%] | 126/300 = 42.0% [36.6%, 47.7%] | 4/900 = 0.4% [0.2%, 1.1%] |
| cross-encoder matched (-6.0903) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1901 | -0.0001 [-0.0004, +0.0000] | 215/300 = 71.7% [66.3%, 76.5%] | 156/300 = 52.0% [46.4%, 57.6%] | 219/300 = 73.0% [67.7%, 77.7%] | 78/300 = 26.0% [21.4%, 31.2%] | 99/300 = 33.0% [27.9%, 38.5%] | 7/900 = 0.8% [0.4%, 1.6%] |

#### Target: retention of DocMind default floor 0.50

### scifact / minilm (retention target 289 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 289/300 = 96.3% [93.6%, 97.9%] | 0.6445 | -0.0474 [-0.0696, -0.0273] | 193/300 = 64.3% [58.8%, 69.5%] | 129/300 = 43.0% [37.5%, 48.7%] | 150/300 = 50.0% [44.4%, 55.6%] | 64/300 = 21.3% [17.1%, 26.3%] | 195/300 = 65.0% [59.4%, 70.2%] | 20/300 = 6.7% [4.4%, 10.1%] |
| Max-sim matched (0.4264) | 289/300 = 96.3% [93.6%, 97.9%] | 0.6798 | -0.0121 [-0.0245, -0.0021] | 293/300 = 97.7% [95.3%, 98.9%] | 273/300 = 91.0% [87.2%, 93.7%] | 253/300 = 84.3% [79.8%, 88.0%] | 145/300 = 48.3% [42.7%, 54.0%] | 266/300 = 88.7% [84.6%, 91.8%] | 21/300 = 7.0% [4.6%, 10.5%] |
| cross-encoder matched (-4.5648) | 289/300 = 96.3% [93.6%, 97.9%] | 0.6752 | -0.0167 [-0.0333, -0.0033] | 295/300 = 98.3% [96.2%, 99.3%] | 276/300 = 92.0% [88.4%, 94.6%] | 273/300 = 91.0% [87.2%, 93.7%] | 138/300 = 46.0% [40.4%, 51.7%] | 273/300 = 91.0% [87.2%, 93.7%] | 20/300 = 6.7% [4.4%, 10.1%] |

### nfcorpus / minilm (retention target 298 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 298/323 = 92.3% [88.8%, 94.7%] | 0.3192 | -0.0087 [-0.0189, +0.0008] | 199/300 = 66.3% [60.8%, 71.4%] | 134/300 = 44.7% [39.1%, 50.3%] | 160/300 = 53.3% [47.7%, 58.9%] | 126/300 = 42.0% [36.6%, 47.7%] | 230/300 = 76.7% [71.6%, 81.1%] | 53/323 = 16.4% [12.8%, 20.8%] |
| Max-sim matched (0.2758) | 298/323 = 92.3% [88.8%, 94.7%] | 0.3216 | -0.0063 [-0.0139, -0.0009] | 242/300 = 80.7% [75.8%, 84.7%] | 204/300 = 68.0% [62.5%, 73.0%] | 164/300 = 54.7% [49.0%, 60.2%] | 6/300 = 2.0% [0.9%, 4.3%] | 238/300 = 79.3% [74.4%, 83.5%] | 31/323 = 9.6% [6.8%, 13.3%] |
| cross-encoder matched (-6.4488) | 298/323 = 92.3% [88.8%, 94.7%] | 0.3254 | -0.0024 [-0.0061, -0.0001] | 292/300 = 97.3% [94.8%, 98.6%] | 267/300 = 89.0% [85.0%, 92.1%] | 271/300 = 90.3% [86.5%, 93.2%] | 69/300 = 23.0% [18.6%, 28.1%] | 281/300 = 93.7% [90.3%, 95.9%] | 63/323 = 19.5% [15.6%, 24.2%] |

### scidocs / minilm (retention target 891 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 891/900 = 99.0% [98.1%, 99.5%] | 0.1901 | -0.0069 [-0.0104, -0.0036] | 111/300 = 37.0% [31.7%, 42.6%] | 61/300 = 20.3% [16.2%, 25.2%] | 96/300 = 32.0% [27.0%, 37.5%] | 126/300 = 42.0% [36.6%, 47.7%] | 61/300 = 20.3% [16.2%, 25.2%] | 13/900 = 1.4% [0.8%, 2.5%] |
| Max-sim matched (0.4337) | 891/900 = 99.0% [98.1%, 99.5%] | 0.1964 | -0.0007 [-0.0017, +0.0000] | 240/300 = 80.0% [75.1%, 84.1%] | 206/300 = 68.7% [63.2%, 73.7%] | 225/300 = 75.0% [69.8%, 79.6%] | 108/300 = 36.0% [30.8%, 41.6%] | 149/300 = 49.7% [44.0%, 55.3%] | 13/900 = 1.4% [0.8%, 2.5%] |
| cross-encoder matched (-5.3759) | 891/900 = 99.0% [98.1%, 99.5%] | 0.1949 | -0.0021 [-0.0045, -0.0003] | 243/300 = 81.0% [76.2%, 85.0%] | 189/300 = 63.0% [57.4%, 68.3%] | 244/300 = 81.3% [76.5%, 85.3%] | 110/300 = 36.7% [31.4%, 42.3%] | 134/300 = 44.7% [39.1%, 50.3%] | 15/900 = 1.7% [1.0%, 2.7%] |

### scifact / nomic (retention target 300 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 300/300 = 100.0% [98.7%, 100.0%] | 0.7183 | -0.0022 [-0.0058, +0.0001] | 13/300 = 4.3% [2.5%, 7.3%] | 11/300 = 3.7% [2.1%, 6.4%] | 2/300 = 0.7% [0.2%, 2.4%] | 7/300 = 2.3% [1.1%, 4.7%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] |
| Max-sim matched (0.5860) | 300/300 = 100.0% [98.7%, 100.0%] | 0.7206 | +0.0000 [+0.0000, +0.0000] | 251/300 = 83.7% [79.1%, 87.4%] | 208/300 = 69.3% [63.9%, 74.3%] | 159/300 = 53.0% [47.3%, 58.6%] | 76/300 = 25.3% [20.7%, 30.5%] | 94/300 = 31.3% [26.3%, 36.8%] | 1/300 = 0.3% [0.1%, 1.9%] |
| cross-encoder matched (-7.4693) | 300/300 = 100.0% [98.7%, 100.0%] | 0.7206 | +0.0000 [+0.0000, +0.0000] | 273/300 = 91.0% [87.2%, 93.7%] | 211/300 = 70.3% [64.9%, 75.2%] | 226/300 = 75.3% [70.2%, 79.9%] | 52/300 = 17.3% [13.5%, 22.0%] | 181/300 = 60.3% [54.7%, 65.7%] | 2/300 = 0.7% [0.2%, 2.4%] |

### nfcorpus / nomic (retention target 320 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 320/323 = 99.1% [97.3%, 99.7%] | 0.3333 | -0.0003 [-0.0008, +0.0000] | 32/300 = 10.7% [7.7%, 14.7%] | 22/300 = 7.3% [4.9%, 10.9%] | 5/300 = 1.7% [0.7%, 3.8%] | 0/300 = 0.0% [0.0%, 1.3%] | 12/300 = 4.0% [2.3%, 6.9%] | 4/323 = 1.2% [0.5%, 3.1%] |
| Max-sim matched (0.4813) | 320/323 = 99.1% [97.3%, 99.7%] | 0.3326 | -0.0009 [-0.0028, +0.0000] | 16/300 = 5.3% [3.3%, 8.5%] | 15/300 = 5.0% [3.1%, 8.1%] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 7/300 = 2.3% [1.1%, 4.7%] | 3/323 = 0.9% [0.3%, 2.7%] |
| cross-encoder matched (-9.3384) | 320/323 = 99.1% [97.3%, 99.7%] | 0.3335 | +0.0000 [+0.0000, +0.0000] | 242/300 = 80.7% [75.8%, 84.7%] | 169/300 = 56.3% [50.7%, 61.8%] | 183/300 = 61.0% [55.4%, 66.3%] | 8/300 = 2.7% [1.4%, 5.2%] | 192/300 = 64.0% [58.4%, 69.2%] | 13/323 = 4.0% [2.4%, 6.8%] |

### scidocs / nomic (retention target 900 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 6/300 = 2.0% [0.9%, 4.3%] | 0/900 = 0.0% [0.0%, 0.4%] |
| Max-sim matched (0.5612) | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 45/300 = 15.0% [11.4%, 19.5%] | 42/300 = 14.0% [10.5%, 18.4%] | 27/300 = 9.0% [6.3%, 12.8%] | 0/300 = 0.0% [0.0%, 1.3%] | 40/300 = 13.3% [9.9%, 17.6%] | 0/900 = 0.0% [0.0%, 0.4%] |
| cross-encoder matched (-11.0642) | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 4/300 = 1.3% [0.5%, 3.4%] | 3/300 = 1.0% [0.3%, 2.9%] | 4/300 = 1.3% [0.5%, 3.4%] | 0/300 = 0.0% [0.0%, 1.3%] | 1/300 = 0.3% [0.1%, 1.9%] | 0/900 = 0.0% [0.0%, 0.4%] |
