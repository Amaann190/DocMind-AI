# Rejection of negative query groups

Produced by `paper/analysis/round5/negatives.py`. Every number below is computed by that script.

Input files:
- `paper/results/round5/sweep-scifact-all-minilm-latest-round4-refill.json`
- `paper/results/round5/sweep-nfcorpus-all-minilm-latest-round4-refill.json`
- `paper/results/round5/sweep-scidocs-all-minilm-latest-round4-refill.json`
- `paper/results/round5/sweep-scifact-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round5/sweep-nfcorpus-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round5/sweep-scidocs-nomic-embed-text-latest-round4-refill.json`
- `data/benchmarks/<dataset>/qrels/*.tsv`


Rejection = empty result list (DocMind floor) or gate closed (max-similarity gate). Wilson 95% intervals. Each negative group holds 300 queries (FiQA is the `offtopic` group of the sweep). Near-topic = the answerable evaluation queries with their judged documents' chunks removed (`near_topic` signals; DocMind rejects when no keyword evidence remains and the remaining max dense similarity is below max(0.3, floor); max-sim rejects below its threshold). The near-domain groups are test queries of the other two collections run against this collection's index; they are not checked for answerability, so some may be answerable in the target corpus (see the overlap indicator in section 3). Gates: DocMind at the default floor 0.50; DocMind at the calibrated floor f* of the Hit@10 rule and of the quality-bounded rule (round-four rules on the 100 calibration queries, `none` = cutoff 0.3 only); the max-similarity gate calibrated with the same 98% Hit@10 rule (reference: ungated chunk RRF), on the grid {0.35,..,0.70} and continuous in [0.35, 0.70] (thresholds = calibration max-sim values; `none` = gate off, nothing rejected). nDCG@10 delta intervals: 10,000 paired query resamples, percentile 95%, seed 20261125, thresholds fixed; DocMind lists are the saved grid lists (exact), the max-sim gate returns the ungated RRF list.

## 1. Check: emulated floor decision against the saved lists

For every group of every sweep (test, calibration, FiQA, the four new negative groups and the FiQA training group) emptiness at the cutoff-only config and at the eight floors is predicted from the saved max dense similarity and the keyword flag (`gates_symmetric.emulate`) and compared with the saved lists.

| Run | Query × config pairs | Binding pairs (max-sim below threshold) | Mismatches |
|---|---|---|---|
| scifact / minilm | 19800 | 14803 | 0 |
| nfcorpus / minilm | 20007 | 16146 | 0 |
| scidocs / minilm | 25200 | 13516 | 0 |
| scifact / nomic | 19800 | 5182 | 0 |
| nfcorpus / nomic | 20007 | 5979 | 0 |
| scidocs / nomic | 25200 | 3934 | 0 |

## 2. Rejection per negative group and answerable kept

### scifact / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind default 0.50 | 289/300 = 96.3% [93.6%, 97.9%] | 0.6445 | -0.0474 [-0.0696, -0.0273] | 193/300 = 64.3% [58.8%, 69.5%] | 129/300 = 43.0% [37.5%, 48.7%] | 150/300 = 50.0% [44.4%, 55.6%] | 64/300 = 21.3% [17.1%, 26.3%] | 195/300 = 65.0% [59.4%, 70.2%] | 20/300 = 6.7% [4.4%, 10.1%] |
| DocMind f* Hit@10 rule (0.40) | 299/300 = 99.7% [98.1%, 99.9%] | 0.6878 | -0.0041 [-0.0140, +0.0036] | 190/300 = 63.3% [57.7%, 68.6%] | 121/300 = 40.3% [34.9%, 46.0%] | 137/300 = 45.7% [40.1%, 51.3%] | 52/300 = 17.3% [13.5%, 22.0%] | 170/300 = 56.7% [51.0%, 62.2%] | 7/300 = 2.3% [1.1%, 4.7%] |
| DocMind f* quality-bounded rule (0.40) | 299/300 = 99.7% [98.1%, 99.9%] | 0.6878 | -0.0041 [-0.0140, +0.0036] | 190/300 = 63.3% [57.7%, 68.6%] | 121/300 = 40.3% [34.9%, 46.0%] | 137/300 = 45.7% [40.1%, 51.3%] | 52/300 = 17.3% [13.5%, 22.0%] | 170/300 = 56.7% [51.0%, 62.2%] | 7/300 = 2.3% [1.1%, 4.7%] |
| Max-sim calibrated, grid (0.4000) | 295/300 = 98.3% [96.2%, 99.3%] | 0.6865 | -0.0054 [-0.0142, +0.0000] | 291/300 = 97.0% [94.4%, 98.4%] | 263/300 = 87.7% [83.5%, 90.9%] | 240/300 = 80.0% [75.1%, 84.1%] | 119/300 = 39.7% [34.3%, 45.3%] | 248/300 = 82.7% [78.0%, 86.5%] | 13/300 = 4.3% [2.5%, 7.3%] |
| Max-sim calibrated, continuous (0.4238) | 289/300 = 96.3% [93.6%, 97.9%] | 0.6798 | -0.0121 [-0.0245, -0.0021] | 293/300 = 97.7% [95.3%, 98.9%] | 273/300 = 91.0% [87.2%, 93.7%] | 252/300 = 84.0% [79.4%, 87.7%] | 145/300 = 48.3% [42.7%, 54.0%] | 264/300 = 88.0% [83.8%, 91.2%] | 20/300 = 6.7% [4.4%, 10.1%] |

### nfcorpus / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind default 0.50 | 298/323 = 92.3% [88.8%, 94.7%] | 0.3192 | -0.0087 [-0.0189, +0.0008] | 199/300 = 66.3% [60.8%, 71.4%] | 134/300 = 44.7% [39.1%, 50.3%] | 160/300 = 53.3% [47.7%, 58.9%] | 126/300 = 42.0% [36.6%, 47.7%] | 230/300 = 76.7% [71.6%, 81.1%] | 53/323 = 16.4% [12.8%, 20.8%] |
| DocMind f* Hit@10 rule (0.35) | 310/323 = 96.0% [93.2%, 97.6%] | 0.3242 | -0.0037 [-0.0087, +0.0007] | 195/300 = 65.0% [59.4%, 70.2%] | 121/300 = 40.3% [34.9%, 46.0%] | 142/300 = 47.3% [41.8%, 53.0%] | 14/300 = 4.7% [2.8%, 7.7%] | 217/300 = 72.3% [67.0%, 77.1%] | 27/323 = 8.4% [5.8%, 11.9%] |
| DocMind f* quality-bounded rule (0.35) | 310/323 = 96.0% [93.2%, 97.6%] | 0.3242 | -0.0037 [-0.0087, +0.0007] | 195/300 = 65.0% [59.4%, 70.2%] | 121/300 = 40.3% [34.9%, 46.0%] | 142/300 = 47.3% [41.8%, 53.0%] | 14/300 = 4.7% [2.8%, 7.7%] | 217/300 = 72.3% [67.0%, 77.1%] | 27/323 = 8.4% [5.8%, 11.9%] |
| Max-sim calibrated, grid (none) | 323/323 = 100.0% [98.8%, 100.0%] | 0.3279 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/323 = 0.0% [0.0%, 1.2%] |
| Max-sim calibrated, continuous (none) | 323/323 = 100.0% [98.8%, 100.0%] | 0.3279 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/323 = 0.0% [0.0%, 1.2%] |

### scidocs / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind default 0.50 | 891/900 = 99.0% [98.1%, 99.5%] | 0.1901 | -0.0069 [-0.0104, -0.0036] | 111/300 = 37.0% [31.7%, 42.6%] | 61/300 = 20.3% [16.2%, 25.2%] | 96/300 = 32.0% [27.0%, 37.5%] | 126/300 = 42.0% [36.6%, 47.7%] | 61/300 = 20.3% [16.2%, 25.2%] | 13/900 = 1.4% [0.8%, 2.5%] |
| DocMind f* Hit@10 rule (0.40) | 898/900 = 99.8% [99.2%, 99.9%] | 0.1965 | -0.0006 [-0.0019, +0.0006] | 85/300 = 28.3% [23.5%, 33.7%] | 48/300 = 16.0% [12.3%, 20.6%] | 70/300 = 23.3% [18.9%, 28.4%] | 34/300 = 11.3% [8.2%, 15.4%] | 39/300 = 13.0% [9.7%, 17.3%] | 2/900 = 0.2% [0.1%, 0.8%] |
| DocMind f* quality-bounded rule (0.40) | 898/900 = 99.8% [99.2%, 99.9%] | 0.1965 | -0.0006 [-0.0019, +0.0006] | 85/300 = 28.3% [23.5%, 33.7%] | 48/300 = 16.0% [12.3%, 20.6%] | 70/300 = 23.3% [18.9%, 28.4%] | 34/300 = 11.3% [8.2%, 15.4%] | 39/300 = 13.0% [9.7%, 17.3%] | 2/900 = 0.2% [0.1%, 0.8%] |
| Max-sim calibrated, grid (0.5000) | 854/900 = 94.9% [93.2%, 96.1%] | 0.1903 | -0.0067 [-0.0107, -0.0034] | 284/300 = 94.7% [91.5%, 96.7%] | 269/300 = 89.7% [85.7%, 92.6%] | 276/300 = 92.0% [88.4%, 94.6%] | 200/300 = 66.7% [61.2%, 71.8%] | 230/300 = 76.7% [71.6%, 81.1%] | 57/900 = 6.3% [4.9%, 8.1%] |
| Max-sim calibrated, continuous (0.5131) | 841/900 = 93.4% [91.6%, 94.9%] | 0.1878 | -0.0092 [-0.0135, -0.0055] | 286/300 = 95.3% [92.3%, 97.2%] | 275/300 = 91.7% [88.0%, 94.3%] | 282/300 = 94.0% [90.7%, 96.2%] | 215/300 = 71.7% [66.3%, 76.5%] | 245/300 = 81.7% [76.9%, 85.6%] | 74/900 = 8.2% [6.6%, 10.2%] |

### scifact / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind default 0.50 | 300/300 = 100.0% [98.7%, 100.0%] | 0.7183 | -0.0022 [-0.0058, +0.0001] | 13/300 = 4.3% [2.5%, 7.3%] | 11/300 = 3.7% [2.1%, 6.4%] | 2/300 = 0.7% [0.2%, 2.4%] | 7/300 = 2.3% [1.1%, 4.7%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] |
| DocMind f* Hit@10 rule (0.60) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7135 | -0.0070 [-0.0167, +0.0000] | 180/300 = 60.0% [54.4%, 65.4%] | 108/300 = 36.0% [30.8%, 41.6%] | 114/300 = 38.0% [32.7%, 43.6%] | 44/300 = 14.7% [11.1%, 19.1%] | 96/300 = 32.0% [27.0%, 37.5%] | 2/300 = 0.7% [0.2%, 2.4%] |
| DocMind f* quality-bounded rule (0.60) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7135 | -0.0070 [-0.0167, +0.0000] | 180/300 = 60.0% [54.4%, 65.4%] | 108/300 = 36.0% [30.8%, 41.6%] | 114/300 = 38.0% [32.7%, 43.6%] | 44/300 = 14.7% [11.1%, 19.1%] | 96/300 = 32.0% [27.0%, 37.5%] | 2/300 = 0.7% [0.2%, 2.4%] |
| Max-sim calibrated, grid (0.6000) | 298/300 = 99.3% [97.6%, 99.8%] | 0.7174 | -0.0031 [-0.0084, +0.0000] | 271/300 = 90.3% [86.5%, 93.2%] | 232/300 = 77.3% [72.3%, 81.7%] | 192/300 = 64.0% [58.4%, 69.2%] | 90/300 = 30.0% [25.1%, 35.4%] | 136/300 = 45.3% [39.8%, 51.0%] | 3/300 = 1.0% [0.3%, 2.9%] |
| Max-sim calibrated, continuous (0.6450) | 285/300 = 95.0% [91.9%, 96.9%] | 0.6910 | -0.0295 [-0.0492, -0.0128] | 298/300 = 99.3% [97.6%, 99.8%] | 276/300 = 92.0% [88.4%, 94.6%] | 259/300 = 86.3% [82.0%, 89.8%] | 161/300 = 53.7% [48.0%, 59.2%] | 251/300 = 83.7% [79.1%, 87.4%] | 21/300 = 7.0% [4.6%, 10.5%] |

### nfcorpus / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind default 0.50 | 320/323 = 99.1% [97.3%, 99.7%] | 0.3333 | -0.0003 [-0.0008, +0.0000] | 32/300 = 10.7% [7.7%, 14.7%] | 22/300 = 7.3% [4.9%, 10.9%] | 5/300 = 1.7% [0.7%, 3.8%] | 0/300 = 0.0% [0.0%, 1.3%] | 12/300 = 4.0% [2.3%, 6.9%] | 4/323 = 1.2% [0.5%, 3.1%] |
| DocMind f* Hit@10 rule (0.55) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3344 | +0.0008 [-0.0003, +0.0024] | 153/300 = 51.0% [45.4%, 56.6%] | 82/300 = 27.3% [22.6%, 32.6%] | 52/300 = 17.3% [13.5%, 22.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 99/300 = 33.0% [27.9%, 38.5%] | 14/323 = 4.3% [2.6%, 7.1%] |
| DocMind f* quality-bounded rule (0.55) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3344 | +0.0008 [-0.0003, +0.0024] | 153/300 = 51.0% [45.4%, 56.6%] | 82/300 = 27.3% [22.6%, 32.6%] | 52/300 = 17.3% [13.5%, 22.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 99/300 = 33.0% [27.9%, 38.5%] | 14/323 = 4.3% [2.6%, 7.1%] |
| Max-sim calibrated, grid (0.5500) | 303/323 = 93.8% [90.6%, 96.0%] | 0.3276 | -0.0059 [-0.0141, -0.0009] | 206/300 = 68.7% [63.2%, 73.7%] | 164/300 = 54.7% [49.0%, 60.2%] | 93/300 = 31.0% [26.0%, 36.4%] | 1/300 = 0.3% [0.1%, 1.9%] | 125/300 = 41.7% [36.2%, 47.3%] | 24/323 = 7.4% [5.0%, 10.8%] |
| Max-sim calibrated, continuous (0.5696) | 289/323 = 89.5% [85.7%, 92.4%] | 0.3243 | -0.0092 [-0.0178, -0.0028] | 251/300 = 83.7% [79.1%, 87.4%] | 210/300 = 70.0% [64.6%, 74.9%] | 161/300 = 53.7% [48.0%, 59.2%] | 2/300 = 0.7% [0.2%, 2.4%] | 191/300 = 63.7% [58.1%, 68.9%] | 46/323 = 14.2% [10.8%, 18.5%] |

### scidocs / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind default 0.50 | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 6/300 = 2.0% [0.9%, 4.3%] | 0/900 = 0.0% [0.0%, 0.4%] |
| DocMind f* Hit@10 rule (0.65) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1869 | -0.0033 [-0.0057, -0.0012] | 106/300 = 35.3% [30.1%, 40.9%] | 58/300 = 19.3% [15.3%, 24.2%] | 88/300 = 29.3% [24.5%, 34.7%] | 43/300 = 14.3% [10.8%, 18.8%] | 56/300 = 18.7% [14.7%, 23.5%] | 5/900 = 0.6% [0.2%, 1.3%] |
| DocMind f* quality-bounded rule (0.65) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1869 | -0.0033 [-0.0057, -0.0012] | 106/300 = 35.3% [30.1%, 40.9%] | 58/300 = 19.3% [15.3%, 24.2%] | 88/300 = 29.3% [24.5%, 34.7%] | 43/300 = 14.3% [10.8%, 18.8%] | 56/300 = 18.7% [14.7%, 23.5%] | 5/900 = 0.6% [0.2%, 1.3%] |
| Max-sim calibrated, grid (0.6500) | 885/900 = 98.3% [97.3%, 99.0%] | 0.1881 | -0.0022 [-0.0043, -0.0004] | 256/300 = 85.3% [80.9%, 88.9%] | 235/300 = 78.3% [73.3%, 82.6%] | 245/300 = 81.7% [76.9%, 85.6%] | 88/300 = 29.3% [24.5%, 34.7%] | 196/300 = 65.3% [59.8%, 70.5%] | 18/900 = 2.0% [1.3%, 3.1%] |
| Max-sim calibrated, continuous (0.6902) | 817/900 = 90.8% [88.7%, 92.5%] | 0.1806 | -0.0097 [-0.0135, -0.0063] | 294/300 = 98.0% [95.7%, 99.1%] | 283/300 = 94.3% [91.1%, 96.4%] | 284/300 = 94.7% [91.5%, 96.7%] | 217/300 = 72.3% [67.0%, 77.1%] | 263/300 = 87.7% [83.5%, 90.9%] | 110/900 = 12.2% [10.2%, 14.5%] |

## 3. Descriptive overlap: max dense similarity of each negative group against the answerable test queries

Share of the group's queries whose max dense similarity (saved `max_dense_similarity`, full query) exceeds the median of the answerable evaluation queries'. A share near 50% means the group looks as confident to the dense retriever as the answerable queries; it is an overlap indicator, not a measure of answerability. Near-topic uses the leave-relevant-out max similarity (`-inf` where no candidate remains).

### scifact / minilm

| Group | Queries | Median max dense similarity | Share above answerable median | Share with max-sim ≥ 0.50 |
|---|---|---|---|---|
| FiQA | 300 | 0.258 | 0.0% | 0.7% |
| Quora | 300 | 0.281 | 0.3% | 2.7% |
| SQuAD | 300 | 0.299 | 1.0% | 8.3% |
| Near-domain (nfcorpus queries) | 300 | 0.429 | 5.0% | 29.3% |
| Near-domain (scidocs queries) | 300 | 0.309 | 0.3% | 1.7% |
| Near-topic (leave-relevant-out) | 300 | 0.586 | 25.7% | 83.3% |
| Answerable evaluation queries | 300 | 0.639 | 50.0% | 90.3% |

### nfcorpus / minilm

| Group | Queries | Median max dense similarity | Share above answerable median | Share with max-sim ≥ 0.50 |
|---|---|---|---|---|
| FiQA | 300 | 0.227 | 0.0% | 0.0% |
| Quora | 300 | 0.235 | 2.3% | 3.3% |
| SQuAD | 300 | 0.270 | 1.7% | 4.3% |
| Near-domain (scifact queries) | 300 | 0.463 | 24.0% | 38.0% |
| Near-domain (scidocs queries) | 300 | 0.211 | 0.0% | 0.0% |
| Near-topic (leave-relevant-out) | 323 | 0.481 | 35.6% | 45.2% |
| Answerable evaluation queries | 323 | 0.540 | 49.8% | 58.2% |

### scidocs / minilm

| Group | Queries | Median max dense similarity | Share above answerable median | Share with max-sim ≥ 0.50 |
|---|---|---|---|---|
| FiQA | 300 | 0.370 | 0.7% | 5.3% |
| Quora | 300 | 0.394 | 0.3% | 10.3% |
| SQuAD | 300 | 0.380 | 0.3% | 8.0% |
| Near-domain (scifact queries) | 300 | 0.459 | 4.7% | 33.3% |
| Near-domain (nfcorpus queries) | 300 | 0.435 | 4.7% | 23.3% |
| Near-topic (leave-relevant-out) | 900 | 0.618 | 44.3% | 93.7% |
| Answerable evaluation queries | 900 | 0.627 | 50.0% | 94.9% |

### scifact / nomic

| Group | Queries | Median max dense similarity | Share above answerable median | Share with max-sim ≥ 0.50 |
|---|---|---|---|---|
| FiQA | 300 | 0.552 | 0.0% | 93.7% |
| Quora | 300 | 0.560 | 0.0% | 93.3% |
| SQuAD | 300 | 0.582 | 0.0% | 98.7% |
| Near-domain (nfcorpus queries) | 300 | 0.638 | 1.0% | 96.3% |
| Near-domain (scidocs queries) | 300 | 0.605 | 0.0% | 100.0% |
| Near-topic (leave-relevant-out) | 300 | 0.735 | 19.3% | 100.0% |
| Answerable evaluation queries | 300 | 0.774 | 50.0% | 100.0% |

### nfcorpus / nomic

| Group | Queries | Median max dense similarity | Share above answerable median | Share with max-sim ≥ 0.50 |
|---|---|---|---|---|
| FiQA | 300 | 0.536 | 0.0% | 85.3% |
| Quora | 300 | 0.544 | 1.3% | 85.3% |
| SQuAD | 300 | 0.567 | 2.3% | 97.0% |
| Near-domain (scifact queries) | 300 | 0.677 | 41.3% | 100.0% |
| Near-domain (scidocs queries) | 300 | 0.557 | 0.3% | 95.0% |
| Near-topic (leave-relevant-out) | 323 | 0.657 | 33.4% | 97.8% |
| Answerable evaluation queries | 323 | 0.686 | 49.8% | 97.8% |

### scidocs / nomic

| Group | Queries | Median max dense similarity | Share above answerable median | Share with max-sim ≥ 0.50 |
|---|---|---|---|---|
| FiQA | 300 | 0.601 | 0.0% | 99.7% |
| Quora | 300 | 0.612 | 0.7% | 100.0% |
| SQuAD | 300 | 0.610 | 0.7% | 99.7% |
| Near-domain (scifact queries) | 300 | 0.670 | 4.7% | 100.0% |
| Near-domain (nfcorpus queries) | 300 | 0.627 | 1.3% | 97.0% |
| Near-topic (leave-relevant-out) | 900 | 0.740 | 44.0% | 100.0% |
| Answerable evaluation queries | 900 | 0.747 | 50.0% | 100.0% |
