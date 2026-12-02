# Quality-bounded calibration

The highest tested floor must retain at least 98% of baseline calibration hits, lose at most 0.01 mean calibration nDCG@10, and turn at most two previously nonempty answerable lists into empty lists. If no floor qualifies, use the no-floor hybrid.

Rankings come from the saved sweeps and relevance grades from local BEIR qrels. Each calibration sample has 100 queries. Evaluation differences are floor minus no floor. Intervals use 10,000 paired query bootstrap resamples with the selected floor held fixed. Selection stability uses 5,000 calibration bootstrap resamples of 100 draws with replacement. The seed is 20261125.

| Calibration → evaluation | Embedding | Eval n | Old f* | New f* | Eval nDCG@10 | Δ [95% CI] | Eval Hit@10 count | Eval empty count | FiQA empty at new f* | Calibration Δ | Calibration newly empty | Old eval Δ |
|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---:|
| scifact train → test | nomic | 300 | 0.60 | 0.60 | 0.718346 → 0.713525 | -0.004821 [-0.013849, +0.001230] | 257 → 255 | 0 → 1 | 180/300 (60.00%) | +0.000000 | 0 | -0.004821 |
| scifact train → test | minilm | 300 | 0.40 | 0.40 | 0.691257 → 0.688384 | -0.002873 [-0.012684, +0.004169] | 246 → 245 | 0 → 1 | 190/300 (63.33%) | -0.006667 | 1 | -0.002873 |
| scifact train → test | mxbai | 300 | 0.60 | 0.60 | 0.733599 → 0.711942 | -0.021656 [-0.039185, -0.007199] | 261 → 253 | 0 → 2 | 194/300 (64.67%) | -0.008690 | 0 | -0.021656 |
| scifact train → test | nomic+pfx | 300 | 0.70 | 0.70 | 0.715906 → 0.695463 | -0.020443 [-0.037057, -0.006904] | 253 → 245 | 0 → 6 | 194/300 (64.67%) | -0.007559 | 0 | -0.020443 |
| nfcorpus dev → test | nomic | 323 | 0.55 | 0.55 | 0.333527 → 0.334367 | +0.000840 [-0.000348, +0.002392] | 238 → 238 | 0 → 8 | 153/300 (51.00%) | +0.000193 | 1 | +0.000840 |
| nfcorpus dev → test | minilm | 323 | 0.35 | 0.35 | 0.326100 → 0.324139 | -0.001960 [-0.004894, +0.000529] | 226 → 226 | 12 → 13 | 195/300 (65.00%) | -0.001283 | 1 | -0.001960 |
| nfcorpus dev → test | mxbai | 323 | 0.55 | 0.55 | 0.353184 → 0.352674 | -0.000511 [-0.002779, +0.001411] | 246 → 246 | 0 → 9 | 196/300 (65.33%) | +0.000000 | 0 | -0.000511 |
| nfcorpus dev → test | nomic+pfx | 323 | 0.60 | 0.60 | 0.334308 → 0.334754 | +0.000446 [-0.001330, +0.002201] | 234 → 233 | 0 → 13 | 149/300 (49.67%) | -0.002019 | 1 | +0.000446 |
| scifact test → train | nomic | 809 | 0.65 | 0.65 | 0.728358 → 0.717494 | -0.010863 [-0.019718, -0.003078] | 684 → 677 | 0 → 4 | 194/300 (64.67%) | -0.000986 | 0 | -0.010863 |
| scifact test → train | minilm | 809 | 0.40 | 0.40 | 0.697248 → 0.693563 | -0.003685 [-0.010129, +0.002287] | 666 → 658 | 0 → 2 | 190/300 (63.33%) | +0.003691 | 0 | -0.003685 |
| nfcorpus train → dev | nomic | 324 | 0.70 | 0.50 | 0.312927 → 0.312701 | -0.000226 [-0.000679, +0.000000] | 231 → 231 | 0 → 1 | 32/300 (10.67%) | -0.000663 | 0 | -0.037947 |
| nfcorpus train → dev | minilm | 324 | 0.70 | 0.35 | 0.302509 → 0.299506 | -0.003003 [-0.005617, -0.000852] | 228 → 226 | 10 → 14 | 195/300 (65.00%) | -0.000708 | 1 | -0.041591 |

## Calibration bootstrap selection shares

| Calibration → evaluation | Embedding | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scifact train → test | nomic | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 58.94% | 39.46% | 1.60% |
| scifact train → test | nomic | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 74.76% | 23.86% | 1.38% |
| scifact train → test | minilm | old | 0.00% | 12.86% | 74.88% | 6.84% | 0.58% | 2.16% | 2.30% | 0.34% | 0.04% |
| scifact train → test | minilm | new | 0.00% | 31.32% | 59.28% | 7.14% | 1.08% | 0.58% | 0.58% | 0.02% | 0.00% |
| scifact train → test | mxbai | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 36.66% | 59.76% | 2.92% | 0.66% |
| scifact train → test | mxbai | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 45.60% | 50.82% | 2.98% | 0.60% |
| scifact train → test | nomic+pfx | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 36.68% | 63.32% |
| scifact train → test | nomic+pfx | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 41.54% | 58.46% |
| nfcorpus dev → test | nomic | old | 0.00% | 0.00% | 0.00% | 0.00% | 26.00% | 54.34% | 18.00% | 1.12% | 0.54% |
| nfcorpus dev → test | nomic | new | 0.00% | 0.00% | 0.00% | 0.00% | 31.72% | 63.58% | 4.48% | 0.20% | 0.02% |
| nfcorpus dev → test | minilm | old | 27.42% | 32.44% | 30.80% | 0.00% | 0.00% | 5.00% | 0.00% | 2.68% | 1.66% |
| nfcorpus dev → test | minilm | new | 32.90% | 44.62% | 19.30% | 0.72% | 0.38% | 1.84% | 0.12% | 0.04% | 0.08% |
| nfcorpus dev → test | mxbai | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 91.20% | 8.58% | 0.22% | 0.00% |
| nfcorpus dev → test | mxbai | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 91.70% | 8.28% | 0.02% | 0.00% |
| nfcorpus dev → test | nomic+pfx | old | 0.00% | 0.00% | 0.00% | 0.00% | 12.76% | 0.00% | 78.24% | 5.40% | 3.60% |
| nfcorpus dev → test | nomic+pfx | new | 0.00% | 0.00% | 0.00% | 0.00% | 13.78% | 5.72% | 78.22% | 2.12% | 0.16% |
| scifact test → train | nomic | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.56% | 72.92% | 0.52% |
| scifact test → train | nomic | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.56% | 72.92% | 0.52% |
| scifact test → train | minilm | old | 0.00% | 0.00% | 57.90% | 32.76% | 1.26% | 7.02% | 1.06% | 0.00% | 0.00% |
| scifact test → train | minilm | new | 0.00% | 0.00% | 58.96% | 33.40% | 1.16% | 5.68% | 0.80% | 0.00% | 0.00% |
| nfcorpus train → dev | nomic | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 9.52% | 11.96% | 0.00% | 78.52% |
| nfcorpus train → dev | nomic | new | 0.00% | 0.00% | 0.00% | 0.00% | 57.92% | 31.44% | 4.76% | 4.50% | 1.38% |
| nfcorpus train → dev | minilm | old | 7.50% | 5.22% | 0.00% | 0.00% | 0.00% | 0.00% | 23.20% | 0.00% | 64.08% |
| nfcorpus train → dev | minilm | new | 16.90% | 46.70% | 0.38% | 2.10% | 0.32% | 4.84% | 23.18% | 0.36% | 5.22% |

## SciFact training draws

Both rules used the same 5,000 samples of 100 distinct query IDs from the 809 training queries. The sampling pool was ordered by query ID. The loss threshold was applied to the mean paired difference on the fixed 300-query test split.

| Embedding | Old rule losing >0.01 on test | New rule losing >0.01 on test |
|---|---:|---:|
| nomic | 3319/5000 (66.38%) | 2483/5000 (49.66%) |
| minilm | 1649/5000 (32.98%) | 1352/5000 (27.04%) |

| Embedding | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nomic | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 5.64% | 27.98% | 61.30% | 5.08% |
| nomic | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 6.88% | 43.46% | 47.32% | 2.34% |
| minilm | old | 3.32% | 27.84% | 35.86% | 12.08% | 16.60% | 3.70% | 0.60% | 0.00% | 0.00% |
| minilm | new | 3.46% | 30.76% | 38.74% | 15.00% | 11.20% | 0.74% | 0.10% | 0.00% | 0.00% |

## Coverage

All 12 calibration rows and both 809-query analyses had the required inputs.

The 809-query analysis follows the paper's Nomic and MiniLM comparison. No 809-query SciFact train sweep was saved for Mxbai or Nomic with task prefixes. Their 100-query calibration samples were available for the table above.
