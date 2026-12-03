# Conformal risk control for the evidence floor

Produced by `paper/analysis/round5/conformal_floor.py`. Every number below is computed by that script.

Input files:
- `paper/results/round4/sweep-scidocs-all-minilm-latest-plain-round4-refill.json`
- `paper/results/round4/sweep-scidocs-nomic-embed-text-latest-plain-round4-refill.json`
- `paper/results/sweep-nfcorpus-all-minilm-latest-plain-kw2.json`
- `paper/results/sweep-nfcorpus-dev-all-minilm-latest-plain-kw2.json`
- `paper/results/sweep-nfcorpus-dev-nomic-embed-text-latest-plain-kw2.json`
- `paper/results/sweep-nfcorpus-nomic-embed-text-latest-plain-kw2.json`
- `paper/results/sweep-scifact-all-minilm-latest-plain-kw2.json`
- `paper/results/sweep-scifact-nomic-embed-text-latest-plain-kw2.json`
- `paper/results/sweep-scifact-train-all-minilm-latest-plain-kw2.json`
- `paper/results/sweep-scifact-train-nomic-embed-text-latest-plain-kw2.json`
- `paper/analysis/round5/calibration_robustness.py (imported)`

**Conformal risk control.** For each floor f on the grid {0.35, ..., 0.70} the loss of a calibration query is 1 if the no-floor hybrid (`hybrid_no_floor`) had a Hit@10 (nDCG@10 > 0) and the list under floor f does not (an emptied list counts as dropped), else 0; the loss of the no-floor config is 0. With n = 100 calibration queries and empirical risk R̂(f), the rule picks the largest grid f with (n/(n+1))·R̂(f) + 1/(n+1) ≤ α, and falls back to no floor if none qualifies (Angelopoulos et al., ICLR 2024). With n = 100 this is (k + 1)/101 ≤ α, i.e. at most k = 1 lost Hit@10 for α = 0.02 and at most k = 4 for α = 0.05. If calibration and test queries are exchangeable and the loss is monotone in f, the expected test Hit@10 loss is at most α. Draws are the 5,000 calibration samples of `calibration_robustness.py` (seed 20261125, same index construction; the script asserts that the two round-four rules' picks equal that script's). The Hit@10 loss columns check coverage: the mean realised evaluation loss against α, and the share of draws exceeding α. The exchangeability condition holds only approximately in design A (SciFact and NFCorpus calibrate on train/dev and evaluate on test queries; SciDocs draws and evaluation queries come from the same 1,000-query pool). The two existing rules are shown alongside.

## Summary (design A)

| Run | Mean eval Hit@10 loss, CRC α=0.02 | Mean eval Hit@10 loss, CRC α=0.05 | Median eval nDCG@10 loss, Hit@10 rule | Median eval nDCG@10 loss, Quality-bounded rule | Median eval nDCG@10 loss, CRC alpha=0.02 | Median eval nDCG@10 loss, CRC alpha=0.05 |
|---|---|---|---|---|---|---|
| scifact / minilm | 0.0073 | 0.0353 | 0.0029 | 0.0029 | 0.0009 | 0.0250 |
| nfcorpus / minilm | 0.0043 | 0.0238 | 0.0020 | 0.0020 | 0.0020 | 0.0019 |
| scidocs / minilm | 0.0135 | 0.0352 | 0.0026 | 0.0025 | 0.0009 | 0.0083 |
| scifact / nomic | 0.0110 | 0.0252 | 0.0154 | 0.0048 | 0.0048 | 0.0154 |
| nfcorpus / nomic | 0.0080 | 0.0295 | 0.0015 | -0.0008 | 0.0015 | 0.0088 |
| scidocs / nomic | 0.0089 | 0.0226 | 0.0025 | 0.0025 | 0.0024 | 0.0026 |

## A. Random calibration samples of 100 distinct queries from the pool

Pools and evaluation sets exactly as in `calibration_robustness.py` design A (SciFact: 809 train queries, evaluated on the fixed 300 test queries; NFCorpus: 324 dev queries, evaluated on the fixed 323 test queries; SciDocs: the 1,000 test queries, each draw evaluated on the other 900).

Share of draws choosing each floor (`none` = no floor, the loss of which is 0 by definition):

| Run | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---|---|---|---|---|---|---|---|
| scifact / minilm | Hit@10 rule | 3.32% | 27.84% | 35.86% | 12.08% | 16.60% | 3.70% | 0.60% | 0.00% | 0.00% |
| scifact / minilm | Quality-bounded rule | 3.46% | 30.76% | 38.74% | 15.00% | 11.20% | 0.74% | 0.10% | 0.00% | 0.00% |
| scifact / minilm | CRC alpha=0.02 | 4.46% | 47.96% | 40.30% | 5.60% | 1.66% | 0.02% | 0.00% | 0.00% | 0.00% |
| scifact / minilm | CRC alpha=0.05 | 0.00% | 2.10% | 35.54% | 28.88% | 30.72% | 2.62% | 0.14% | 0.00% | 0.00% |
| nfcorpus / minilm | Hit@10 rule | 8.98% | 51.52% | 35.72% | 2.62% | 0.88% | 0.18% | 0.00% | 0.04% | 0.06% |
| nfcorpus / minilm | Quality-bounded rule | 16.06% | 62.50% | 19.82% | 1.20% | 0.38% | 0.02% | 0.00% | 0.02% | 0.00% |
| nfcorpus / minilm | CRC alpha=0.02 | 8.98% | 51.52% | 35.72% | 2.62% | 0.88% | 0.18% | 0.00% | 0.04% | 0.06% |
| nfcorpus / minilm | CRC alpha=0.05 | 0.00% | 1.22% | 42.98% | 20.34% | 19.48% | 8.02% | 0.00% | 1.68% | 6.28% |
| scidocs / minilm | Hit@10 rule | 0.06% | 9.54% | 26.70% | 32.30% | 23.22% | 7.78% | 0.36% | 0.04% | 0.00% |
| scidocs / minilm | Quality-bounded rule | 0.06% | 9.76% | 27.60% | 36.70% | 22.22% | 3.60% | 0.06% | 0.00% | 0.00% |
| scidocs / minilm | CRC alpha=0.02 | 0.00% | 11.50% | 40.42% | 38.56% | 9.28% | 0.24% | 0.00% | 0.00% | 0.00% |
| scidocs / minilm | CRC alpha=0.05 | 0.00% | 0.02% | 2.02% | 30.58% | 59.24% | 7.88% | 0.22% | 0.04% | 0.00% |
| scifact / nomic | Hit@10 rule | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 5.64% | 27.98% | 61.30% | 5.08% |
| scifact / nomic | Quality-bounded rule | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 6.88% | 43.46% | 47.32% | 2.34% |
| scifact / nomic | CRC alpha=0.02 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.90% | 56.86% | 35.04% | 0.20% |
| scifact / nomic | CRC alpha=0.05 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 5.02% | 86.64% | 8.34% |
| nfcorpus / nomic | Hit@10 rule | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 36.08% | 56.54% | 7.26% | 0.12% |
| nfcorpus / nomic | Quality-bounded rule | 0.00% | 0.00% | 0.00% | 0.00% | 27.38% | 68.06% | 4.34% | 0.22% | 0.00% |
| nfcorpus / nomic | CRC alpha=0.02 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 36.10% | 56.54% | 7.32% | 0.04% |
| nfcorpus / nomic | CRC alpha=0.05 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 29.84% | 64.74% | 5.42% |
| scidocs / nomic | Hit@10 rule | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.08% | 64.00% | 9.92% |
| scidocs / nomic | Quality-bounded rule | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.94% | 68.02% | 5.04% |
| scidocs / nomic | CRC alpha=0.02 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 38.20% | 61.12% | 0.68% |
| scidocs / nomic | CRC alpha=0.05 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.70% | 82.30% | 17.00% |

Evaluation losses and FiQA rejection at the chosen floor. nDCG@10 loss = no-floor hybrid minus chosen floor, mean over evaluation queries; Hit@10 loss = share of evaluation queries where the no-floor hybrid had a Hit@10 and the chosen floor's list does not (the CRC loss, averaged over evaluation queries); FiQA rejection = share of the 300 FiQA queries with an empty list:

| Run | Rule | Eval nDCG@10 loss median | 5th to 95th | Share of draws > 0.01 | Eval Hit@10 loss mean | Hit@10 loss 5th to 95th | Share of draws with Hit@10 loss > 0.02 | > 0.05 | FiQA rejection median | FiQA 5th to 95th | FiQA mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scifact / minilm | Hit@10 rule | 0.0029 | 0.0009 to 0.0463 | 33.0% | 0.0227 | 0.0033 to 0.0667 | 33.0% | 20.9% | 63.3% | 61.0% to 64.3% | 62.5% |
| scifact / minilm | Quality-bounded rule | 0.0029 | 0.0009 to 0.0463 | 27.0% | 0.0169 | 0.0033 to 0.0667 | 27.0% | 12.0% | 63.3% | 61.0% to 64.3% | 62.3% |
| scifact / minilm | CRC alpha=0.02 | 0.0009 | 0.0009 to 0.0250 | 7.3% | 0.0073 | 0.0033 to 0.0333 | 7.3% | 1.7% | 61.0% | 61.0% to 63.7% | 61.7% |
| scifact / minilm | CRC alpha=0.05 | 0.0250 | 0.0029 to 0.0463 | 62.4% | 0.0353 | 0.0067 to 0.0667 | 62.4% | 33.5% | 63.7% | 63.3% to 64.3% | 63.7% |
| nfcorpus / minilm | Hit@10 rule | 0.0020 | -0.0000 to 0.0020 | 0.3% | 0.0043 | 0.0000 to 0.0093 | 1.2% | 0.3% | 65.0% | 62.7% to 66.3% | 65.3% |
| nfcorpus / minilm | Quality-bounded rule | 0.0020 | -0.0000 to 0.0020 | 0.0% | 0.0022 | 0.0000 to 0.0093 | 0.4% | 0.0% | 65.0% | 62.7% to 66.3% | 64.9% |
| nfcorpus / minilm | CRC alpha=0.02 | 0.0020 | -0.0000 to 0.0020 | 0.3% | 0.0043 | 0.0000 to 0.0093 | 1.2% | 0.3% | 65.0% | 62.7% to 66.3% | 65.3% |
| nfcorpus / minilm | CRC alpha=0.05 | 0.0019 | 0.0017 to 0.0233 | 16.0% | 0.0238 | 0.0093 to 0.0650 | 35.5% | 16.0% | 66.3% | 66.3% to 66.3% | 66.3% |
| scidocs / minilm | Hit@10 rule | 0.0026 | 0.0001 to 0.0204 | 8.2% | 0.0237 | 0.0011 to 0.0833 | 31.4% | 8.2% | 34.3% | 17.7% to 37.3% | 32.0% |
| scidocs / minilm | Quality-bounded rule | 0.0025 | 0.0001 to 0.0094 | 3.7% | 0.0202 | 0.0011 to 0.0411 | 25.9% | 3.7% | 34.3% | 17.7% to 37.0% | 31.7% |
| scidocs / minilm | CRC alpha=0.02 | 0.0009 | 0.0001 to 0.0089 | 0.2% | 0.0135 | 0.0011 to 0.0411 | 9.5% | 0.2% | 28.3% | 17.7% to 37.0% | 30.2% |
| scidocs / minilm | CRC alpha=0.05 | 0.0083 | 0.0019 to 0.0202 | 8.1% | 0.0352 | 0.0144 to 0.0844 | 67.4% | 8.1% | 37.0% | 34.3% to 37.3% | 36.0% |
| scifact / nomic | Hit@10 rule | 0.0154 | -0.0001 to 0.0509 | 66.4% | 0.0187 | 0.0000 to 0.0900 | 5.1% | 5.1% | 64.7% | 34.7% to 64.7% | 61.7% |
| scifact / nomic | Quality-bounded rule | 0.0048 | -0.0001 to 0.0154 | 49.7% | 0.0145 | 0.0000 to 0.0200 | 2.3% | 2.3% | 60.0% | 34.7% to 64.7% | 60.6% |
| scifact / nomic | CRC alpha=0.02 | 0.0048 | -0.0001 to 0.0154 | 35.2% | 0.0110 | 0.0000 to 0.0200 | 0.2% | 0.2% | 60.0% | 34.7% to 64.7% | 59.6% |
| scifact / nomic | CRC alpha=0.05 | 0.0154 | 0.0048 to 0.0509 | 95.0% | 0.0252 | 0.0067 to 0.0900 | 8.3% | 8.3% | 64.7% | 60.0% to 64.7% | 64.4% |
| nfcorpus / nomic | Hit@10 rule | 0.0015 | -0.0008 to 0.0088 | 0.1% | 0.0080 | 0.0000 to 0.0372 | 7.4% | 0.0% | 65.3% | 51.0% to 66.3% | 60.2% |
| nfcorpus / nomic | Quality-bounded rule | -0.0008 | -0.0008 to 0.0003 | 0.0% | 0.0005 | 0.0000 to 0.0000 | 0.2% | 0.0% | 51.0% | 10.7% to 51.0% | 40.6% |
| nfcorpus / nomic | CRC alpha=0.02 | 0.0015 | -0.0008 to 0.0088 | 0.0% | 0.0080 | 0.0000 to 0.0372 | 7.4% | 0.0% | 65.3% | 51.0% to 66.3% | 60.2% |
| nfcorpus / nomic | CRC alpha=0.05 | 0.0088 | 0.0015 to 0.0141 | 5.4% | 0.0295 | 0.0093 to 0.0495 | 70.2% | 0.0% | 66.3% | 65.3% to 66.3% | 66.0% |
| scidocs / nomic | Hit@10 rule | 0.0025 | -0.0000 to 0.0170 | 9.9% | 0.0156 | 0.0000 to 0.0711 | 9.9% | 9.9% | 35.3% | 21.0% to 37.3% | 31.8% |
| scidocs / nomic | Quality-bounded rule | 0.0025 | -0.0000 to 0.0169 | 5.0% | 0.0127 | 0.0000 to 0.0678 | 5.0% | 5.0% | 35.3% | 21.0% to 37.3% | 31.6% |
| scidocs / nomic | CRC alpha=0.02 | 0.0024 | -0.0001 to 0.0031 | 0.7% | 0.0089 | 0.0000 to 0.0144 | 0.7% | 0.7% | 35.3% | 21.0% to 35.3% | 29.9% |
| scidocs / nomic | CRC alpha=0.05 | 0.0026 | 0.0018 to 0.0172 | 17.0% | 0.0226 | 0.0111 to 0.0711 | 17.0% | 17.0% | 35.3% | 35.3% to 37.3% | 35.6% |

## B. Bootstrap of the saved 100 calibration queries

Exactly as `calibration_robustness.py` design B: 5,000 resamples with replacement of the saved 100 calibration queries, evaluated on the run's fixed evaluation set (not an exchangeable test draw, so the CRC guarantee does not apply; descriptive).

Share of draws choosing each floor (`none` = no floor, the loss of which is 0 by definition):

| Run | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---|---|---|---|---|---|---|---|
| scifact / minilm | Hit@10 rule | 0.00% | 12.86% | 74.88% | 6.84% | 0.58% | 2.16% | 2.30% | 0.34% | 0.04% |
| scifact / minilm | Quality-bounded rule | 0.00% | 31.32% | 59.28% | 7.14% | 1.08% | 0.58% | 0.58% | 0.02% | 0.00% |
| scifact / minilm | CRC alpha=0.02 | 0.00% | 26.86% | 63.32% | 8.12% | 0.88% | 0.48% | 0.34% | 0.00% | 0.00% |
| scifact / minilm | CRC alpha=0.05 | 0.00% | 0.18% | 37.36% | 34.54% | 11.42% | 7.38% | 8.00% | 1.08% | 0.04% |
| nfcorpus / minilm | Hit@10 rule | 27.42% | 32.44% | 30.80% | 0.00% | 0.00% | 5.00% | 0.00% | 2.68% | 1.66% |
| nfcorpus / minilm | Quality-bounded rule | 32.90% | 44.62% | 19.30% | 0.72% | 0.38% | 1.84% | 0.12% | 0.04% | 0.08% |
| nfcorpus / minilm | CRC alpha=0.02 | 27.42% | 32.44% | 30.80% | 0.00% | 0.00% | 5.00% | 0.00% | 2.68% | 1.66% |
| nfcorpus / minilm | CRC alpha=0.05 | 0.28% | 5.52% | 31.96% | 0.00% | 0.00% | 18.76% | 0.00% | 16.30% | 27.18% |
| scidocs / minilm | Hit@10 rule | 0.00% | 0.00% | 76.48% | 23.40% | 0.02% | 0.10% | 0.00% | 0.00% | 0.00% |
| scidocs / minilm | Quality-bounded rule | 0.00% | 0.00% | 76.48% | 23.44% | 0.02% | 0.06% | 0.00% | 0.00% | 0.00% |
| scidocs / minilm | CRC alpha=0.02 | 0.00% | 0.00% | 92.10% | 7.88% | 0.02% | 0.00% | 0.00% | 0.00% | 0.00% |
| scidocs / minilm | CRC alpha=0.05 | 0.00% | 0.00% | 37.88% | 59.48% | 2.06% | 0.58% | 0.00% | 0.00% | 0.00% |
| scifact / nomic | Hit@10 rule | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 58.94% | 39.46% | 1.60% |
| scifact / nomic | Quality-bounded rule | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 74.76% | 23.86% | 1.38% |
| scifact / nomic | CRC alpha=0.02 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 80.90% | 17.50% | 1.60% |
| scifact / nomic | CRC alpha=0.05 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 17.74% | 55.04% | 27.22% |
| nfcorpus / nomic | Hit@10 rule | 0.00% | 0.00% | 0.00% | 0.00% | 26.00% | 54.34% | 18.00% | 1.12% | 0.54% |
| nfcorpus / nomic | Quality-bounded rule | 0.00% | 0.00% | 0.00% | 0.00% | 31.72% | 63.58% | 4.48% | 0.20% | 0.02% |
| nfcorpus / nomic | CRC alpha=0.02 | 0.00% | 0.00% | 0.00% | 0.00% | 26.00% | 54.34% | 18.00% | 1.12% | 0.54% |
| nfcorpus / nomic | CRC alpha=0.05 | 0.00% | 0.00% | 0.00% | 0.00% | 0.34% | 17.42% | 53.64% | 11.52% | 17.08% |
| scidocs / nomic | Hit@10 rule | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.66% | 91.24% | 1.10% |
| scidocs / nomic | Quality-bounded rule | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.68% | 91.68% | 0.64% |
| scidocs / nomic | CRC alpha=0.02 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.80% | 73.20% | 0.00% |
| scidocs / nomic | CRC alpha=0.05 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.34% | 98.62% | 1.04% |

Evaluation losses and FiQA rejection at the chosen floor. nDCG@10 loss = no-floor hybrid minus chosen floor, mean over evaluation queries; Hit@10 loss = share of evaluation queries where the no-floor hybrid had a Hit@10 and the chosen floor's list does not (the CRC loss, averaged over evaluation queries); FiQA rejection = share of the 300 FiQA queries with an empty list:

| Run | Rule | Eval nDCG@10 loss median | 5th to 95th | Share of draws > 0.01 | Eval Hit@10 loss mean | Hit@10 loss 5th to 95th | Share of draws with Hit@10 loss > 0.02 | > 0.05 | FiQA rejection median | FiQA 5th to 95th | FiQA mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scifact / minilm | Hit@10 rule | 0.0029 | 0.0009 to 0.0463 | 12.3% | 0.0138 | 0.0033 to 0.0667 | 12.3% | 5.4% | 63.3% | 61.0% to 64.3% | 63.1% |
| scifact / minilm | Quality-bounded rule | 0.0029 | 0.0009 to 0.0250 | 9.4% | 0.0094 | 0.0033 to 0.0333 | 9.4% | 2.3% | 63.3% | 61.0% to 63.7% | 62.7% |
| scifact / minilm | CRC alpha=0.02 | 0.0029 | 0.0009 to 0.0250 | 9.8% | 0.0093 | 0.0033 to 0.0333 | 9.8% | 1.7% | 63.3% | 61.0% to 63.7% | 62.8% |
| scifact / minilm | CRC alpha=0.05 | 0.0250 | 0.0029 to 0.0767 | 62.5% | 0.0410 | 0.0067 to 0.1267 | 62.5% | 27.9% | 63.7% | 63.3% to 64.7% | 63.8% |
| nfcorpus / minilm | Hit@10 rule | 0.0017 | -0.0000 to 0.0142 | 9.3% | 0.0083 | 0.0000 to 0.0526 | 9.3% | 9.3% | 65.0% | 62.7% to 66.3% | 64.9% |
| nfcorpus / minilm | Quality-bounded rule | 0.0017 | -0.0000 to 0.0020 | 2.1% | 0.0032 | 0.0000 to 0.0093 | 2.5% | 2.1% | 65.0% | 62.7% to 66.3% | 64.5% |
| nfcorpus / minilm | CRC alpha=0.02 | 0.0017 | -0.0000 to 0.0142 | 9.3% | 0.0083 | 0.0000 to 0.0526 | 9.3% | 9.3% | 65.0% | 62.7% to 66.3% | 64.9% |
| nfcorpus / minilm | CRC alpha=0.05 | 0.0142 | 0.0017 to 0.0233 | 62.2% | 0.0411 | 0.0000 to 0.0650 | 62.2% | 62.2% | 66.3% | 65.0% to 66.3% | 66.2% |
| scidocs / minilm | Hit@10 rule | 0.0007 | 0.0007 to 0.0029 | 0.1% | 0.0086 | 0.0067 to 0.0144 | 0.1% | 0.1% | 28.3% | 28.3% to 34.3% | 29.7% |
| scidocs / minilm | Quality-bounded rule | 0.0007 | 0.0007 to 0.0029 | 0.1% | 0.0085 | 0.0067 to 0.0144 | 0.1% | 0.1% | 28.3% | 28.3% to 34.3% | 29.7% |
| scidocs / minilm | CRC alpha=0.02 | 0.0007 | 0.0007 to 0.0029 | 0.0% | 0.0073 | 0.0067 to 0.0144 | 0.0% | 0.0% | 28.3% | 28.3% to 34.3% | 28.8% |
| scidocs / minilm | CRC alpha=0.05 | 0.0029 | 0.0007 to 0.0029 | 0.6% | 0.0122 | 0.0067 to 0.0144 | 2.6% | 0.6% | 34.3% | 28.3% to 34.3% | 32.1% |
| scifact / nomic | Hit@10 rule | 0.0048 | 0.0048 to 0.0154 | 41.1% | 0.0133 | 0.0067 to 0.0200 | 1.6% | 1.6% | 60.0% | 60.0% to 64.7% | 61.9% |
| scifact / nomic | Quality-bounded rule | 0.0048 | 0.0048 to 0.0154 | 25.2% | 0.0110 | 0.0067 to 0.0200 | 1.4% | 1.4% | 60.0% | 60.0% to 64.7% | 61.2% |
| scifact / nomic | CRC alpha=0.02 | 0.0048 | 0.0048 to 0.0154 | 19.1% | 0.0103 | 0.0067 to 0.0200 | 1.6% | 1.6% | 60.0% | 60.0% to 64.7% | 60.9% |
| scifact / nomic | CRC alpha=0.05 | 0.0154 | 0.0048 to 0.0509 | 82.3% | 0.0367 | 0.0067 to 0.0900 | 27.2% | 27.2% | 64.7% | 60.0% to 64.7% | 63.8% |
| nfcorpus / nomic | Hit@10 rule | -0.0008 | -0.0008 to 0.0015 | 0.5% | 0.0024 | 0.0000 to 0.0093 | 1.7% | 0.0% | 51.0% | 10.7% to 65.3% | 43.3% |
| nfcorpus / nomic | Quality-bounded rule | -0.0008 | -0.0008 to 0.0003 | 0.0% | 0.0005 | 0.0000 to 0.0000 | 0.2% | 0.0% | 51.0% | 10.7% to 51.0% | 38.9% |
| nfcorpus / nomic | CRC alpha=0.02 | -0.0008 | -0.0008 to 0.0015 | 0.5% | 0.0024 | 0.0000 to 0.0093 | 1.7% | 0.0% | 51.0% | 10.7% to 65.3% | 43.3% |
| nfcorpus / nomic | CRC alpha=0.05 | 0.0015 | -0.0008 to 0.0141 | 17.1% | 0.0177 | 0.0000 to 0.0495 | 28.6% | 0.0% | 65.3% | 51.0% to 66.3% | 62.9% |
| scidocs / nomic | Hit@10 rule | 0.0033 | 0.0001 to 0.0033 | 1.1% | 0.0128 | 0.0000 to 0.0133 | 1.1% | 1.1% | 35.3% | 21.0% to 35.3% | 34.3% |
| scidocs / nomic | Quality-bounded rule | 0.0033 | 0.0001 to 0.0033 | 0.6% | 0.0126 | 0.0000 to 0.0133 | 0.6% | 0.6% | 35.3% | 21.0% to 35.3% | 34.2% |
| scidocs / nomic | CRC alpha=0.02 | 0.0033 | 0.0001 to 0.0033 | 0.0% | 0.0098 | 0.0000 to 0.0133 | 0.0% | 0.0% | 35.3% | 21.0% to 35.3% | 31.5% |
| scidocs / nomic | CRC alpha=0.05 | 0.0033 | 0.0033 to 0.0033 | 1.0% | 0.0138 | 0.0133 to 0.0133 | 1.0% | 1.0% | 35.3% | 35.3% to 35.3% | 35.3% |

## Monotonicity

Monotonicity check: calibration pool queries whose loss decreases somewhere as f rises (non-monotone loss; CRC requires monotone loss):

| Run | Pool queries with non-monotone loss |
|---|---|
| scifact / minilm | 0 of 809 |
| nfcorpus / minilm | 0 of 324 |
| scidocs / minilm | 0 of 1000 |
| scifact / nomic | 0 of 809 |
| nfcorpus / nomic | 0 of 324 |
| scidocs / nomic | 0 of 1000 |
