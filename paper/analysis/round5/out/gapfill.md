# Gap fills: mxbai and nomic-with-prefix next to the nomic / minilm reference rows

Produced by `paper/analysis/round5/gapfill.py`. Every number below is computed by that script.

Input files:
- `paper/results/round4/sweep-scidocs-all-minilm-latest-plain-round4-refill.json`
- `paper/results/round4/sweep-scidocs-nomic-embed-text-latest-plain-round4-refill.json`
- `paper/results/round5/sweep-nfcorpus-dev-mxbai-embed-large-latest-plain-round4-refill.json`
- `paper/results/round5/sweep-scidocs-mxbai-embed-large-latest-plain-round4-refill.json`
- `paper/results/round5/sweep-scidocs-nomic-embed-text-latest-plain-prefix-round4-refill.json`
- `paper/results/round5/sweep-scifact-train-mxbai-embed-large-latest-plain-round4-refill.json`
- `paper/results/sweep-nfcorpus-all-minilm-latest-plain-kw2.json`
- `paper/results/sweep-nfcorpus-dev-all-minilm-latest-plain-kw2.json`
- `paper/results/sweep-nfcorpus-dev-nomic-embed-text-latest-plain-kw2.json`
- `paper/results/sweep-nfcorpus-mxbai-embed-large-latest-plain.json`
- `paper/results/sweep-nfcorpus-nomic-embed-text-latest-plain-kw2.json`
- `paper/results/sweep-scifact-all-minilm-latest-plain-kw2.json`
- `paper/results/sweep-scifact-mxbai-embed-large-latest-plain.json`
- `paper/results/sweep-scifact-nomic-embed-text-latest-plain-kw2.json`
- `paper/results/sweep-scifact-train-all-minilm-latest-plain-kw2.json`
- `paper/results/sweep-scifact-train-nomic-embed-text-latest-plain-kw2.json`
- `paper/analysis/round4/out/calibration.md`
- `paper/analysis/round5/out/calibration_robustness.md`
- `paper/analysis/round4/out/scidocs_analysis.json`
- `data/benchmarks/<dataset>/qrels/*.tsv`


Rows marked `reference` are recomputed here from the existing nomic / minilm sweeps with the same code, seeds and rules as the round-four / round-five outputs and are asserted equal to them (see Reproduction checks); rows marked `NEW` are the gap fills. Seed 20261125. Floor rules (round four): **Hit@10 rule** (`old`) = highest floor retaining at least 98% of the no-floor hybrid's calibration Hit@10; **quality-bounded rule** (`new`) = also at most 0.01 calibration nDCG@10 loss and at most two newly empty answerable lists. Sections A and B use 5,000 random or bootstrap calibration samples of 100 queries (`calibration_robustness.py`); section C is round four's direction table (10,000 paired resamples, calibration bootstrap of 5,000); section D is round four's SciDocs calibration table (`exp_scidocs.py`: 100 calibration queries, 900 evaluation queries). Pools: SciFact 809 train queries (evaluated on the fixed 300 test queries), NFCorpus 324 dev queries (evaluated on the fixed 323 test queries), SciDocs 1,000 test queries (each draw evaluates on the other 900).

## A. Random calibration samples of 100 distinct queries from the pool

Share of draws choosing each floor:

|  | Run | Design | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | scifact / minilm | pool | Hit@10 | 3.32% | 27.84% | 35.86% | 12.08% | 16.60% | 3.70% | 0.60% | 0.00% | 0.00% |
| reference | scifact / minilm | pool | Quality-bounded | 3.46% | 30.76% | 38.74% | 15.00% | 11.20% | 0.74% | 0.10% | 0.00% | 0.00% |
| reference | scifact / nomic | pool | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 5.64% | 27.98% | 61.30% | 5.08% |
| reference | scifact / nomic | pool | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 6.88% | 43.46% | 47.32% | 2.34% |
| NEW | scifact / mxbai | pool | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 1.42% | 38.52% | 33.92% | 25.54% | 0.60% |
| NEW | scifact / mxbai | pool | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 1.56% | 44.56% | 31.22% | 22.46% | 0.20% |
| reference | nfcorpus / minilm | pool | Hit@10 | 8.98% | 51.52% | 35.72% | 2.62% | 0.88% | 0.18% | 0.00% | 0.04% | 0.06% |
| reference | nfcorpus / minilm | pool | Quality-bounded | 16.06% | 62.50% | 19.82% | 1.20% | 0.38% | 0.02% | 0.00% | 0.02% | 0.00% |
| reference | nfcorpus / nomic | pool | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 36.08% | 56.54% | 7.26% | 0.12% |
| reference | nfcorpus / nomic | pool | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 27.38% | 68.06% | 4.34% | 0.22% | 0.00% |
| NEW | nfcorpus / mxbai | pool | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 9.66% | 67.22% | 22.48% | 0.60% | 0.04% |
| NEW | nfcorpus / mxbai | pool | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 23.12% | 71.66% | 5.20% | 0.02% | 0.00% |
| reference | scidocs / minilm | pool | Hit@10 | 0.06% | 9.54% | 26.70% | 32.30% | 23.22% | 7.78% | 0.36% | 0.04% | 0.00% |
| reference | scidocs / minilm | pool | Quality-bounded | 0.06% | 9.76% | 27.60% | 36.70% | 22.22% | 3.60% | 0.06% | 0.00% | 0.00% |
| reference | scidocs / nomic | pool | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.08% | 64.00% | 9.92% |
| reference | scidocs / nomic | pool | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.94% | 68.02% | 5.04% |
| NEW | scidocs / mxbai | pool | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 49.30% | 50.70% |
| NEW | scidocs / mxbai | pool | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 52.92% | 47.08% |
| NEW | scidocs / nomic+prefix | pool | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.90% | 79.16% | 12.94% |
| NEW | scidocs / nomic+prefix | pool | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.94% | 83.04% | 9.02% |

Evaluation nDCG@10 loss (no floor minus chosen floor) and FiQA rejection (empty-list share of the 300 FiQA queries):

|  | Run | Design | Rule | Median eval loss | 5th to 95th percentile | Mean | Draws with loss > 0.01 | FiQA rejection median | FiQA 5th to 95th | FiQA mean |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | scifact / minilm | pool | Hit@10 | 0.0029 | 0.0009 to 0.0463 | 0.0146 | 1649/5000 (33.0%) | 63.3% | 61.0% to 64.3% | 62.5% |
| reference | scifact / minilm | pool | Quality-bounded | 0.0029 | 0.0009 to 0.0463 | 0.0108 | 1352/5000 (27.0%) | 63.3% | 61.0% to 64.3% | 62.3% |
| reference | scifact / nomic | pool | Hit@10 | 0.0154 | -0.0001 to 0.0509 | 0.0134 | 3319/5000 (66.4%) | 64.7% | 34.7% to 64.7% | 61.7% |
| reference | scifact / nomic | pool | Quality-bounded | 0.0048 | -0.0001 to 0.0154 | 0.0106 | 2483/5000 (49.7%) | 60.0% | 34.7% to 64.7% | 60.6% |
| NEW | scifact / mxbai | pool | Hit@10 | 0.0217 | 0.0021 to 0.0314 | 0.0165 | 3003/5000 (60.1%) | 64.7% | 61.0% to 64.7% | 63.0% |
| NEW | scifact / mxbai | pool | Quality-bounded | 0.0217 | 0.0021 to 0.0314 | 0.0149 | 2694/5000 (53.9%) | 64.7% | 61.0% to 64.7% | 62.7% |
| reference | nfcorpus / minilm | pool | Hit@10 | 0.0020 | -0.0000 to 0.0020 | 0.0018 | 14/5000 (0.3%) | 65.0% | 62.7% to 66.3% | 65.3% |
| reference | nfcorpus / minilm | pool | Quality-bounded | 0.0020 | -0.0000 to 0.0020 | 0.0016 | 2/5000 (0.0%) | 65.0% | 62.7% to 66.3% | 64.9% |
| reference | nfcorpus / nomic | pool | Hit@10 | 0.0015 | -0.0008 to 0.0088 | 0.0012 | 6/5000 (0.1%) | 65.3% | 51.0% to 66.3% | 60.2% |
| reference | nfcorpus / nomic | pool | Quality-bounded | -0.0008 | -0.0008 to 0.0003 | -0.0004 | 0/5000 (0.0%) | 51.0% | 10.7% to 51.0% | 40.6% |
| NEW | nfcorpus / mxbai | pool | Hit@10 | 0.0005 | -0.0007 to 0.0038 | 0.0012 | 32/5000 (0.6%) | 65.3% | 54.3% to 66.3% | 64.5% |
| NEW | nfcorpus / mxbai | pool | Quality-bounded | 0.0005 | -0.0007 to 0.0038 | 0.0004 | 1/5000 (0.0%) | 65.3% | 54.3% to 66.3% | 62.8% |
| reference | scidocs / minilm | pool | Hit@10 | 0.0026 | 0.0001 to 0.0204 | 0.0048 | 409/5000 (8.2%) | 34.3% | 17.7% to 37.3% | 32.0% |
| reference | scidocs / minilm | pool | Quality-bounded | 0.0025 | 0.0001 to 0.0094 | 0.0039 | 183/5000 (3.7%) | 34.3% | 17.7% to 37.0% | 31.7% |
| reference | scidocs / nomic | pool | Hit@10 | 0.0025 | -0.0000 to 0.0170 | 0.0034 | 496/5000 (9.9%) | 35.3% | 21.0% to 37.3% | 31.8% |
| reference | scidocs / nomic | pool | Quality-bounded | 0.0025 | -0.0000 to 0.0169 | 0.0027 | 252/5000 (5.0%) | 35.3% | 21.0% to 37.3% | 31.6% |
| NEW | scidocs / mxbai | pool | Hit@10 | 0.0044 | -0.0005 to 0.0064 | 0.0027 | 0/5000 (0.0%) | 37.3% | 34.3% to 37.3% | 35.9% |
| NEW | scidocs / mxbai | pool | Quality-bounded | 0.0003 | -0.0006 to 0.0064 | 0.0025 | 0/5000 (0.0%) | 34.3% | 34.3% to 37.3% | 35.7% |
| NEW | scidocs / nomic+prefix | pool | Hit@10 | 0.0012 | -0.0000 to 0.0138 | 0.0027 | 647/5000 (12.9%) | 27.3% | 4.0% to 36.7% | 26.7% |
| NEW | scidocs / nomic+prefix | pool | Quality-bounded | 0.0012 | -0.0000 to 0.0137 | 0.0022 | 451/5000 (9.0%) | 27.3% | 4.0% to 36.7% | 26.3% |

## B. Bootstrap of the saved 100 calibration queries (round-four selection stability)

|  | Run | Design | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | scifact / minilm | bootstrap | Hit@10 | 0.00% | 12.86% | 74.88% | 6.84% | 0.58% | 2.16% | 2.30% | 0.34% | 0.04% |
| reference | scifact / minilm | bootstrap | Quality-bounded | 0.00% | 31.32% | 59.28% | 7.14% | 1.08% | 0.58% | 0.58% | 0.02% | 0.00% |
| reference | scifact / nomic | bootstrap | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 58.94% | 39.46% | 1.60% |
| reference | scifact / nomic | bootstrap | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 74.76% | 23.86% | 1.38% |
| NEW | scifact / mxbai | bootstrap | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 36.66% | 59.76% | 2.92% | 0.66% |
| NEW | scifact / mxbai | bootstrap | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 45.60% | 50.82% | 2.98% | 0.60% |
| reference | nfcorpus / minilm | bootstrap | Hit@10 | 27.42% | 32.44% | 30.80% | 0.00% | 0.00% | 5.00% | 0.00% | 2.68% | 1.66% |
| reference | nfcorpus / minilm | bootstrap | Quality-bounded | 32.90% | 44.62% | 19.30% | 0.72% | 0.38% | 1.84% | 0.12% | 0.04% | 0.08% |
| reference | nfcorpus / nomic | bootstrap | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 26.00% | 54.34% | 18.00% | 1.12% | 0.54% |
| reference | nfcorpus / nomic | bootstrap | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 31.72% | 63.58% | 4.48% | 0.20% | 0.02% |
| NEW | nfcorpus / mxbai | bootstrap | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 91.20% | 8.58% | 0.22% | 0.00% |
| NEW | nfcorpus / mxbai | bootstrap | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 91.70% | 8.28% | 0.02% | 0.00% |
| reference | scidocs / minilm | bootstrap | Hit@10 | 0.00% | 0.00% | 76.48% | 23.40% | 0.02% | 0.10% | 0.00% | 0.00% | 0.00% |
| reference | scidocs / minilm | bootstrap | Quality-bounded | 0.00% | 0.00% | 76.48% | 23.44% | 0.02% | 0.06% | 0.00% | 0.00% | 0.00% |
| reference | scidocs / nomic | bootstrap | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.66% | 91.24% | 1.10% |
| reference | scidocs / nomic | bootstrap | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.68% | 91.68% | 0.64% |
| NEW | scidocs / mxbai | bootstrap | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 70.42% | 29.58% |
| NEW | scidocs / mxbai | bootstrap | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 79.32% | 20.68% |
| NEW | scidocs / nomic+prefix | bootstrap | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 84.88% | 15.12% |
| NEW | scidocs / nomic+prefix | bootstrap | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 90.20% | 9.80% |

|  | Run | Design | Rule | Median eval loss | 5th to 95th percentile | Mean | Draws with loss > 0.01 | FiQA rejection median | FiQA 5th to 95th | FiQA mean |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | scifact / minilm | bootstrap | Hit@10 | 0.0029 | 0.0009 to 0.0463 | 0.0077 | 613/5000 (12.3%) | 63.3% | 61.0% to 64.3% | 63.1% |
| reference | scifact / minilm | bootstrap | Quality-bounded | 0.0029 | 0.0009 to 0.0250 | 0.0051 | 470/5000 (9.4%) | 63.3% | 61.0% to 63.7% | 62.7% |
| reference | scifact / nomic | bootstrap | Hit@10 | 0.0048 | 0.0048 to 0.0154 | 0.0097 | 2053/5000 (41.1%) | 60.0% | 60.0% to 64.7% | 61.9% |
| reference | scifact / nomic | bootstrap | Quality-bounded | 0.0048 | 0.0048 to 0.0154 | 0.0080 | 1262/5000 (25.2%) | 60.0% | 60.0% to 64.7% | 61.2% |
| NEW | scifact / mxbai | bootstrap | Hit@10 | 0.0217 | 0.0021 to 0.0217 | 0.0150 | 3167/5000 (63.3%) | 64.7% | 61.0% to 64.7% | 63.3% |
| NEW | scifact / mxbai | bootstrap | Quality-bounded | 0.0217 | 0.0021 to 0.0217 | 0.0132 | 2720/5000 (54.4%) | 64.7% | 61.0% to 64.7% | 63.0% |
| reference | nfcorpus / minilm | bootstrap | Hit@10 | 0.0017 | -0.0000 to 0.0142 | 0.0028 | 467/5000 (9.3%) | 65.0% | 62.7% to 66.3% | 64.9% |
| reference | nfcorpus / minilm | bootstrap | Quality-bounded | 0.0017 | -0.0000 to 0.0020 | 0.0015 | 104/5000 (2.1%) | 65.0% | 62.7% to 66.3% | 64.5% |
| reference | nfcorpus / nomic | bootstrap | Hit@10 | -0.0008 | -0.0008 to 0.0015 | 0.0001 | 27/5000 (0.5%) | 51.0% | 10.7% to 65.3% | 43.3% |
| reference | nfcorpus / nomic | bootstrap | Quality-bounded | -0.0008 | -0.0008 to 0.0003 | -0.0004 | 1/5000 (0.0%) | 51.0% | 10.7% to 51.0% | 38.9% |
| NEW | nfcorpus / mxbai | bootstrap | Hit@10 | 0.0005 | 0.0005 to 0.0038 | 0.0008 | 11/5000 (0.2%) | 65.3% | 65.3% to 66.3% | 65.4% |
| NEW | nfcorpus / mxbai | bootstrap | Quality-bounded | 0.0005 | 0.0005 to 0.0038 | 0.0008 | 1/5000 (0.0%) | 65.3% | 65.3% to 66.3% | 65.4% |
| reference | scidocs / minilm | bootstrap | Hit@10 | 0.0007 | 0.0007 to 0.0029 | 0.0012 | 5/5000 (0.1%) | 28.3% | 28.3% to 34.3% | 29.7% |
| reference | scidocs / minilm | bootstrap | Quality-bounded | 0.0007 | 0.0007 to 0.0029 | 0.0012 | 3/5000 (0.1%) | 28.3% | 28.3% to 34.3% | 29.7% |
| reference | scidocs / nomic | bootstrap | Hit@10 | 0.0033 | 0.0001 to 0.0033 | 0.0032 | 55/5000 (1.1%) | 35.3% | 21.0% to 35.3% | 34.3% |
| reference | scidocs / nomic | bootstrap | Quality-bounded | 0.0033 | 0.0001 to 0.0033 | 0.0031 | 32/5000 (0.6%) | 35.3% | 21.0% to 35.3% | 34.2% |
| NEW | scidocs / mxbai | bootstrap | Hit@10 | -0.0003 | -0.0003 to 0.0046 | 0.0012 | 0/5000 (0.0%) | 34.3% | 34.3% to 37.3% | 35.2% |
| NEW | scidocs / mxbai | bootstrap | Quality-bounded | -0.0003 | -0.0003 to 0.0046 | 0.0007 | 0/5000 (0.0%) | 34.3% | 34.3% to 37.3% | 35.0% |
| NEW | scidocs / nomic+prefix | bootstrap | Hit@10 | 0.0015 | 0.0015 to 0.0129 | 0.0033 | 756/5000 (15.1%) | 27.3% | 27.3% to 36.7% | 28.7% |
| NEW | scidocs / nomic+prefix | bootstrap | Quality-bounded | 0.0015 | 0.0015 to 0.0129 | 0.0027 | 490/5000 (9.8%) | 27.3% | 27.3% to 36.7% | 28.2% |

## C. Calibration → evaluation rows (round-four `calibration.md` format)

`scifact train → test` and `nfcorpus dev → test` use the main test sweep's 100 calibration queries (mxbai: the older plain test sweeps); `scifact test → train` and `nfcorpus train → dev` use the new train / dev pool sweeps (their `calib` group and 809 / 324 evaluation queries).

|  | Calibration → evaluation | Embedding | Eval n | Old f* | New f* | Eval nDCG@10 | Δ [95% CI] | Eval Hit@10 count | Eval empty count | FiQA empty at new f* | Calibration Δ | Calibration newly empty | Old eval Δ | Old-f* Δ [95% CI] | Old-f* Hit@10 (none → old f*) | Old-f* empty lists (none → old f*) | FiQA empty: none / 0.50 / old f* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | scifact train → test | nomic | 300 | 0.60 | 0.60 | 0.718346 → 0.713525 | -0.004821 [-0.013849, +0.001230] | 257 → 255 | 0 → 1 | 180/300 (60.00%) | +0.000000 | 0 | -0.004821 | -0.004821 [-0.013849, +0.001230] | 257 → 255 | 0 → 1 | 0 / 13 / 180 |
| reference | scifact train → test | minilm | 300 | 0.40 | 0.40 | 0.691257 → 0.688384 | -0.002873 [-0.012684, +0.004169] | 246 → 245 | 0 → 1 | 190/300 (63.33%) | -0.006667 | 1 | -0.002873 | -0.002873 [-0.012684, +0.004169] | 246 → 245 | 0 → 1 | 151 / 193 / 190 |
| reference | scifact train → test | mxbai | 300 | 0.60 | 0.60 | 0.733599 → 0.711942 | -0.021656 [-0.039185, -0.007199] | 261 → 253 | 0 → 2 | 194/300 (64.67%) | -0.008690 | 0 | -0.021656 | -0.021656 [-0.039185, -0.007199] | 261 → 253 | 0 → 2 | 0 / 131 / 194 |
| reference | nfcorpus dev → test | nomic | 323 | 0.55 | 0.55 | 0.333527 → 0.334367 | +0.000840 [-0.000348, +0.002392] | 238 → 238 | 0 → 8 | 153/300 (51.00%) | +0.000193 | 1 | +0.000840 | +0.000840 [-0.000348, +0.002392] | 238 → 238 | 0 → 8 | 0 / 32 / 153 |
| reference | nfcorpus dev → test | minilm | 323 | 0.35 | 0.35 | 0.326100 → 0.324139 | -0.001960 [-0.004894, +0.000529] | 226 → 226 | 12 → 13 | 195/300 (65.00%) | -0.001283 | 1 | -0.001960 | -0.001960 [-0.004894, +0.000529] | 226 → 226 | 12 → 13 | 188 / 199 / 195 |
| reference | nfcorpus dev → test | mxbai | 323 | 0.55 | 0.55 | 0.353184 → 0.352674 | -0.000511 [-0.002779, +0.001411] | 246 → 246 | 0 → 9 | 196/300 (65.33%) | +0.000000 | 0 | -0.000511 | -0.000511 [-0.002779, +0.001411] | 246 → 246 | 0 → 9 | 0 / 163 / 196 |
| reference | scifact test → train | nomic | 809 | 0.65 | 0.65 | 0.728358 → 0.717494 | -0.010863 [-0.019718, -0.003078] | 684 → 677 | 0 → 4 | 194/300 (64.67%) | -0.000986 | 0 | -0.010863 | -0.010863 [-0.019718, -0.003078] | 684 → 677 | 0 → 4 | 0 / 13 / 194 |
| reference | scifact test → train | minilm | 809 | 0.40 | 0.40 | 0.697248 → 0.693563 | -0.003685 [-0.010129, +0.002287] | 666 → 658 | 0 → 2 | 190/300 (63.33%) | +0.003691 | 0 | -0.003685 | -0.003685 [-0.010129, +0.002287] | 666 → 658 | 0 → 2 | 151 / 193 / 190 |
| NEW | scifact test → train | mxbai | 809 | 0.65 | 0.65 | 0.764361 → 0.746960 | -0.017401 [-0.027420, -0.008477] | 713 → 691 | 0 → 8 | 194/300 (64.67%) | +0.000515 | 0 | -0.017401 | -0.017401 [-0.027420, -0.008477] | 713 → 691 | 0 → 8 | 0 / 131 / 194 |
| reference | nfcorpus train → dev | nomic | 324 | 0.70 | 0.50 | 0.312927 → 0.312701 | -0.000226 [-0.000679, +0.000000] | 231 → 231 | 0 → 1 | 32/300 (10.67%) | -0.000663 | 0 | -0.037947 | -0.037947 [-0.051764, -0.025456] | 231 → 206 | 0 → 28 | 0 / 32 / 199 |
| reference | nfcorpus train → dev | minilm | 324 | 0.70 | 0.35 | 0.302509 → 0.299506 | -0.003003 [-0.005617, -0.000852] | 228 → 226 | 10 → 14 | 195/300 (65.00%) | -0.000708 | 1 | -0.041591 | -0.041591 [-0.057063, -0.027964] | 228 → 203 | 10 → 31 | 188 / 199 / 199 |
| NEW | nfcorpus train → dev | mxbai | 324 | 0.60 | 0.50 | 0.327101 → 0.326873 | -0.000229 [-0.000687, +0.000000] | 241 → 240 | 0 → 1 | 163/300 (54.33%) | +0.000898 | 1 | -0.009727 | -0.009727 [-0.017385, -0.003776] | 241 → 233 | 0 → 14 | 0 / 163 / 199 |

Calibration bootstrap selection shares for the rows above:

|  | Calibration → evaluation | Embedding | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | scifact train → test | nomic | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 58.94% | 39.46% | 1.60% |
| reference | scifact train → test | nomic | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 74.76% | 23.86% | 1.38% |
| reference | scifact train → test | minilm | old | 0.00% | 12.86% | 74.88% | 6.84% | 0.58% | 2.16% | 2.30% | 0.34% | 0.04% |
| reference | scifact train → test | minilm | new | 0.00% | 31.32% | 59.28% | 7.14% | 1.08% | 0.58% | 0.58% | 0.02% | 0.00% |
| reference | scifact train → test | mxbai | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 36.66% | 59.76% | 2.92% | 0.66% |
| reference | scifact train → test | mxbai | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 45.60% | 50.82% | 2.98% | 0.60% |
| reference | nfcorpus dev → test | nomic | old | 0.00% | 0.00% | 0.00% | 0.00% | 26.00% | 54.34% | 18.00% | 1.12% | 0.54% |
| reference | nfcorpus dev → test | nomic | new | 0.00% | 0.00% | 0.00% | 0.00% | 31.72% | 63.58% | 4.48% | 0.20% | 0.02% |
| reference | nfcorpus dev → test | minilm | old | 27.42% | 32.44% | 30.80% | 0.00% | 0.00% | 5.00% | 0.00% | 2.68% | 1.66% |
| reference | nfcorpus dev → test | minilm | new | 32.90% | 44.62% | 19.30% | 0.72% | 0.38% | 1.84% | 0.12% | 0.04% | 0.08% |
| reference | nfcorpus dev → test | mxbai | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 91.20% | 8.58% | 0.22% | 0.00% |
| reference | nfcorpus dev → test | mxbai | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 91.70% | 8.28% | 0.02% | 0.00% |
| reference | scifact test → train | nomic | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.56% | 72.92% | 0.52% |
| reference | scifact test → train | nomic | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.56% | 72.92% | 0.52% |
| reference | scifact test → train | minilm | old | 0.00% | 0.00% | 57.90% | 32.76% | 1.26% | 7.02% | 1.06% | 0.00% | 0.00% |
| reference | scifact test → train | minilm | new | 0.00% | 0.00% | 58.96% | 33.40% | 1.16% | 5.68% | 0.80% | 0.00% | 0.00% |
| NEW | scifact test → train | mxbai | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.56% | 73.16% | 0.28% |
| NEW | scifact test → train | mxbai | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.56% | 73.16% | 0.28% |
| reference | nfcorpus train → dev | nomic | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 9.52% | 11.96% | 0.00% | 78.52% |
| reference | nfcorpus train → dev | nomic | new | 0.00% | 0.00% | 0.00% | 0.00% | 57.92% | 31.44% | 4.76% | 4.50% | 1.38% |
| reference | nfcorpus train → dev | minilm | old | 7.50% | 5.22% | 0.00% | 0.00% | 0.00% | 0.00% | 23.20% | 0.00% | 64.08% |
| reference | nfcorpus train → dev | minilm | new | 16.90% | 46.70% | 0.38% | 2.10% | 0.32% | 4.84% | 23.18% | 0.36% | 5.22% |
| NEW | nfcorpus train → dev | mxbai | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 12.50% | 45.98% | 0.00% | 41.52% |
| NEW | nfcorpus train → dev | mxbai | new | 0.00% | 0.00% | 8.58% | 0.00% | 49.26% | 31.86% | 7.84% | 1.76% | 0.70% |

## D. SciDocs: 100 calibration queries → 900 evaluation queries (round-four `exp_scidocs.py` calibration table)

|  | Embedding | Eval n | Old f* (Hit@10 rule) | New f* (quality-bounded) | Eval nDCG@10 (no floor → new f*) | Δ [95% CI] | Eval Hit@10 count | Eval empty count | FiQA empty at new f* | Calibration Δ | Calibration newly empty | Old eval Δ | FiQA empty at default 0.50 | FiQA empty at old f* | FiQA empty at no floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | minilm | 900 | 0.40 | 0.40 | 0.197185 → 0.196457 | -0.000727 [-0.002198, +0.000595] | 533 → 527 | 0 → 2 | 85/300 (28.33%) | +0.001271 | 0 | -0.000727 | 111/300 (37.00%) | 85/300 (28.33%) | 14/300 (4.67%) |
| reference | nomic | 900 | 0.65 | 0.65 | 0.190249 → 0.186941 | -0.003309 [-0.005704, -0.001187] | 520 → 512 | 0 → 4 | 106/300 (35.33%) | +0.004860 | 0 | -0.003309 | 1/300 (0.33%) | 106/300 (35.33%) | 0/300 (0.00%) |
| NEW | mxbai | 900 | 0.65 | 0.65 | 0.206163 → 0.206416 | +0.000253 [-0.000931, +0.001937] | 553 → 553 | 0 → 2 | 103/300 (34.33%) | +0.001021 | 0 | +0.000253 | 2/300 (0.67%) | 103/300 (34.33%) | 0/300 (0.00%) |
| NEW | nomic+prefix | 900 | 0.65 | 0.65 | 0.184946 → 0.183405 | -0.001541 [-0.002750, -0.000488] | 515 → 510 | 0 → 0 | 82/300 (27.33%) | +0.002062 | 0 | -0.001541 | 0/300 (0.00%) | 82/300 (27.33%) | 0/300 (0.00%) |

Selection shares (5,000 calibration bootstraps), SciDocs:

|  | Embedding | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | minilm | old | 0.00% | 0.00% | 76.48% | 23.40% | 0.02% | 0.10% | 0.00% | 0.00% | 0.00% |
| reference | minilm | new | 0.00% | 0.00% | 76.48% | 23.44% | 0.02% | 0.06% | 0.00% | 0.00% | 0.00% |
| reference | nomic | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.66% | 91.24% | 1.10% |
| reference | nomic | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.68% | 91.68% | 0.64% |
| NEW | mxbai | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 70.42% | 29.58% |
| NEW | mxbai | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 79.32% | 20.68% |
| NEW | nomic+prefix | old | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 84.88% | 15.12% |
| NEW | nomic+prefix | new | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 90.20% | 9.80% |

## Sweep metadata and mxbai-specific caveats

| File | Embedding | Dataset / split | Evaluation queries | Calibration split (queries) | Saved calibrated floor | keyword_min_terms | nomic_prefixes | `rerank` list | refill lists | kw2 lists | plain baselines saved | Generated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| paper/results/sweep-scifact-mxbai-embed-large-latest-plain.json | mxbai-embed-large:latest | scifact / test | 300 | train (100) | 0.6 | 1 | False | yes | no | no | alpha,alpha_source,calibration_ndcg_by_alpha,candidate_depth,rerank_depth,reranker,rrf_k | 2026-11-22 01:27 |
| paper/results/round5/sweep-scifact-train-mxbai-embed-large-latest-plain-round4-refill.json | mxbai-embed-large:latest | scifact / train | 809 | test (100) | 0.65 | 1 | False | no | yes | no | alpha,alpha_source,calibration_ndcg_by_alpha,candidate_depth,rerank_depth,reranker,rrf_k | 2026-12-03 03:16 |
| paper/results/sweep-nfcorpus-mxbai-embed-large-latest-plain.json | mxbai-embed-large:latest | nfcorpus / test | 323 | dev (100) | 0.55 | 1 | False | yes | no | no | alpha,alpha_source,calibration_ndcg_by_alpha,candidate_depth,rerank_depth,reranker,rrf_k | 2026-11-22 02:46 |
| paper/results/round5/sweep-nfcorpus-dev-mxbai-embed-large-latest-plain-round4-refill.json | mxbai-embed-large:latest | nfcorpus / dev | 324 | train (100) | 0.6 | 1 | False | no | yes | no | alpha,alpha_source,calibration_ndcg_by_alpha,candidate_depth,rerank_depth,reranker,rrf_k | 2026-12-03 01:47 |
| paper/results/round5/sweep-scidocs-mxbai-embed-large-latest-plain-round4-refill.json | mxbai-embed-large:latest | scidocs / test | 900 | test (held-out sample, removed from the evaluation queries) (100) | 0.65 | 1 | False | no | yes | no | alpha,alpha_source,calibration_ndcg_by_alpha,candidate_depth,rerank_depth,reranker,rrf_k | 2026-12-03 00:16 |
| paper/results/round4/sweep-scidocs-nomic-embed-text-latest-plain-round4-refill.json | nomic-embed-text:latest | scidocs / test | 900 | test (held-out sample, removed from the evaluation queries) (100) | 0.65 | 1 | False | yes | yes | no | alpha,alpha_source,calibration_ndcg_by_alpha,candidate_depth,rerank_depth,reranker,rrf_k | 2026-12-02 21:04 |
| paper/results/round5/sweep-scidocs-nomic-embed-text-latest-plain-prefix-round4-refill.json | nomic-embed-text:latest | scidocs / test | 900 | test (held-out sample, removed from the evaluation queries) (100) | 0.65 | 1 | True | no | yes | no | alpha,alpha_source,calibration_ndcg_by_alpha,candidate_depth,rerank_depth,reranker,rrf_k | 2026-12-03 02:33 |
| paper/results/round4/sweep-scidocs-all-minilm-latest-plain-round4-refill.json | all-minilm:latest | scidocs / test | 900 | test (held-out sample, removed from the evaluation queries) (100) | 0.4 | 1 | False | yes | yes | no | alpha,alpha_source,calibration_ndcg_by_alpha,candidate_depth,rerank_depth,reranker,rrf_k | 2026-12-02 20:40 |
| paper/results/sweep-scifact-train-nomic-embed-text-latest-plain-kw2.json | nomic-embed-text:latest | scifact / train | 809 | test (100) | 0.65 | 2 | False | yes | no | yes | alpha,alpha_source,calibration_ndcg_by_alpha,candidate_depth,rerank_depth,reranker,rrf_k | 2026-11-21 09:36 |
| paper/results/sweep-scifact-nomic-embed-text-latest-plain-kw2.json | nomic-embed-text:latest | scifact / test | 300 | train (100) | 0.6 | 2 | False | yes | no | yes | alpha,alpha_source,calibration_ndcg_by_alpha,candidate_depth,rerank_depth,reranker,rrf_k | 2026-11-21 18:40 |

- The 100 calibration queries of the SciFact train mxbai sweep (100 found among the 300 test queries of the older mxbai test sweep) have identical lists in both sweeps for hybrid_no_floor: 100/100, floor_0.60: 100/100, floor_0.70: 100/100; the two sweeps come from different code versions (the train/dev pool sweeps are round-four-refill reruns).
- NFCorpus: the dev mxbai sweep has 0 calibration queries in common with the older mxbai test sweep (its calibration queries come from `train`, the older one's from `dev`), so no list-by-list comparison between the two files is possible; the dev sweep's saved calibrated floor is reproduced by the Hit@10 rule (see checks).
- Round-five nomic SciDocs sweep (`paper/results/round5/sweep-scidocs-nomic-embed-text-latest-round4-refill.json`, with negatives) against the round-four nomic SciDocs sweep: `hybrid_no_floor` lists identical for 900/900 evaluation queries.

- Missing configs: the `rerank` column above shows which sweeps carry a `rerank` list. The round-five mxbai sweeps and the nomic-prefix SciDocs sweep have none (they were run without the cross-encoder rerank), unlike the older mxbai test sweeps; none of the quantities here use it (they read `hybrid_no_floor` and `floor_*` lists only). Lists saved in the mxbai SciDocs sweep: bm25_only, bm25_plain, convex, dense_plain, floor_0.35, floor_0.40, floor_0.45, floor_0.50, floor_0.55, floor_0.60, floor_0.65, floor_0.70, hybrid_no_floor, near_topic, query, refill_bm25_only, refill_floor_0.35, refill_floor_0.40, refill_floor_0.45, refill_floor_0.50, refill_floor_0.55, refill_floor_0.60, refill_floor_0.65, refill_floor_0.70, refill_hybrid_no_floor, refill_vector_only, rrf_plain, rrf_ungated, scores, vector_only.

- Config names: the mxbai files carry unsuffixed `floor_*` lists and no `kw2_*` lists (`keyword_min_terms` as in the table above). The nomic / minilm SciFact / NFCorpus reference sweeps are the `plain-kw2` files, which carry both unsuffixed `floor_*` and `kw2_*` lists; `calibration.py` and `calibration_robustness.py` read the unsuffixed `floor_*` lists of those files, as this script does, and this script reproduces their outputs exactly with that choice (reproduction checks). Note the `keyword_min_terms` column: the kw2 files record a different value there than the mxbai files.

- File naming: round-four SciDocs sweeps carry `-plain-` in the name (raw text, no task prefix); the round-five mxbai SciDocs sweep is named `...-mxbai-embed-large-latest-plain-round4-refill.json`, the prefix variant `...-nomic-embed-text-latest-plain-prefix-...`.

## Reproduction checks

150 of 150 checks passed (48 reference-row statistic rows compared with calibration_robustness.md in sections A and B).

- PASS: scifact / minilm pool Hit@10: shares equal calibration_robustness.md
- PASS: scifact / minilm pool Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: scifact / minilm pool Quality-bounded: shares equal calibration_robustness.md
- PASS: scifact / minilm pool Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: scifact / nomic pool Hit@10: shares equal calibration_robustness.md
- PASS: scifact / nomic pool Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: scifact / nomic pool Quality-bounded: shares equal calibration_robustness.md
- PASS: scifact / nomic pool Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: nfcorpus / minilm pool Hit@10: shares equal calibration_robustness.md
- PASS: nfcorpus / minilm pool Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: nfcorpus / minilm pool Quality-bounded: shares equal calibration_robustness.md
- PASS: nfcorpus / minilm pool Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: nfcorpus / nomic pool Hit@10: shares equal calibration_robustness.md
- PASS: nfcorpus / nomic pool Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: nfcorpus / nomic pool Quality-bounded: shares equal calibration_robustness.md
- PASS: nfcorpus / nomic pool Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: scidocs / minilm pool Hit@10: shares equal calibration_robustness.md
- PASS: scidocs / minilm pool Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: scidocs / minilm pool Quality-bounded: shares equal calibration_robustness.md
- PASS: scidocs / minilm pool Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: scidocs / nomic pool Hit@10: shares equal calibration_robustness.md
- PASS: scidocs / nomic pool Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: scidocs / nomic pool Quality-bounded: shares equal calibration_robustness.md
- PASS: scidocs / nomic pool Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: scifact / minilm bootstrap Hit@10: shares equal calibration_robustness.md
- PASS: scifact / minilm bootstrap Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: scifact / minilm bootstrap Quality-bounded: shares equal calibration_robustness.md
- PASS: scifact / minilm bootstrap Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: scifact / nomic bootstrap Hit@10: shares equal calibration_robustness.md
- PASS: scifact / nomic bootstrap Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: scifact / nomic bootstrap Quality-bounded: shares equal calibration_robustness.md
- PASS: scifact / nomic bootstrap Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: nfcorpus / minilm bootstrap Hit@10: shares equal calibration_robustness.md
- PASS: nfcorpus / minilm bootstrap Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: nfcorpus / minilm bootstrap Quality-bounded: shares equal calibration_robustness.md
- PASS: nfcorpus / minilm bootstrap Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: nfcorpus / nomic bootstrap Hit@10: shares equal calibration_robustness.md
- PASS: nfcorpus / nomic bootstrap Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: nfcorpus / nomic bootstrap Quality-bounded: shares equal calibration_robustness.md
- PASS: nfcorpus / nomic bootstrap Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: scidocs / minilm bootstrap Hit@10: shares equal calibration_robustness.md
- PASS: scidocs / minilm bootstrap Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: scidocs / minilm bootstrap Quality-bounded: shares equal calibration_robustness.md
- PASS: scidocs / minilm bootstrap Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: scidocs / nomic bootstrap Hit@10: shares equal calibration_robustness.md
- PASS: scidocs / nomic bootstrap Hit@10: loss / FiQA statistics equal calibration_robustness.md
- PASS: scidocs / nomic bootstrap Quality-bounded: shares equal calibration_robustness.md
- PASS: scidocs / nomic bootstrap Quality-bounded: loss / FiQA statistics equal calibration_robustness.md
- PASS: sweep-scifact-nomic-embed-text-latest-plain-kw2.json: 300 evaluation queries
- PASS: sweep-scifact-nomic-embed-text-latest-plain-kw2.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-scifact-nomic-embed-text-latest-plain-kw2.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: scifact train → test / nomic: row equals round-four calibration.md
- PASS: scifact train → test / nomic old: bootstrap selection shares equal round-four calibration.md
- PASS: scifact train → test / nomic new: bootstrap selection shares equal round-four calibration.md
- PASS: sweep-scifact-all-minilm-latest-plain-kw2.json: 300 evaluation queries
- PASS: sweep-scifact-all-minilm-latest-plain-kw2.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-scifact-all-minilm-latest-plain-kw2.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: scifact train → test / minilm: row equals round-four calibration.md
- PASS: scifact train → test / minilm old: bootstrap selection shares equal round-four calibration.md
- PASS: scifact train → test / minilm new: bootstrap selection shares equal round-four calibration.md
- PASS: sweep-scifact-mxbai-embed-large-latest-plain.json: 300 evaluation queries
- PASS: sweep-scifact-mxbai-embed-large-latest-plain.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-scifact-mxbai-embed-large-latest-plain.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: scifact train → test / mxbai: row equals round-four calibration.md
- PASS: scifact train → test / mxbai old: bootstrap selection shares equal round-four calibration.md
- PASS: scifact train → test / mxbai new: bootstrap selection shares equal round-four calibration.md
- PASS: sweep-nfcorpus-nomic-embed-text-latest-plain-kw2.json: 323 evaluation queries
- PASS: sweep-nfcorpus-nomic-embed-text-latest-plain-kw2.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-nfcorpus-nomic-embed-text-latest-plain-kw2.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: nfcorpus dev → test / nomic: row equals round-four calibration.md
- PASS: nfcorpus dev → test / nomic old: bootstrap selection shares equal round-four calibration.md
- PASS: nfcorpus dev → test / nomic new: bootstrap selection shares equal round-four calibration.md
- PASS: sweep-nfcorpus-all-minilm-latest-plain-kw2.json: 323 evaluation queries
- PASS: sweep-nfcorpus-all-minilm-latest-plain-kw2.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-nfcorpus-all-minilm-latest-plain-kw2.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: nfcorpus dev → test / minilm: row equals round-four calibration.md
- PASS: nfcorpus dev → test / minilm old: bootstrap selection shares equal round-four calibration.md
- PASS: nfcorpus dev → test / minilm new: bootstrap selection shares equal round-four calibration.md
- PASS: sweep-nfcorpus-mxbai-embed-large-latest-plain.json: 323 evaluation queries
- PASS: sweep-nfcorpus-mxbai-embed-large-latest-plain.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-nfcorpus-mxbai-embed-large-latest-plain.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: nfcorpus dev → test / mxbai: row equals round-four calibration.md
- PASS: nfcorpus dev → test / mxbai old: bootstrap selection shares equal round-four calibration.md
- PASS: nfcorpus dev → test / mxbai new: bootstrap selection shares equal round-four calibration.md
- PASS: sweep-scifact-train-nomic-embed-text-latest-plain-kw2.json: 809 evaluation queries
- PASS: sweep-scifact-train-nomic-embed-text-latest-plain-kw2.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-scifact-train-nomic-embed-text-latest-plain-kw2.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: scifact test → train / nomic: row equals round-four calibration.md
- PASS: scifact test → train / nomic old: bootstrap selection shares equal round-four calibration.md
- PASS: scifact test → train / nomic new: bootstrap selection shares equal round-four calibration.md
- PASS: sweep-scifact-train-all-minilm-latest-plain-kw2.json: 809 evaluation queries
- PASS: sweep-scifact-train-all-minilm-latest-plain-kw2.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-scifact-train-all-minilm-latest-plain-kw2.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: scifact test → train / minilm: row equals round-four calibration.md
- PASS: scifact test → train / minilm old: bootstrap selection shares equal round-four calibration.md
- PASS: scifact test → train / minilm new: bootstrap selection shares equal round-four calibration.md
- PASS: sweep-scifact-train-mxbai-embed-large-latest-plain-round4-refill.json: 809 evaluation queries
- PASS: sweep-scifact-train-mxbai-embed-large-latest-plain-round4-refill.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-scifact-train-mxbai-embed-large-latest-plain-round4-refill.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: scifact test → train / mxbai: calibration.md has no such row (gap fill)
- PASS: sweep-nfcorpus-dev-nomic-embed-text-latest-plain-kw2.json: 324 evaluation queries
- PASS: sweep-nfcorpus-dev-nomic-embed-text-latest-plain-kw2.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-nfcorpus-dev-nomic-embed-text-latest-plain-kw2.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: nfcorpus train → dev / nomic: row equals round-four calibration.md
- PASS: nfcorpus train → dev / nomic old: bootstrap selection shares equal round-four calibration.md
- PASS: nfcorpus train → dev / nomic new: bootstrap selection shares equal round-four calibration.md
- PASS: sweep-nfcorpus-dev-all-minilm-latest-plain-kw2.json: 324 evaluation queries
- PASS: sweep-nfcorpus-dev-all-minilm-latest-plain-kw2.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-nfcorpus-dev-all-minilm-latest-plain-kw2.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: nfcorpus train → dev / minilm: row equals round-four calibration.md
- PASS: nfcorpus train → dev / minilm old: bootstrap selection shares equal round-four calibration.md
- PASS: nfcorpus train → dev / minilm new: bootstrap selection shares equal round-four calibration.md
- PASS: sweep-nfcorpus-dev-mxbai-embed-large-latest-plain-round4-refill.json: 324 evaluation queries
- PASS: sweep-nfcorpus-dev-mxbai-embed-large-latest-plain-round4-refill.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-nfcorpus-dev-mxbai-embed-large-latest-plain-round4-refill.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: nfcorpus train → dev / mxbai: calibration.md has no such row (gap fill)
- PASS: sweep-scidocs-all-minilm-latest-plain-round4-refill.json: 900 evaluation queries
- PASS: sweep-scidocs-all-minilm-latest-plain-round4-refill.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-scidocs-all-minilm-latest-plain-round4-refill.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: scidocs / minilm hit98: selected floor equals scidocs_analysis.json
- PASS: scidocs / minilm hit98: eval hits / empty / newly empty equal scidocs_analysis.json
- PASS: scidocs / minilm hit98: calibration hits / empty / newly empty / Δ equal scidocs_analysis.json
- PASS: scidocs / minilm quality_bounded: selected floor equals scidocs_analysis.json
- PASS: scidocs / minilm quality_bounded: eval hits / empty / newly empty equal scidocs_analysis.json
- PASS: scidocs / minilm quality_bounded: calibration hits / empty / newly empty / Δ equal scidocs_analysis.json
- PASS: scidocs / minilm bounded: nDCG mean and 95% interval equal scidocs_analysis.json
- PASS: scidocs / minilm: FiQA empty counts at every floor equal scidocs_analysis.json
- PASS: scidocs / minilm old: selection shares equal scidocs_analysis.json
- PASS: scidocs / minilm new: selection shares equal scidocs_analysis.json
- PASS: sweep-scidocs-nomic-embed-text-latest-plain-round4-refill.json: 900 evaluation queries
- PASS: sweep-scidocs-nomic-embed-text-latest-plain-round4-refill.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-scidocs-nomic-embed-text-latest-plain-round4-refill.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: scidocs / nomic hit98: selected floor equals scidocs_analysis.json
- PASS: scidocs / nomic hit98: eval hits / empty / newly empty equal scidocs_analysis.json
- PASS: scidocs / nomic hit98: calibration hits / empty / newly empty / Δ equal scidocs_analysis.json
- PASS: scidocs / nomic quality_bounded: selected floor equals scidocs_analysis.json
- PASS: scidocs / nomic quality_bounded: eval hits / empty / newly empty equal scidocs_analysis.json
- PASS: scidocs / nomic quality_bounded: calibration hits / empty / newly empty / Δ equal scidocs_analysis.json
- PASS: scidocs / nomic bounded: nDCG mean and 95% interval equal scidocs_analysis.json
- PASS: scidocs / nomic: FiQA empty counts at every floor equal scidocs_analysis.json
- PASS: scidocs / nomic old: selection shares equal scidocs_analysis.json
- PASS: scidocs / nomic new: selection shares equal scidocs_analysis.json
- PASS: sweep-scidocs-mxbai-embed-large-latest-plain-round4-refill.json: 900 evaluation queries
- PASS: sweep-scidocs-mxbai-embed-large-latest-plain-round4-refill.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-scidocs-mxbai-embed-large-latest-plain-round4-refill.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: sweep-scidocs-nomic-embed-text-latest-plain-prefix-round4-refill.json: 900 evaluation queries
- PASS: sweep-scidocs-nomic-embed-text-latest-plain-prefix-round4-refill.json: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor
- PASS: sweep-scidocs-nomic-embed-text-latest-plain-prefix-round4-refill.json: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists
- PASS: SciDocs calibration query IDs identical across the four embeddings
- PASS: SciDocs FiQA query IDs identical across mxbai, nomic+prefix and nomic
