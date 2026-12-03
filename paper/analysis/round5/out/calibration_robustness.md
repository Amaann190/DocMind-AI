# Calibration-sample robustness of the floor-selection rules

Produced by `paper/analysis/round5/calibration_robustness.py`. Every number below is computed by that script.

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
- `paper/analysis/round4/out/calibration.md`
- `data/benchmarks/<dataset>/qrels/*.tsv`

5,000 calibration samples of 100 queries per run and design, seed 20261125. Rules (round four): **Hit@10 rule** = highest floor whose calibration Hit@10 is at least 98% of the no-floor hybrid's; **quality-bounded rule** = highest floor that also keeps the calibration mean nDCG@10 loss at most 0.01 and turns at most 2 answerable lists newly empty. If no floor qualifies the no-floor hybrid is used (column `none`). Loss is evaluation nDCG@10 of the no-floor hybrid minus that of the chosen floor, mean over evaluation queries; rankings are the saved `hybrid_no_floor` and `floor_*` lists. SciFact and NFCorpus use the historical paper sweeps (as round four's calibration.py, the only saved sweeps with the 809-query SciFact and 324-query NFCorpus pools; their `floor_*` lists are the app's 1-term rule); SciDocs uses the round-four sweep. Pools by collection: scifact / nomic: 809 train queries; evaluation set fixed at the 300 test queries; nfcorpus / nomic: 324 dev queries; evaluation set fixed at the 323 test queries; scidocs / nomic: 1000 test queries (900 evaluation + 100 saved calibration); each draw's evaluation set is the other 900.

## A. Random calibration samples of 100 distinct queries from the pool

SciFact: 809 train queries, evaluated on the fixed 300 test queries (the round-four 'training draws' design). NFCorpus: 324 dev queries, evaluated on the fixed 323 test queries (the NFCorpus dev-to-test direction; there is no saved larger NFCorpus pool). SciDocs: the 1,000 test queries (round four saved 100 as calibration sample and 900 as evaluation); each draw takes 100 of the 1,000 as calibration queries and evaluates on the remaining 900, because round four has no other SciDocs pool. Draws use `default_rng(20261125)` and `rng.choice(pool, 100, replace=False)` in sequence over a pool sorted by query ID, as round four's SciFact training draws.

Share of draws choosing each floor:

| Run | Design | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scifact / nomic | pool | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 5.64% | 27.98% | 61.30% | 5.08% |
| scifact / nomic | pool | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 6.88% | 43.46% | 47.32% | 2.34% |
| scifact / minilm | pool | Hit@10 | 3.32% | 27.84% | 35.86% | 12.08% | 16.60% | 3.70% | 0.60% | 0.00% | 0.00% |
| scifact / minilm | pool | Quality-bounded | 3.46% | 30.76% | 38.74% | 15.00% | 11.20% | 0.74% | 0.10% | 0.00% | 0.00% |
| nfcorpus / nomic | pool | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 36.08% | 56.54% | 7.26% | 0.12% |
| nfcorpus / nomic | pool | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 27.38% | 68.06% | 4.34% | 0.22% | 0.00% |
| nfcorpus / minilm | pool | Hit@10 | 8.98% | 51.52% | 35.72% | 2.62% | 0.88% | 0.18% | 0.00% | 0.04% | 0.06% |
| nfcorpus / minilm | pool | Quality-bounded | 16.06% | 62.50% | 19.82% | 1.20% | 0.38% | 0.02% | 0.00% | 0.02% | 0.00% |
| scidocs / nomic | pool | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.08% | 64.00% | 9.92% |
| scidocs / nomic | pool | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 26.94% | 68.02% | 5.04% |
| scidocs / minilm | pool | Hit@10 | 0.06% | 9.54% | 26.70% | 32.30% | 23.22% | 7.78% | 0.36% | 0.04% | 0.00% |
| scidocs / minilm | pool | Quality-bounded | 0.06% | 9.76% | 27.60% | 36.70% | 22.22% | 3.60% | 0.06% | 0.00% | 0.00% |

Evaluation nDCG@10 loss (no floor minus chosen floor; positive means the floor hurts) and FiQA rejection (share of the 300 FiQA queries with an empty list) at the chosen floor:

| Run | Design | Rule | Median eval loss | 5th to 95th percentile | Mean | Draws with loss > 0.01 | FiQA rejection median | FiQA 5th to 95th | FiQA mean |
|---|---|---|---|---|---|---|---|---|---|
| scifact / nomic | pool | Hit@10 | 0.0154 | -0.0001 to 0.0509 | 0.0134 | 3319/5000 (66.4%) | 64.7% | 34.7% to 64.7% | 61.7% |
| scifact / nomic | pool | Quality-bounded | 0.0048 | -0.0001 to 0.0154 | 0.0106 | 2483/5000 (49.7%) | 60.0% | 34.7% to 64.7% | 60.6% |
| scifact / minilm | pool | Hit@10 | 0.0029 | 0.0009 to 0.0463 | 0.0146 | 1649/5000 (33.0%) | 63.3% | 61.0% to 64.3% | 62.5% |
| scifact / minilm | pool | Quality-bounded | 0.0029 | 0.0009 to 0.0463 | 0.0108 | 1352/5000 (27.0%) | 63.3% | 61.0% to 64.3% | 62.3% |
| nfcorpus / nomic | pool | Hit@10 | 0.0015 | -0.0008 to 0.0088 | 0.0012 | 6/5000 (0.1%) | 65.3% | 51.0% to 66.3% | 60.2% |
| nfcorpus / nomic | pool | Quality-bounded | -0.0008 | -0.0008 to 0.0003 | -0.0004 | 0/5000 (0.0%) | 51.0% | 10.7% to 51.0% | 40.6% |
| nfcorpus / minilm | pool | Hit@10 | 0.0020 | -0.0000 to 0.0020 | 0.0018 | 14/5000 (0.3%) | 65.0% | 62.7% to 66.3% | 65.3% |
| nfcorpus / minilm | pool | Quality-bounded | 0.0020 | -0.0000 to 0.0020 | 0.0016 | 2/5000 (0.0%) | 65.0% | 62.7% to 66.3% | 64.9% |
| scidocs / nomic | pool | Hit@10 | 0.0025 | -0.0000 to 0.0170 | 0.0034 | 496/5000 (9.9%) | 35.3% | 21.0% to 37.3% | 31.8% |
| scidocs / nomic | pool | Quality-bounded | 0.0025 | -0.0000 to 0.0169 | 0.0027 | 252/5000 (5.0%) | 35.3% | 21.0% to 37.3% | 31.6% |
| scidocs / minilm | pool | Hit@10 | 0.0026 | 0.0001 to 0.0204 | 0.0048 | 409/5000 (8.2%) | 34.3% | 17.7% to 37.3% | 32.0% |
| scidocs / minilm | pool | Quality-bounded | 0.0025 | 0.0001 to 0.0094 | 0.0039 | 183/5000 (3.7%) | 34.3% | 17.7% to 37.0% | 31.7% |

## B. Round-four selection stability: bootstrap of the saved 100 calibration queries

5,000 resamples with replacement of the run's saved 100 calibration queries (`default_rng(20261125).integers(100, (5000, 100))`), evaluated on the run's fixed evaluation set (SciFact 300 test, NFCorpus 323 test, SciDocs 900). This is the design behind round four's selection-share table.

Share of draws choosing each floor:

| Run | Design | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scifact / nomic | bootstrap | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 58.94% | 39.46% | 1.60% |
| scifact / nomic | bootstrap | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 74.76% | 23.86% | 1.38% |
| scifact / minilm | bootstrap | Hit@10 | 0.00% | 12.86% | 74.88% | 6.84% | 0.58% | 2.16% | 2.30% | 0.34% | 0.04% |
| scifact / minilm | bootstrap | Quality-bounded | 0.00% | 31.32% | 59.28% | 7.14% | 1.08% | 0.58% | 0.58% | 0.02% | 0.00% |
| nfcorpus / nomic | bootstrap | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 26.00% | 54.34% | 18.00% | 1.12% | 0.54% |
| nfcorpus / nomic | bootstrap | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 31.72% | 63.58% | 4.48% | 0.20% | 0.02% |
| nfcorpus / minilm | bootstrap | Hit@10 | 27.42% | 32.44% | 30.80% | 0.00% | 0.00% | 5.00% | 0.00% | 2.68% | 1.66% |
| nfcorpus / minilm | bootstrap | Quality-bounded | 32.90% | 44.62% | 19.30% | 0.72% | 0.38% | 1.84% | 0.12% | 0.04% | 0.08% |
| scidocs / nomic | bootstrap | Hit@10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.66% | 91.24% | 1.10% |
| scidocs / nomic | bootstrap | Quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 7.68% | 91.68% | 0.64% |
| scidocs / minilm | bootstrap | Hit@10 | 0.00% | 0.00% | 76.48% | 23.40% | 0.02% | 0.10% | 0.00% | 0.00% | 0.00% |
| scidocs / minilm | bootstrap | Quality-bounded | 0.00% | 0.00% | 76.48% | 23.44% | 0.02% | 0.06% | 0.00% | 0.00% | 0.00% |

Evaluation nDCG@10 loss (no floor minus chosen floor; positive means the floor hurts) and FiQA rejection (share of the 300 FiQA queries with an empty list) at the chosen floor:

| Run | Design | Rule | Median eval loss | 5th to 95th percentile | Mean | Draws with loss > 0.01 | FiQA rejection median | FiQA 5th to 95th | FiQA mean |
|---|---|---|---|---|---|---|---|---|---|
| scifact / nomic | bootstrap | Hit@10 | 0.0048 | 0.0048 to 0.0154 | 0.0097 | 2053/5000 (41.1%) | 60.0% | 60.0% to 64.7% | 61.9% |
| scifact / nomic | bootstrap | Quality-bounded | 0.0048 | 0.0048 to 0.0154 | 0.0080 | 1262/5000 (25.2%) | 60.0% | 60.0% to 64.7% | 61.2% |
| scifact / minilm | bootstrap | Hit@10 | 0.0029 | 0.0009 to 0.0463 | 0.0077 | 613/5000 (12.3%) | 63.3% | 61.0% to 64.3% | 63.1% |
| scifact / minilm | bootstrap | Quality-bounded | 0.0029 | 0.0009 to 0.0250 | 0.0051 | 470/5000 (9.4%) | 63.3% | 61.0% to 63.7% | 62.7% |
| nfcorpus / nomic | bootstrap | Hit@10 | -0.0008 | -0.0008 to 0.0015 | 0.0001 | 27/5000 (0.5%) | 51.0% | 10.7% to 65.3% | 43.3% |
| nfcorpus / nomic | bootstrap | Quality-bounded | -0.0008 | -0.0008 to 0.0003 | -0.0004 | 1/5000 (0.0%) | 51.0% | 10.7% to 51.0% | 38.9% |
| nfcorpus / minilm | bootstrap | Hit@10 | 0.0017 | -0.0000 to 0.0142 | 0.0028 | 467/5000 (9.3%) | 65.0% | 62.7% to 66.3% | 64.9% |
| nfcorpus / minilm | bootstrap | Quality-bounded | 0.0017 | -0.0000 to 0.0020 | 0.0015 | 104/5000 (2.1%) | 65.0% | 62.7% to 66.3% | 64.5% |
| scidocs / nomic | bootstrap | Hit@10 | 0.0033 | 0.0001 to 0.0033 | 0.0032 | 55/5000 (1.1%) | 35.3% | 21.0% to 35.3% | 34.3% |
| scidocs / nomic | bootstrap | Quality-bounded | 0.0033 | 0.0001 to 0.0033 | 0.0031 | 32/5000 (0.6%) | 35.3% | 21.0% to 35.3% | 34.2% |
| scidocs / minilm | bootstrap | Hit@10 | 0.0007 | 0.0007 to 0.0029 | 0.0012 | 5/5000 (0.1%) | 28.3% | 28.3% to 34.3% | 29.7% |
| scidocs / minilm | bootstrap | Quality-bounded | 0.0007 | 0.0007 to 0.0029 | 0.0012 | 3/5000 (0.1%) | 28.3% | 28.3% to 34.3% | 29.7% |

## C. Reproduction of round-four calibration.md

Parsed from `paper/analysis/round4/out/calibration.md` and compared cell by cell with this script's numbers for SciFact and NFCorpus (identical sampling code and seed; SciDocs has no round-four counterpart). Mismatches: 0.

| Run | Quantity | Rule (round-four name) | Result |
|---|---|---|---|
| scifact / nomic | bootstrap shares (round-four stability table) | old | match |
| scifact / nomic | bootstrap shares (round-four stability table) | new | match |
| scifact / minilm | bootstrap shares (round-four stability table) | old | match |
| scifact / minilm | bootstrap shares (round-four stability table) | new | match |
| nfcorpus / nomic | bootstrap shares (round-four stability table) | old | match |
| nfcorpus / nomic | bootstrap shares (round-four stability table) | new | match |
| nfcorpus / minilm | bootstrap shares (round-four stability table) | old | match |
| nfcorpus / minilm | bootstrap shares (round-four stability table) | new | match |
| scifact / nomic | 809-query draws: share with test loss > 0.01 | old | 3319/5000 (66.38%) matches round four |
| scifact / nomic | 809-query draws: floor shares | old | match |
| scifact / nomic | 809-query draws: share with test loss > 0.01 | new | 2483/5000 (49.66%) matches round four |
| scifact / nomic | 809-query draws: floor shares | new | match |
| scifact / minilm | 809-query draws: share with test loss > 0.01 | old | 1649/5000 (32.98%) matches round four |
| scifact / minilm | 809-query draws: floor shares | old | match |
| scifact / minilm | 809-query draws: share with test loss > 0.01 | new | 1352/5000 (27.04%) matches round four |
| scifact / minilm | 809-query draws: floor shares | new | match |
