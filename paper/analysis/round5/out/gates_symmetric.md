# Symmetric gate comparison: DocMind floor vs max-similarity gate

Produced by `paper/analysis/round5/gates_symmetric.py`. Every number below is computed by that script.

Input files:
- `paper/results/round4/sweep-scifact-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round4/sweep-scifact-all-minilm-latest-round4-refill.json`
- `paper/results/round4/sweep-nfcorpus-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round4/sweep-nfcorpus-all-minilm-latest-round4-refill.json`
- `paper/results/round4/sweep-scidocs-nomic-embed-text-latest-plain-round4-refill.json`
- `paper/results/round4/sweep-scidocs-all-minilm-latest-plain-round4-refill.json`
- `paper/results/sweep-scifact-nomic-embed-text-latest-plain-kw2.json`
- `paper/results/sweep-scifact-all-minilm-latest-plain-kw2.json`
- `paper/results/sweep-nfcorpus-nomic-embed-text-latest-plain-kw2.json`
- `paper/results/sweep-nfcorpus-all-minilm-latest-plain-kw2.json`
- `data/benchmarks/<dataset>/qrels/*.tsv`
- `utils/llama_index/retrieval.py (gate logic read, not run)`


Bootstrap: 10,000 paired query resamples, percentile 95% intervals, seed 20261125, thresholds held fixed (same style as round four; the FiQA and evaluation resample index matrices are shared by all comparisons of a run). Max-sim gate: return the ungated chunk RRF ranking (`rrf_ungated`) when the highest dense cosine reaches the threshold, otherwise an empty list. DocMind: the saved `floor_*` lists, or an emulated floor (below). Rejection means an empty list. Near-topic rejection removes the positively judged documents' candidates (saved `near_topic` signals); DocMind rejects when no keyword evidence remains and the remaining max dense similarity is below max(0.3, floor), max-sim rejects below its threshold. Differences are max-sim minus DocMind, in percentage points for rejection rates.

## 1. Emulating the DocMind floor decision from saved signals

In `HybridRetriever._is_credible` a candidate chunk is kept if it is in the keyword-evidence set, or its dense similarity is at least the cutoff (0.3) and at least the floor. A query's list is therefore empty exactly when no candidate has keyword evidence and the maximum dense similarity `m` is below max(cutoff, floor). Keyword evidence is not saved for the real query (only for the leave-relevant-out near-topic case), so it is read per query from `floor_0.70` (nonempty with m < 0.70 implies evidence); it does not depend on the floor. The emulation then predicts emptiness for all nine configs (`hybrid_no_floor`, `floor_0.35`..`floor_0.70`); the table compares it with the saved lists. Eight of the nine configs per query are therefore tested against a decision rule fitted from the ninth, and the 'binding' column counts pairs where m is below the effective threshold, so the keyword flag actually decides the outcome.

| Run | Group | Queries | Query × config pairs | Binding pairs (m below threshold) | Mismatches | Agreement | Queries with keyword evidence |
|---|---|---|---|---|---|---|---|
| scifact / nomic | test | 300 | 2700 | 53 | 0 | 100.0000% | 24 |
| scifact / nomic | FiQA | 300 | 2700 | 1034 | 0 | 100.0000% | 106 |
| scifact / nomic | calib | 100 | 900 | 13 | 0 | 100.0000% | 7 |
| scifact / minilm | test | 300 | 2700 | 593 | 0 | 100.0000% | 187 |
| scifact / minilm | FiQA | 300 | 2700 | 2594 | 0 | 100.0000% | 106 |
| scifact / minilm | calib | 100 | 900 | 175 | 0 | 100.0000% | 54 |
| nfcorpus / nomic | test | 323 | 2907 | 369 | 0 | 100.0000% | 160 |
| nfcorpus / nomic | FiQA | 300 | 2700 | 1138 | 0 | 100.0000% | 101 |
| nfcorpus / nomic | calib | 100 | 900 | 110 | 0 | 100.0000% | 50 |
| nfcorpus / minilm | test | 323 | 2907 | 1325 | 0 | 100.0000% | 257 |
| nfcorpus / minilm | FiQA | 300 | 2700 | 2659 | 0 | 100.0000% | 101 |
| nfcorpus / minilm | calib | 100 | 900 | 427 | 0 | 100.0000% | 82 |
| scidocs / nomic | test | 900 | 8100 | 139 | 0 | 100.0000% | 107 |
| scidocs / nomic | FiQA | 300 | 2700 | 727 | 0 | 100.0000% | 185 |
| scidocs / nomic | calib | 100 | 900 | 20 | 0 | 100.0000% | 16 |
| scidocs / minilm | test | 900 | 8100 | 1831 | 0 | 100.0000% | 708 |
| scidocs / minilm | FiQA | 300 | 2700 | 2081 | 0 | 100.0000% | 188 |
| scidocs / minilm | calib | 100 | 900 | 205 | 0 | 100.0000% | 82 |

Overall: 49,014 of 49,014 pairs agree (100.0000%); among 15,493 binding pairs 15,493 agree. Consistency of the saved leave-relevant-out keyword flag with the full-query flag (a near-topic flag can be true only if the full-query flag is): 1,605 of 1,605 evaluation queries with m < 0.70 consistent.

Emptiness is therefore reproduced exactly (this also covers the no-floor hybrid, whose cutoff is 0.3). List contents cannot be emulated, because which chunks survive the gate depends on every candidate's dense score, and only the top score is saved. For a continuous threshold t the script emulates emptiness exactly and takes the nDCG@10 of the nearest grid list (ties go to the lower floor); if that grid list's emptiness disagrees with the emulation, an empty emulated list scores 0 and a nonempty one falls back to the nearest lower-floor nonempty list (counted as 'overridden'). The continuous floor is restricted to [0.35, 0.70], because keyword evidence is unknown for queries with m ≥ 0.70. Everything at or on the grid is exact. Continuous DocMind nDCG is approximate; the matched-retention tables show a lower/nearest/upper grid-list bracket.

## 2. Both gates on the grid {0.35, 0.40, ..., 0.70}: held-out calibration

Each gate takes the highest grid threshold whose calibration Hit@10 stays at or above 98% of its own reference (DocMind: no-floor hybrid; max-sim: ungated RRF, as in round four) on the run's saved calibration queries (100 queries; SciFact train sample, NFCorpus dev sample, SciDocs held-out sample). If no grid value qualifies the gate is off. The DocMind choice is asserted equal to the run's saved calibrated floor.

| Run | Calibration Hit@10 under DocMind gate | Calibration Hit@10 under max-sim gate | Test lists whose emulated emptiness disagrees with the nearest grid list |
|---|---|---|---|
| scifact / nomic | 88 of 88 (hybrid no floor) | 88 of 88 (ungated RRF) | 0 |
| scifact / minilm | 85 of 85 (hybrid no floor) | 85 of 85 (ungated RRF) | 0 |
| nfcorpus / nomic | 69 of 70 (hybrid no floor) | 69 of 70 (ungated RRF) | 0 |
| nfcorpus / minilm | 66 of 67 (hybrid no floor) | 68 of 68 (ungated RRF) | 0 |
| scidocs / nomic | 57 of 56 (hybrid no floor) | 56 of 56 (ungated RRF) | 0 |
| scidocs / minilm | 59 of 59 (hybrid no floor) | 58 of 59 (ungated RRF) | 0 |

| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| scifact / nomic | calibrated | 0.60 | 0.60 | 299 / 298 of 300 |
| scifact / minilm | calibrated | 0.40 | 0.40 | 299 / 295 of 300 |
| nfcorpus / nomic | calibrated | 0.55 | 0.55 | 315 / 303 of 323 |
| nfcorpus / minilm | calibrated | 0.35 | none | 310 / 323 of 323 |
| scidocs / nomic | calibrated | 0.65 | 0.65 | 896 / 885 of 900 |
| scidocs / minilm | calibrated | 0.40 | 0.50 | 898 / 854 of 900 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| scifact / nomic | calibrated | 180/300 (60.0%) | 271/300 (90.3%) | +30.3 [+25.3, +35.7] | 2/300 (0.7%) | 3/300 (1.0%) | +0.3 [+0.0, +1.0] |
| scifact / minilm | calibrated | 190/300 (63.3%) | 291/300 (97.0%) | +33.7 [+28.3, +39.0] | 7/300 (2.3%) | 13/300 (4.3%) | +2.0 [+0.7, +3.7] |
| nfcorpus / nomic | calibrated | 153/300 (51.0%) | 206/300 (68.7%) | +17.7 [+13.3, +22.0] | 14/323 (4.3%) | 24/323 (7.4%) | +3.1 [+1.2, +5.3] |
| nfcorpus / minilm | calibrated | 195/300 (65.0%) | 0/300 (0.0%) | -65.0 [-70.3, -59.7] | 27/323 (8.4%) | 0/323 (0.0%) | -8.4 [-11.5, -5.6] |
| scidocs / nomic | calibrated | 106/300 (35.3%) | 256/300 (85.3%) | +50.0 [+44.3, +55.7] | 5/900 (0.6%) | 18/900 (2.0%) | +1.4 [+0.8, +2.2] |
| scidocs / minilm | calibrated | 85/300 (28.3%) | 284/300 (94.7%) | +66.3 [+61.0, +71.7] | 2/900 (0.2%) | 57/900 (6.3%) | +6.1 [+4.6, +7.7] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| scifact / nomic | calibrated | 0.7205 | 0.7134 | 0.7174 | -0.0071 [-0.0167, +0.0000] | -0.0031 [-0.0084, +0.0000] | +0.0040 [-0.0030, +0.0129] |
| scifact / minilm | calibrated | 0.6919 | 0.6878 | 0.6865 | -0.0041 [-0.0140, +0.0036] | -0.0054 [-0.0142, +0.0000] | -0.0014 [-0.0145, +0.0109] |
| nfcorpus / nomic | calibrated | 0.3339 | 0.3348 | 0.3280 | +0.0008 [-0.0003, +0.0024] | -0.0059 [-0.0141, -0.0009] | -0.0068 [-0.0151, -0.0012] |
| nfcorpus / minilm | calibrated | 0.3279 | 0.3242 | 0.3279 | -0.0037 [-0.0087, +0.0007] | +0.0000 [+0.0000, +0.0000] | +0.0037 [-0.0007, +0.0087] |
| scidocs / nomic | calibrated | 0.1902 | 0.1869 | 0.1881 | -0.0033 [-0.0057, -0.0012] | -0.0022 [-0.0043, -0.0004] | +0.0011 [-0.0015, +0.0038] |
| scidocs / minilm | calibrated | 0.1971 | 0.1965 | 0.1903 | -0.0006 [-0.0019, +0.0006] | -0.0067 [-0.0107, -0.0034] | -0.0061 [-0.0103, -0.0025] |

## 3. Both gates continuous in [0.35, 0.70]: held-out calibration

Same rule with a continuous search: max-sim thresholds are the calibration max-sim values (plus 0.35 and 0.70); DocMind candidates are the grid values, the grid midpoints and the calibration max-sim values in range. DocMind nDCG uses nearest grid lists as described in section 1.

| Run | Calibration Hit@10 under DocMind gate | Calibration Hit@10 under max-sim gate | Test lists whose emulated emptiness disagrees with the nearest grid list |
|---|---|---|---|
| scifact / nomic | 88 of 88 (hybrid no floor) | 87 of 88 (ungated RRF) | 0 |
| scifact / minilm | 85 of 85 (hybrid no floor) | 84 of 85 (ungated RRF) | 3 |
| nfcorpus / nomic | 69 of 70 (hybrid no floor) | 69 of 70 (ungated RRF) | 1 |
| nfcorpus / minilm | 66 of 67 (hybrid no floor) | 68 of 68 (ungated RRF) | 2 |
| scidocs / nomic | 57 of 56 (hybrid no floor) | 55 of 56 (ungated RRF) | 4 |
| scidocs / minilm | 59 of 59 (hybrid no floor) | 58 of 59 (ungated RRF) | 1 |

| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| scifact / nomic | calibrated | 0.625 | 0.6449 | 299 / 286 of 300 |
| scifact / minilm | calibrated | 0.425 | 0.4238 | 296 / 289 of 300 |
| nfcorpus / nomic | calibrated | 0.5915 | 0.5695 | 306 / 289 of 323 |
| nfcorpus / minilm | calibrated | 0.375 | none | 308 / 323 of 323 |
| scidocs / nomic | calibrated | 0.675 | 0.6902 | 892 / 817 of 900 |
| scidocs / minilm | calibrated | 0.425 | 0.5131 | 897 / 841 of 900 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| scifact / nomic | calibrated | 191/300 (63.7%) | 298/300 (99.3%) | +35.7 [+30.3, +41.0] | 3/300 (1.0%) | 20/300 (6.7%) | +5.7 [+3.0, +8.3] |
| scifact / minilm | calibrated | 191/300 (63.7%) | 293/300 (97.7%) | +34.0 [+28.7, +39.3] | 11/300 (3.7%) | 20/300 (6.7%) | +3.0 [+1.0, +5.3] |
| nfcorpus / nomic | calibrated | 192/300 (64.0%) | 251/300 (83.7%) | +19.7 [+14.3, +25.0] | 34/323 (10.5%) | 46/323 (14.2%) | +3.7 [+0.3, +7.1] |
| nfcorpus / minilm | calibrated | 195/300 (65.0%) | 0/300 (0.0%) | -65.0 [-70.3, -59.7] | 32/323 (9.9%) | 0/323 (0.0%) | -9.9 [-13.3, -6.8] |
| scidocs / nomic | calibrated | 111/300 (37.0%) | 294/300 (98.0%) | +61.0 [+55.3, +66.7] | 11/900 (1.2%) | 110/900 (12.2%) | +11.0 [+9.0, +13.0] |
| scidocs / minilm | calibrated | 96/300 (32.0%) | 286/300 (95.3%) | +63.3 [+57.7, +68.7] | 3/900 (0.3%) | 74/900 (8.2%) | +7.9 [+6.1, +9.7] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| scifact / nomic | calibrated | 0.7205 | 0.7134 | 0.6931 | -0.0071 [-0.0167, +0.0000] | -0.0274 [-0.0464, -0.0110] | -0.0204 [-0.0383, -0.0054] |
| scifact / minilm | calibrated | 0.6919 | 0.6878 | 0.6798 | -0.0041 [-0.0140, +0.0036] | -0.0121 [-0.0245, -0.0021] | -0.0080 [-0.0224, +0.0052] |
| nfcorpus / nomic | calibrated | 0.3339 | 0.3325 | 0.3247 | -0.0015 [-0.0056, +0.0023] | -0.0092 [-0.0178, -0.0028] | -0.0077 [-0.0174, +0.0002] |
| nfcorpus / minilm | calibrated | 0.3279 | 0.3235 | 0.3279 | -0.0043 [-0.0101, +0.0004] | +0.0000 [+0.0000, +0.0000] | +0.0043 [-0.0004, +0.0101] |
| scidocs / nomic | calibrated | 0.1902 | 0.1869 | 0.1806 | -0.0033 [-0.0057, -0.0012] | -0.0097 [-0.0135, -0.0063] | -0.0064 [-0.0099, -0.0030] |
| scidocs / minilm | calibrated | 0.1971 | 0.1965 | 0.1878 | -0.0006 [-0.0019, +0.0006] | -0.0092 [-0.0135, -0.0055] | -0.0086 [-0.0130, -0.0047] |

## 4. Matched retention, both on the grid (descriptive; thresholds set on the evaluation queries)

For each DocMind floor on the grid the max-sim threshold is the highest grid value retaining at least as many evaluation queries; if even 0.35 retains fewer the gate is off.

#### scifact / nomic
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| scifact / nomic | retention of 0.35 | 0.35 | 0.55 | 300 / 300 of 300 |
| scifact / nomic | retention of 0.40 | 0.40 | 0.55 | 300 / 300 of 300 |
| scifact / nomic | retention of 0.45 | 0.45 | 0.55 | 300 / 300 of 300 |
| scifact / nomic | retention of 0.50 | 0.50 | 0.55 | 300 / 300 of 300 |
| scifact / nomic | retention of 0.55 | 0.55 | 0.55 | 300 / 300 of 300 |
| scifact / nomic | retention of 0.60 (calibrated f*) | 0.60 | 0.55 | 299 / 300 of 300 |
| scifact / nomic | retention of 0.65 | 0.65 | 0.60 | 294 / 298 of 300 |
| scifact / nomic | retention of 0.70 | 0.70 | 0.60 | 289 / 298 of 300 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| scifact / nomic | retention of 0.35 | 0/300 (0.0%) | 145/300 (48.3%) | +48.3 [+42.7, +54.0] | 0/300 (0.0%) | 0/300 (0.0%) | +0.0 [+0.0, +0.0] |
| scifact / nomic | retention of 0.40 | 0/300 (0.0%) | 145/300 (48.3%) | +48.3 [+42.7, +54.0] | 0/300 (0.0%) | 0/300 (0.0%) | +0.0 [+0.0, +0.0] |
| scifact / nomic | retention of 0.45 | 0/300 (0.0%) | 145/300 (48.3%) | +48.3 [+42.7, +54.0] | 0/300 (0.0%) | 0/300 (0.0%) | +0.0 [+0.0, +0.0] |
| scifact / nomic | retention of 0.50 | 13/300 (4.3%) | 145/300 (48.3%) | +44.0 [+38.3, +49.7] | 0/300 (0.0%) | 0/300 (0.0%) | +0.0 [+0.0, +0.0] |
| scifact / nomic | retention of 0.55 | 103/300 (34.3%) | 145/300 (48.3%) | +14.0 [+10.3, +18.0] | 0/300 (0.0%) | 0/300 (0.0%) | +0.0 [+0.0, +0.0] |
| scifact / nomic | retention of 0.60 (calibrated f*) | 180/300 (60.0%) | 145/300 (48.3%) | -11.7 [-18.7, -5.0] | 2/300 (0.7%) | 0/300 (0.0%) | -0.7 [-1.7, +0.0] |
| scifact / nomic | retention of 0.65 | 194/300 (64.7%) | 271/300 (90.3%) | +25.7 [+19.7, +31.7] | 11/300 (3.7%) | 3/300 (1.0%) | -2.7 [-4.7, -0.7] |
| scifact / nomic | retention of 0.70 | 194/300 (64.7%) | 271/300 (90.3%) | +25.7 [+19.7, +31.7] | 22/300 (7.3%) | 3/300 (1.0%) | -6.3 [-9.3, -3.7] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| scifact / nomic | retention of 0.35 | 0.7205 | 0.7183 | 0.7205 | -0.0022 [-0.0059, +0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0022 [-0.0001, +0.0059] |
| scifact / nomic | retention of 0.40 | 0.7205 | 0.7183 | 0.7205 | -0.0022 [-0.0059, +0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0022 [-0.0001, +0.0059] |
| scifact / nomic | retention of 0.45 | 0.7205 | 0.7183 | 0.7205 | -0.0022 [-0.0059, +0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0022 [-0.0001, +0.0059] |
| scifact / nomic | retention of 0.50 | 0.7205 | 0.7183 | 0.7205 | -0.0022 [-0.0059, +0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0022 [-0.0001, +0.0059] |
| scifact / nomic | retention of 0.55 | 0.7205 | 0.7183 | 0.7205 | -0.0022 [-0.0059, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0022 [-0.0002, +0.0059] |
| scifact / nomic | retention of 0.60 (calibrated f*) | 0.7205 | 0.7134 | 0.7205 | -0.0071 [-0.0167, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0071 [+0.0000, +0.0167] |
| scifact / nomic | retention of 0.65 | 0.7205 | 0.7028 | 0.7174 | -0.0177 [-0.0332, -0.0051] | -0.0031 [-0.0084, +0.0000] | +0.0146 [+0.0022, +0.0300] |
| scifact / nomic | retention of 0.70 | 0.7205 | 0.6667 | 0.7174 | -0.0539 [-0.0793, -0.0310] | -0.0031 [-0.0084, +0.0000] | +0.0507 [+0.0276, +0.0758] |

#### scifact / minilm
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| scifact / minilm | retention of 0.35 | 0.35 | none | 300 / 300 of 300 |
| scifact / minilm | retention of 0.40 (calibrated f*) | 0.40 | none | 299 / 300 of 300 |
| scifact / minilm | retention of 0.45 | 0.45 | 0.40 | 291 / 295 of 300 |
| scifact / minilm | retention of 0.50 | 0.50 | 0.40 | 289 / 295 of 300 |
| scifact / minilm | retention of 0.55 | 0.55 | 0.40 | 284 / 295 of 300 |
| scifact / minilm | retention of 0.60 | 0.60 | 0.45 | 279 / 279 of 300 |
| scifact / minilm | retention of 0.65 | 0.65 | 0.45 | 274 / 279 of 300 |
| scifact / minilm | retention of 0.70 | 0.70 | 0.50 | 271 / 271 of 300 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| scifact / minilm | retention of 0.35 | 183/300 (61.0%) | 0/300 (0.0%) | -61.0 [-66.7, -55.7] | 3/300 (1.0%) | 0/300 (0.0%) | -1.0 [-2.3, +0.0] |
| scifact / minilm | retention of 0.40 (calibrated f*) | 190/300 (63.3%) | 0/300 (0.0%) | -63.3 [-68.7, -58.0] | 7/300 (2.3%) | 0/300 (0.0%) | -2.3 [-4.0, -0.7] |
| scifact / minilm | retention of 0.45 | 191/300 (63.7%) | 291/300 (97.0%) | +33.3 [+28.0, +38.7] | 15/300 (5.0%) | 13/300 (4.3%) | -0.7 [-3.0, +1.7] |
| scifact / minilm | retention of 0.50 | 193/300 (64.3%) | 291/300 (97.0%) | +32.7 [+27.0, +38.0] | 20/300 (6.7%) | 13/300 (4.3%) | -2.3 [-5.3, +0.3] |
| scifact / minilm | retention of 0.55 | 194/300 (64.7%) | 291/300 (97.0%) | +32.3 [+26.7, +37.7] | 36/300 (12.0%) | 13/300 (4.3%) | -7.7 [-11.7, -4.0] |
| scifact / minilm | retention of 0.60 | 194/300 (64.7%) | 296/300 (98.7%) | +34.0 [+28.3, +39.3] | 54/300 (18.0%) | 29/300 (9.7%) | -8.3 [-13.0, -3.7] |
| scifact / minilm | retention of 0.65 | 194/300 (64.7%) | 296/300 (98.7%) | +34.0 [+28.3, +39.3] | 64/300 (21.3%) | 29/300 (9.7%) | -11.7 [-16.7, -6.7] |
| scifact / minilm | retention of 0.70 | 194/300 (64.7%) | 298/300 (99.3%) | +34.7 [+29.3, +40.0] | 68/300 (22.7%) | 50/300 (16.7%) | -6.0 [-11.7, -0.3] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| scifact / minilm | retention of 0.35 | 0.6919 | 0.6898 | 0.6919 | -0.0021 [-0.0078, +0.0025] | +0.0000 [+0.0000, +0.0000] | +0.0021 [-0.0025, +0.0078] |
| scifact / minilm | retention of 0.40 (calibrated f*) | 0.6919 | 0.6878 | 0.6919 | -0.0041 [-0.0140, +0.0036] | +0.0000 [+0.0000, +0.0000] | +0.0041 [-0.0036, +0.0140] |
| scifact / minilm | retention of 0.45 | 0.6919 | 0.6657 | 0.6865 | -0.0262 [-0.0455, -0.0100] | -0.0054 [-0.0142, +0.0000] | +0.0208 [+0.0016, +0.0418] |
| scifact / minilm | retention of 0.50 | 0.6919 | 0.6445 | 0.6865 | -0.0474 [-0.0696, -0.0273] | -0.0054 [-0.0142, +0.0000] | +0.0419 [+0.0196, +0.0659] |
| scifact / minilm | retention of 0.55 | 0.6919 | 0.6325 | 0.6865 | -0.0594 [-0.0867, -0.0345] | -0.0054 [-0.0142, +0.0000] | +0.0540 [+0.0269, +0.0826] |
| scifact / minilm | retention of 0.60 | 0.6919 | 0.6146 | 0.6532 | -0.0773 [-0.1084, -0.0472] | -0.0387 [-0.0609, -0.0190] | +0.0385 [+0.0092, +0.0690] |
| scifact / minilm | retention of 0.65 | 0.6919 | 0.5737 | 0.6532 | -0.1182 [-0.1531, -0.0843] | -0.0387 [-0.0609, -0.0190] | +0.0795 [+0.0463, +0.1140] |
| scifact / minilm | retention of 0.70 | 0.6919 | 0.5582 | 0.6365 | -0.1338 [-0.1709, -0.0989] | -0.0554 [-0.0821, -0.0312] | +0.0784 [+0.0407, +0.1174] |

#### nfcorpus / nomic
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| nfcorpus / nomic | retention of 0.35 | 0.35 | 0.45 | 323 / 323 of 323 |
| nfcorpus / nomic | retention of 0.40 | 0.40 | 0.45 | 323 / 323 of 323 |
| nfcorpus / nomic | retention of 0.45 | 0.45 | 0.45 | 323 / 323 of 323 |
| nfcorpus / nomic | retention of 0.50 | 0.50 | 0.45 | 320 / 323 of 323 |
| nfcorpus / nomic | retention of 0.55 (calibrated f*) | 0.55 | 0.50 | 315 / 316 of 323 |
| nfcorpus / nomic | retention of 0.60 | 0.60 | 0.50 | 305 / 316 of 323 |
| nfcorpus / nomic | retention of 0.65 | 0.65 | 0.55 | 301 / 303 of 323 |
| nfcorpus / nomic | retention of 0.70 | 0.70 | 0.55 | 297 / 303 of 323 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| nfcorpus / nomic | retention of 0.35 | 0/300 (0.0%) | 2/300 (0.7%) | +0.7 [+0.0, +1.7] | 0/323 (0.0%) | 0/323 (0.0%) | +0.0 [+0.0, +0.0] |
| nfcorpus / nomic | retention of 0.40 | 0/300 (0.0%) | 2/300 (0.7%) | +0.7 [+0.0, +1.7] | 0/323 (0.0%) | 0/323 (0.0%) | +0.0 [+0.0, +0.0] |
| nfcorpus / nomic | retention of 0.45 | 2/300 (0.7%) | 2/300 (0.7%) | +0.0 [+0.0, +0.0] | 0/323 (0.0%) | 0/323 (0.0%) | +0.0 [+0.0, +0.0] |
| nfcorpus / nomic | retention of 0.50 | 31/300 (10.3%) | 2/300 (0.7%) | -9.7 [-13.0, -6.3] | 4/323 (1.2%) | 0/323 (0.0%) | -1.2 [-2.5, -0.3] |
| nfcorpus / nomic | retention of 0.55 (calibrated f*) | 153/300 (51.0%) | 43/300 (14.3%) | -36.7 [-43.0, -30.3] | 14/323 (4.3%) | 7/323 (2.2%) | -2.2 [-4.3, +0.0] |
| nfcorpus / nomic | retention of 0.60 | 196/300 (65.3%) | 43/300 (14.3%) | -51.0 [-57.3, -44.3] | 36/323 (11.1%) | 7/323 (2.2%) | -9.0 [-12.7, -5.6] |
| nfcorpus / nomic | retention of 0.65 | 199/300 (66.3%) | 206/300 (68.7%) | +2.3 [-4.3, +8.7] | 46/323 (14.2%) | 24/323 (7.4%) | -6.8 [-10.8, -3.1] |
| nfcorpus / nomic | retention of 0.70 | 199/300 (66.3%) | 206/300 (68.7%) | +2.3 [-4.3, +8.7] | 56/323 (17.3%) | 24/323 (7.4%) | -9.9 [-14.2, -5.6] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| nfcorpus / nomic | retention of 0.35 | 0.3339 | 0.3339 | 0.3339 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| nfcorpus / nomic | retention of 0.40 | 0.3339 | 0.3339 | 0.3339 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| nfcorpus / nomic | retention of 0.45 | 0.3339 | 0.3339 | 0.3339 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| nfcorpus / nomic | retention of 0.50 | 0.3339 | 0.3337 | 0.3339 | -0.0003 [-0.0008, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0003 [+0.0000, +0.0008] |
| nfcorpus / nomic | retention of 0.55 (calibrated f*) | 0.3339 | 0.3348 | 0.3320 | +0.0008 [-0.0003, +0.0024] | -0.0019 [-0.0048, +0.0000] | -0.0028 [-0.0056, -0.0005] |
| nfcorpus / nomic | retention of 0.60 | 0.3339 | 0.3325 | 0.3320 | -0.0015 [-0.0056, +0.0023] | -0.0019 [-0.0048, +0.0000] | -0.0004 [-0.0050, +0.0040] |
| nfcorpus / nomic | retention of 0.65 | 0.3339 | 0.3252 | 0.3280 | -0.0087 [-0.0177, -0.0011] | -0.0059 [-0.0141, -0.0009] | +0.0028 [-0.0086, +0.0136] |
| nfcorpus / nomic | retention of 0.70 | 0.3339 | 0.3199 | 0.3280 | -0.0141 [-0.0243, -0.0047] | -0.0059 [-0.0141, -0.0009] | +0.0081 [-0.0044, +0.0205] |

#### nfcorpus / minilm
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| nfcorpus / minilm | retention of 0.35 (calibrated f*) | 0.35 | none | 310 / 323 of 323 |
| nfcorpus / minilm | retention of 0.40 | 0.40 | none | 304 / 323 of 323 |
| nfcorpus / minilm | retention of 0.45 | 0.45 | none | 303 / 323 of 323 |
| nfcorpus / minilm | retention of 0.50 | 0.50 | none | 298 / 323 of 323 |
| nfcorpus / minilm | retention of 0.55 | 0.55 | none | 297 / 323 of 323 |
| nfcorpus / minilm | retention of 0.60 | 0.60 | none | 296 / 323 of 323 |
| nfcorpus / minilm | retention of 0.65 | 0.65 | none | 296 / 323 of 323 |
| nfcorpus / minilm | retention of 0.70 | 0.70 | none | 296 / 323 of 323 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| nfcorpus / minilm | retention of 0.35 (calibrated f*) | 195/300 (65.0%) | 0/300 (0.0%) | -65.0 [-70.3, -59.7] | 27/323 (8.4%) | 0/323 (0.0%) | -8.4 [-11.5, -5.6] |
| nfcorpus / minilm | retention of 0.40 | 199/300 (66.3%) | 0/300 (0.0%) | -66.3 [-71.7, -61.0] | 39/323 (12.1%) | 0/323 (0.0%) | -12.1 [-15.8, -8.7] |
| nfcorpus / minilm | retention of 0.45 | 199/300 (66.3%) | 0/300 (0.0%) | -66.3 [-71.7, -61.0] | 45/323 (13.9%) | 0/323 (0.0%) | -13.9 [-17.6, -10.2] |
| nfcorpus / minilm | retention of 0.50 | 199/300 (66.3%) | 0/300 (0.0%) | -66.3 [-71.7, -61.0] | 53/323 (16.4%) | 0/323 (0.0%) | -16.4 [-20.4, -12.4] |
| nfcorpus / minilm | retention of 0.55 | 199/300 (66.3%) | 0/300 (0.0%) | -66.3 [-71.7, -61.0] | 55/323 (17.0%) | 0/323 (0.0%) | -17.0 [-21.1, -13.0] |
| nfcorpus / minilm | retention of 0.60 | 199/300 (66.3%) | 0/300 (0.0%) | -66.3 [-71.7, -61.0] | 57/323 (17.6%) | 0/323 (0.0%) | -17.6 [-22.0, -13.6] |
| nfcorpus / minilm | retention of 0.65 | 199/300 (66.3%) | 0/300 (0.0%) | -66.3 [-71.7, -61.0] | 57/323 (17.6%) | 0/323 (0.0%) | -17.6 [-22.0, -13.6] |
| nfcorpus / minilm | retention of 0.70 | 199/300 (66.3%) | 0/300 (0.0%) | -66.3 [-71.7, -61.0] | 57/323 (17.6%) | 0/323 (0.0%) | -17.6 [-22.0, -13.6] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| nfcorpus / minilm | retention of 0.35 (calibrated f*) | 0.3279 | 0.3242 | 0.3279 | -0.0037 [-0.0087, +0.0007] | +0.0000 [+0.0000, +0.0000] | +0.0037 [-0.0007, +0.0087] |
| nfcorpus / minilm | retention of 0.40 | 0.3279 | 0.3245 | 0.3279 | -0.0034 [-0.0105, +0.0027] | +0.0000 [+0.0000, +0.0000] | +0.0034 [-0.0027, +0.0105] |
| nfcorpus / minilm | retention of 0.45 | 0.3279 | 0.3243 | 0.3279 | -0.0036 [-0.0121, +0.0040] | +0.0000 [+0.0000, +0.0000] | +0.0036 [-0.0040, +0.0121] |
| nfcorpus / minilm | retention of 0.50 | 0.3279 | 0.3192 | 0.3279 | -0.0087 [-0.0189, +0.0008] | +0.0000 [+0.0000, +0.0000] | +0.0087 [-0.0008, +0.0189] |
| nfcorpus / minilm | retention of 0.55 | 0.3279 | 0.3120 | 0.3279 | -0.0158 [-0.0281, -0.0045] | +0.0000 [+0.0000, +0.0000] | +0.0158 [+0.0045, +0.0281] |
| nfcorpus / minilm | retention of 0.60 | 0.3279 | 0.3091 | 0.3279 | -0.0187 [-0.0315, -0.0068] | +0.0000 [+0.0000, +0.0000] | +0.0187 [+0.0068, +0.0315] |
| nfcorpus / minilm | retention of 0.65 | 0.3279 | 0.3049 | 0.3279 | -0.0230 [-0.0359, -0.0107] | +0.0000 [+0.0000, +0.0000] | +0.0230 [+0.0107, +0.0359] |
| nfcorpus / minilm | retention of 0.70 | 0.3279 | 0.3030 | 0.3279 | -0.0249 [-0.0382, -0.0123] | +0.0000 [+0.0000, +0.0000] | +0.0249 [+0.0123, +0.0382] |

#### scidocs / nomic
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| scidocs / nomic | retention of 0.35 | 0.35 | 0.55 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.40 | 0.40 | 0.55 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.45 | 0.45 | 0.55 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.50 | 0.50 | 0.55 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.55 | 0.55 | 0.55 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.60 | 0.60 | 0.55 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.65 (calibrated f*) | 0.65 | 0.60 | 896 / 897 of 900 |
| scidocs / nomic | retention of 0.70 | 0.70 | 0.60 | 886 / 897 of 900 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| scidocs / nomic | retention of 0.35 | 0/300 (0.0%) | 32/300 (10.7%) | +10.7 [+7.3, +14.3] | 0/900 (0.0%) | 0/900 (0.0%) | +0.0 [+0.0, +0.0] |
| scidocs / nomic | retention of 0.40 | 0/300 (0.0%) | 32/300 (10.7%) | +10.7 [+7.3, +14.3] | 0/900 (0.0%) | 0/900 (0.0%) | +0.0 [+0.0, +0.0] |
| scidocs / nomic | retention of 0.45 | 0/300 (0.0%) | 32/300 (10.7%) | +10.7 [+7.3, +14.3] | 0/900 (0.0%) | 0/900 (0.0%) | +0.0 [+0.0, +0.0] |
| scidocs / nomic | retention of 0.50 | 1/300 (0.3%) | 32/300 (10.7%) | +10.3 [+7.0, +14.0] | 0/900 (0.0%) | 0/900 (0.0%) | +0.0 [+0.0, +0.0] |
| scidocs / nomic | retention of 0.55 | 11/300 (3.7%) | 32/300 (10.7%) | +7.0 [+4.3, +10.0] | 0/900 (0.0%) | 0/900 (0.0%) | +0.0 [+0.0, +0.0] |
| scidocs / nomic | retention of 0.60 | 63/300 (21.0%) | 32/300 (10.7%) | -10.3 [-15.7, -5.0] | 0/900 (0.0%) | 0/900 (0.0%) | +0.0 [+0.0, +0.0] |
| scidocs / nomic | retention of 0.65 (calibrated f*) | 106/300 (35.3%) | 141/300 (47.0%) | +11.7 [+4.7, +19.0] | 5/900 (0.6%) | 4/900 (0.4%) | -0.1 [-0.8, +0.6] |
| scidocs / nomic | retention of 0.70 | 112/300 (37.3%) | 141/300 (47.0%) | +9.7 [+2.3, +17.0] | 19/900 (2.1%) | 4/900 (0.4%) | -1.7 [-2.8, -0.7] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| scidocs / nomic | retention of 0.35 | 0.1902 | 0.1902 | 0.1902 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| scidocs / nomic | retention of 0.40 | 0.1902 | 0.1902 | 0.1902 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| scidocs / nomic | retention of 0.45 | 0.1902 | 0.1902 | 0.1902 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| scidocs / nomic | retention of 0.50 | 0.1902 | 0.1902 | 0.1902 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| scidocs / nomic | retention of 0.55 | 0.1902 | 0.1902 | 0.1902 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| scidocs / nomic | retention of 0.60 | 0.1902 | 0.1902 | 0.1902 | -0.0001 [-0.0003, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0001 [-0.0000, +0.0003] |
| scidocs / nomic | retention of 0.65 (calibrated f*) | 0.1902 | 0.1869 | 0.1902 | -0.0033 [-0.0057, -0.0012] | +0.0000 [+0.0000, +0.0000] | +0.0033 [+0.0012, +0.0057] |
| scidocs / nomic | retention of 0.70 | 0.1902 | 0.1745 | 0.1902 | -0.0157 [-0.0206, -0.0110] | +0.0000 [+0.0000, +0.0000] | +0.0157 [+0.0110, +0.0206] |

#### scidocs / minilm
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| scidocs / minilm | retention of 0.35 | 0.35 | 0.35 | 900 / 900 of 900 |
| scidocs / minilm | retention of 0.40 (calibrated f*) | 0.40 | 0.35 | 898 / 900 of 900 |
| scidocs / minilm | retention of 0.45 | 0.45 | 0.35 | 896 / 900 of 900 |
| scidocs / minilm | retention of 0.50 | 0.50 | 0.40 | 891 / 895 of 900 |
| scidocs / minilm | retention of 0.55 | 0.55 | 0.45 | 876 / 887 of 900 |
| scidocs / minilm | retention of 0.60 | 0.60 | 0.45 | 860 / 887 of 900 |
| scidocs / minilm | retention of 0.65 | 0.65 | 0.50 | 852 / 854 of 900 |
| scidocs / minilm | retention of 0.70 | 0.70 | 0.50 | 845 / 854 of 900 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| scidocs / minilm | retention of 0.35 | 53/300 (17.7%) | 109/300 (36.3%) | +18.7 [+14.3, +23.0] | 0/900 (0.0%) | 0/900 (0.0%) | +0.0 [+0.0, +0.0] |
| scidocs / minilm | retention of 0.40 (calibrated f*) | 85/300 (28.3%) | 109/300 (36.3%) | +8.0 [+2.0, +14.0] | 2/900 (0.2%) | 0/900 (0.0%) | -0.2 [-0.6, +0.0] |
| scidocs / minilm | retention of 0.45 | 103/300 (34.3%) | 109/300 (36.3%) | +2.0 [-4.7, +8.7] | 5/900 (0.6%) | 0/900 (0.0%) | -0.6 [-1.1, -0.1] |
| scidocs / minilm | retention of 0.50 | 111/300 (37.0%) | 199/300 (66.3%) | +29.3 [+22.3, +36.3] | 13/900 (1.4%) | 6/900 (0.7%) | -0.8 [-1.7, +0.0] |
| scidocs / minilm | retention of 0.55 | 112/300 (37.3%) | 260/300 (86.7%) | +49.3 [+43.0, +55.7] | 31/900 (3.4%) | 18/900 (2.0%) | -1.4 [-2.9, -0.1] |
| scidocs / minilm | retention of 0.60 | 112/300 (37.3%) | 260/300 (86.7%) | +49.3 [+43.0, +55.7] | 48/900 (5.3%) | 18/900 (2.0%) | -3.3 [-5.0, -1.8] |
| scidocs / minilm | retention of 0.65 | 112/300 (37.3%) | 284/300 (94.7%) | +57.3 [+51.7, +63.0] | 56/900 (6.2%) | 57/900 (6.3%) | +0.1 [-1.9, +2.1] |
| scidocs / minilm | retention of 0.70 | 112/300 (37.3%) | 284/300 (94.7%) | +57.3 [+51.7, +63.0] | 64/900 (7.1%) | 57/900 (6.3%) | -0.8 [-2.9, +1.3] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| scidocs / minilm | retention of 0.35 | 0.1971 | 0.1970 | 0.1971 | -0.0001 [-0.0005, +0.0004] | +0.0000 [+0.0000, +0.0000] | +0.0001 [-0.0004, +0.0005] |
| scidocs / minilm | retention of 0.40 (calibrated f*) | 0.1971 | 0.1965 | 0.1971 | -0.0006 [-0.0019, +0.0006] | +0.0000 [+0.0000, +0.0000] | +0.0006 [-0.0006, +0.0019] |
| scidocs / minilm | retention of 0.45 | 0.1971 | 0.1943 | 0.1971 | -0.0027 [-0.0051, -0.0005] | +0.0000 [+0.0000, +0.0000] | +0.0027 [+0.0005, +0.0051] |
| scidocs / minilm | retention of 0.50 | 0.1971 | 0.1901 | 0.1967 | -0.0069 [-0.0104, -0.0036] | -0.0004 [-0.0011, +0.0000] | +0.0066 [+0.0031, +0.0101] |
| scidocs / minilm | retention of 0.55 | 0.1971 | 0.1785 | 0.1962 | -0.0185 [-0.0240, -0.0132] | -0.0008 [-0.0018, -0.0001] | +0.0177 [+0.0124, +0.0233] |
| scidocs / minilm | retention of 0.60 | 0.1971 | 0.1637 | 0.1962 | -0.0334 [-0.0408, -0.0261] | -0.0008 [-0.0018, -0.0001] | +0.0326 [+0.0253, +0.0401] |
| scidocs / minilm | retention of 0.65 | 0.1971 | 0.1484 | 0.1903 | -0.0487 [-0.0571, -0.0405] | -0.0067 [-0.0107, -0.0034] | +0.0419 [+0.0335, +0.0507] |
| scidocs / minilm | retention of 0.70 | 0.1971 | 0.1417 | 0.1903 | -0.0554 [-0.0644, -0.0465] | -0.0067 [-0.0107, -0.0034] | +0.0486 [+0.0394, +0.0580] |

## 5. Matched retention, both continuous (descriptive; thresholds set on the evaluation queries)

The targets are the DocMind retention counts at each grid floor and at its continuous calibrated threshold t*. DocMind's threshold is the highest continuous floor in [0.35, 0.70] retaining at least the target; max-sim's is the highest observed max-sim value retaining at least the target (round-four rule, unbounded).

#### scifact / nomic
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| scifact / nomic | retention of 0.35 | 0.5859 | 0.5859 | 300 / 300 of 300 |
| scifact / nomic | retention of 0.40 | 0.5859 | 0.5859 | 300 / 300 of 300 |
| scifact / nomic | retention of 0.45 | 0.5859 | 0.5859 | 300 / 300 of 300 |
| scifact / nomic | retention of 0.50 | 0.5859 | 0.5859 | 300 / 300 of 300 |
| scifact / nomic | retention of 0.55 | 0.5859 | 0.5859 | 300 / 300 of 300 |
| scifact / nomic | retention of 0.60 | 0.6256 | 0.5981 | 299 / 299 of 300 |
| scifact / nomic | retention of 0.65 | 0.6526 | 0.6249 | 294 / 294 of 300 |
| scifact / nomic | retention of 0.70 | 0.70 | 0.6343 | 289 / 289 of 300 |
| scifact / nomic | retention of calibrated t* (0.625) | 0.6256 | 0.5981 | 299 / 299 of 300 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| scifact / nomic | retention of 0.35 | 170/300 (56.7%) | 250/300 (83.3%) | +26.7 [+21.7, +31.7] | 1/300 (0.3%) | 1/300 (0.3%) | +0.0 [+0.0, +0.0] |
| scifact / nomic | retention of 0.40 | 170/300 (56.7%) | 250/300 (83.3%) | +26.7 [+21.7, +31.7] | 1/300 (0.3%) | 1/300 (0.3%) | +0.0 [+0.0, +0.0] |
| scifact / nomic | retention of 0.45 | 170/300 (56.7%) | 250/300 (83.3%) | +26.7 [+21.7, +31.7] | 1/300 (0.3%) | 1/300 (0.3%) | +0.0 [+0.0, +0.0] |
| scifact / nomic | retention of 0.50 | 170/300 (56.7%) | 250/300 (83.3%) | +26.7 [+21.7, +31.7] | 1/300 (0.3%) | 1/300 (0.3%) | +0.0 [+0.0, +0.0] |
| scifact / nomic | retention of 0.55 | 170/300 (56.7%) | 250/300 (83.3%) | +26.7 [+21.7, +31.7] | 1/300 (0.3%) | 1/300 (0.3%) | +0.0 [+0.0, +0.0] |
| scifact / nomic | retention of 0.60 | 191/300 (63.7%) | 268/300 (89.3%) | +25.7 [+19.7, +31.7] | 3/300 (1.0%) | 1/300 (0.3%) | -0.7 [-1.7, +0.0] |
| scifact / nomic | retention of 0.65 | 194/300 (64.7%) | 292/300 (97.3%) | +32.7 [+27.0, +38.0] | 11/300 (3.7%) | 11/300 (3.7%) | +0.0 [-2.7, +2.7] |
| scifact / nomic | retention of 0.70 | 194/300 (64.7%) | 295/300 (98.3%) | +33.7 [+28.3, +39.0] | 22/300 (7.3%) | 16/300 (5.3%) | -2.0 [-5.3, +1.3] |
| scifact / nomic | retention of calibrated t* (0.625) | 191/300 (63.7%) | 268/300 (89.3%) | +25.7 [+19.7, +31.7] | 3/300 (1.0%) | 1/300 (0.3%) | -0.7 [-1.7, +0.0] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| scifact / nomic | retention of 0.35 | 0.7205 | 0.7155 | 0.7205 | -0.0050 [-0.0136, +0.0007] | +0.0000 [+0.0000, +0.0000] | +0.0050 [-0.0007, +0.0136] |
| scifact / nomic | retention of 0.40 | 0.7205 | 0.7155 | 0.7205 | -0.0050 [-0.0136, +0.0007] | +0.0000 [+0.0000, +0.0000] | +0.0050 [-0.0007, +0.0136] |
| scifact / nomic | retention of 0.45 | 0.7205 | 0.7155 | 0.7205 | -0.0050 [-0.0136, +0.0007] | +0.0000 [+0.0000, +0.0000] | +0.0050 [-0.0007, +0.0136] |
| scifact / nomic | retention of 0.50 | 0.7205 | 0.7155 | 0.7205 | -0.0050 [-0.0136, +0.0007] | +0.0000 [+0.0000, +0.0000] | +0.0050 [-0.0007, +0.0136] |
| scifact / nomic | retention of 0.55 | 0.7205 | 0.7155 | 0.7205 | -0.0050 [-0.0136, +0.0007] | +0.0000 [+0.0000, +0.0000] | +0.0050 [-0.0007, +0.0136] |
| scifact / nomic | retention of 0.60 | 0.7205 | 0.7062 | 0.7184 | -0.0143 [-0.0283, -0.0033] | -0.0021 [-0.0063, +0.0000] | +0.0122 [+0.0020, +0.0255] |
| scifact / nomic | retention of 0.65 | 0.7205 | 0.7028 | 0.7064 | -0.0177 [-0.0332, -0.0051] | -0.0141 [-0.0277, -0.0033] | +0.0036 [-0.0117, +0.0192] |
| scifact / nomic | retention of 0.70 | 0.7205 | 0.6667 | 0.6931 | -0.0539 [-0.0793, -0.0310] | -0.0274 [-0.0464, -0.0110] | +0.0264 [+0.0034, +0.0502] |
| scifact / nomic | retention of calibrated t* (0.625) | 0.7205 | 0.7062 | 0.7184 | -0.0143 [-0.0283, -0.0033] | -0.0021 [-0.0063, +0.0000] | +0.0122 [+0.0020, +0.0255] |

DocMind nDCG sensitivity to the grid list standing in for the continuous threshold (lower-floor list / nearest list / upper-floor list, mean nDCG@10 on the evaluation queries):

| Target | DocMind threshold | nDCG lower / nearest / upper | Overridden lists |
|---|---|---|---|
| 0.35 | 0.5859 | 0.7183 / 0.7155 / 0.7155 | 1 |
| 0.40 | 0.5859 | 0.7183 / 0.7155 / 0.7155 | 1 |
| 0.45 | 0.5859 | 0.7183 / 0.7155 / 0.7155 | 1 |
| 0.50 | 0.5859 | 0.7183 / 0.7155 / 0.7155 | 1 |
| 0.55 | 0.5859 | 0.7183 / 0.7155 / 0.7155 | 1 |
| 0.60 | 0.6256 | 0.7134 / 0.7062 / 0.7062 | 5 |
| 0.65 | 0.6526 | 0.7028 / 0.7028 / 0.6733 | 0 |
| 0.70 | 0.70 | 0.6667 / 0.6667 / 0.6667 | 0 |
| calibrated t* (0.625) | 0.6256 | 0.7134 / 0.7062 / 0.7062 | 5 |

#### scifact / minilm
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| scifact / minilm | retention of 0.35 | 0.3946 | 0.342 | 300 / 300 of 300 |
| scifact / minilm | retention of 0.40 | 0.4116 | 0.3441 | 299 / 299 of 300 |
| scifact / minilm | retention of 0.45 | 0.4644 | 0.4187 | 291 / 291 of 300 |
| scifact / minilm | retention of 0.50 | 0.5008 | 0.4264 | 289 / 289 of 300 |
| scifact / minilm | retention of 0.55 | 0.5511 | 0.4357 | 284 / 284 of 300 |
| scifact / minilm | retention of 0.60 | 0.6004 | 0.4521 | 279 / 279 of 300 |
| scifact / minilm | retention of 0.65 | 0.676 | 0.477 | 274 / 274 of 300 |
| scifact / minilm | retention of 0.70 | 0.70 | 0.5008 | 271 / 271 of 300 |
| scifact / minilm | retention of calibrated t* (0.425) | 0.4264 | 0.3946 | 296 / 296 of 300 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| scifact / minilm | retention of 0.35 | 190/300 (63.3%) | 274/300 (91.3%) | +28.0 [+22.0, +34.0] | 6/300 (2.0%) | 4/300 (1.3%) | -0.7 [-2.0, +0.7] |
| scifact / minilm | retention of 0.40 | 191/300 (63.7%) | 277/300 (92.3%) | +28.7 [+22.7, +34.3] | 7/300 (2.3%) | 5/300 (1.7%) | -0.7 [-2.3, +1.0] |
| scifact / minilm | retention of 0.45 | 192/300 (64.0%) | 292/300 (97.3%) | +33.3 [+28.0, +38.7] | 15/300 (5.0%) | 19/300 (6.3%) | +1.3 [-1.0, +3.7] |
| scifact / minilm | retention of 0.50 | 194/300 (64.7%) | 293/300 (97.7%) | +33.0 [+27.3, +38.3] | 20/300 (6.7%) | 21/300 (7.0%) | +0.3 [-2.3, +3.3] |
| scifact / minilm | retention of 0.55 | 194/300 (64.7%) | 293/300 (97.7%) | +33.0 [+27.3, +38.3] | 37/300 (12.3%) | 23/300 (7.7%) | -4.7 [-8.7, -0.7] |
| scifact / minilm | retention of 0.60 | 194/300 (64.7%) | 296/300 (98.7%) | +34.0 [+28.3, +39.3] | 54/300 (18.0%) | 30/300 (10.0%) | -8.0 [-12.7, -3.3] |
| scifact / minilm | retention of 0.65 | 194/300 (64.7%) | 298/300 (99.3%) | +34.7 [+29.3, +40.0] | 65/300 (21.7%) | 37/300 (12.3%) | -9.3 [-14.7, -4.0] |
| scifact / minilm | retention of 0.70 | 194/300 (64.7%) | 299/300 (99.7%) | +35.0 [+29.7, +40.3] | 68/300 (22.7%) | 50/300 (16.7%) | -6.0 [-11.7, -0.3] |
| scifact / minilm | retention of calibrated t* (0.425) | 191/300 (63.7%) | 290/300 (96.7%) | +33.0 [+27.7, +38.3] | 11/300 (3.7%) | 12/300 (4.0%) | +0.3 [-1.7, +2.7] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| scifact / minilm | retention of 0.35 | 0.6919 | 0.6878 | 0.6919 | -0.0041 [-0.0140, +0.0036] | +0.0000 [+0.0000, +0.0000] | +0.0041 [-0.0036, +0.0140] |
| scifact / minilm | retention of 0.40 | 0.6919 | 0.6878 | 0.6919 | -0.0041 [-0.0140, +0.0036] | +0.0000 [+0.0000, +0.0000] | +0.0041 [-0.0036, +0.0140] |
| scifact / minilm | retention of 0.45 | 0.6919 | 0.6657 | 0.6844 | -0.0262 [-0.0455, -0.0100] | -0.0075 [-0.0175, +0.0000] | +0.0187 [+0.0001, +0.0394] |
| scifact / minilm | retention of 0.50 | 0.6919 | 0.6445 | 0.6798 | -0.0474 [-0.0696, -0.0273] | -0.0121 [-0.0245, -0.0021] | +0.0353 [+0.0143, +0.0580] |
| scifact / minilm | retention of 0.55 | 0.6919 | 0.6325 | 0.6665 | -0.0594 [-0.0867, -0.0345] | -0.0254 [-0.0442, -0.0100] | +0.0340 [+0.0112, +0.0584] |
| scifact / minilm | retention of 0.60 | 0.6919 | 0.6146 | 0.6532 | -0.0773 [-0.1084, -0.0472] | -0.0387 [-0.0609, -0.0190] | +0.0385 [+0.0092, +0.0690] |
| scifact / minilm | retention of 0.65 | 0.6919 | 0.5615 | 0.6432 | -0.1304 [-0.1671, -0.0959] | -0.0487 [-0.0733, -0.0266] | +0.0817 [+0.0445, +0.1196] |
| scifact / minilm | retention of 0.70 | 0.6919 | 0.5582 | 0.6365 | -0.1338 [-0.1709, -0.0989] | -0.0554 [-0.0821, -0.0312] | +0.0784 [+0.0407, +0.1174] |
| scifact / minilm | retention of calibrated t* (0.425) | 0.6919 | 0.6757 | 0.6865 | -0.0162 [-0.0315, -0.0033] | -0.0054 [-0.0142, +0.0000] | +0.0108 [-0.0054, +0.0283] |

DocMind nDCG sensitivity to the grid list standing in for the continuous threshold (lower-floor list / nearest list / upper-floor list, mean nDCG@10 on the evaluation queries):

| Target | DocMind threshold | nDCG lower / nearest / upper | Overridden lists |
|---|---|---|---|
| 0.35 | 0.3946 | 0.6898 / 0.6878 / 0.6878 | 1 |
| 0.40 | 0.4116 | 0.6878 / 0.6878 / 0.6757 | 0 |
| 0.45 | 0.4644 | 0.6657 / 0.6657 / 0.6445 | 0 |
| 0.50 | 0.5008 | 0.6445 / 0.6445 / 0.6358 | 0 |
| 0.55 | 0.5511 | 0.6325 / 0.6325 / 0.6246 | 0 |
| 0.60 | 0.6004 | 0.6146 / 0.6146 / 0.5837 | 0 |
| 0.65 | 0.676 | 0.5737 / 0.5615 / 0.5615 | 3 |
| 0.70 | 0.70 | 0.5582 / 0.5582 / 0.5582 | 0 |
| calibrated t* (0.425) | 0.4264 | 0.6878 / 0.6757 / 0.6757 | 5 |

#### nfcorpus / nomic
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| nfcorpus / nomic | retention of 0.35 | 0.4728 | 0.4615 | 323 / 323 of 323 |
| nfcorpus / nomic | retention of 0.40 | 0.4728 | 0.4615 | 323 / 323 of 323 |
| nfcorpus / nomic | retention of 0.45 | 0.4728 | 0.4615 | 323 / 323 of 323 |
| nfcorpus / nomic | retention of 0.50 | 0.5008 | 0.4811 | 320 / 320 of 323 |
| nfcorpus / nomic | retention of 0.55 | 0.5518 | 0.501 | 315 / 315 of 323 |
| nfcorpus / nomic | retention of 0.60 | 0.6232 | 0.5451 | 305 / 305 of 323 |
| nfcorpus / nomic | retention of 0.65 | 0.6518 | 0.5544 | 301 / 301 of 323 |
| nfcorpus / nomic | retention of 0.70 | 0.70 | 0.5565 | 297 / 297 of 323 |
| nfcorpus / nomic | retention of calibrated t* (0.5915) | 0.5929 | 0.5435 | 306 / 306 of 323 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| nfcorpus / nomic | retention of 0.35 | 9/300 (3.0%) | 5/300 (1.7%) | -1.3 [-3.0, +0.0] | 0/323 (0.0%) | 0/323 (0.0%) | +0.0 [+0.0, +0.0] |
| nfcorpus / nomic | retention of 0.40 | 9/300 (3.0%) | 5/300 (1.7%) | -1.3 [-3.0, +0.0] | 0/323 (0.0%) | 0/323 (0.0%) | +0.0 [+0.0, +0.0] |
| nfcorpus / nomic | retention of 0.45 | 9/300 (3.0%) | 5/300 (1.7%) | -1.3 [-3.0, +0.0] | 0/323 (0.0%) | 0/323 (0.0%) | +0.0 [+0.0, +0.0] |
| nfcorpus / nomic | retention of 0.50 | 33/300 (11.0%) | 16/300 (5.3%) | -5.7 [-9.3, -2.3] | 4/323 (1.2%) | 3/323 (0.9%) | -0.3 [-1.6, +0.9] |
| nfcorpus / nomic | retention of 0.55 | 160/300 (53.3%) | 45/300 (15.0%) | -38.3 [-44.7, -32.0] | 14/323 (4.3%) | 8/323 (2.5%) | -1.9 [-4.0, +0.0] |
| nfcorpus / nomic | retention of 0.60 | 198/300 (66.0%) | 187/300 (62.3%) | -3.7 [-10.3, +2.7] | 40/323 (12.4%) | 21/323 (6.5%) | -5.9 [-9.6, -2.5] |
| nfcorpus / nomic | retention of 0.65 | 199/300 (66.3%) | 219/300 (73.0%) | +6.7 [+0.3, +13.0] | 46/323 (14.2%) | 28/323 (8.7%) | -5.6 [-9.6, -1.5] |
| nfcorpus / nomic | retention of 0.70 | 199/300 (66.3%) | 223/300 (74.3%) | +8.0 [+2.0, +14.0] | 56/323 (17.3%) | 32/323 (9.9%) | -7.4 [-11.8, -3.1] |
| nfcorpus / nomic | retention of calibrated t* (0.5915) | 192/300 (64.0%) | 179/300 (59.7%) | -4.3 [-10.7, +2.0] | 34/323 (10.5%) | 20/323 (6.2%) | -4.3 [-7.7, -1.2] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| nfcorpus / nomic | retention of 0.35 | 0.3339 | 0.3339 | 0.3339 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| nfcorpus / nomic | retention of 0.40 | 0.3339 | 0.3339 | 0.3339 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| nfcorpus / nomic | retention of 0.45 | 0.3339 | 0.3339 | 0.3339 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| nfcorpus / nomic | retention of 0.50 | 0.3339 | 0.3337 | 0.3330 | -0.0003 [-0.0008, +0.0000] | -0.0009 [-0.0028, +0.0000] | -0.0007 [-0.0028, +0.0008] |
| nfcorpus / nomic | retention of 0.55 | 0.3339 | 0.3348 | 0.3320 | +0.0008 [-0.0003, +0.0024] | -0.0019 [-0.0048, +0.0000] | -0.0028 [-0.0056, -0.0005] |
| nfcorpus / nomic | retention of 0.60 | 0.3339 | 0.3325 | 0.3280 | -0.0015 [-0.0056, +0.0023] | -0.0059 [-0.0141, -0.0009] | -0.0045 [-0.0134, +0.0025] |
| nfcorpus / nomic | retention of 0.65 | 0.3339 | 0.3252 | 0.3280 | -0.0087 [-0.0177, -0.0011] | -0.0059 [-0.0141, -0.0009] | +0.0028 [-0.0086, +0.0136] |
| nfcorpus / nomic | retention of 0.70 | 0.3339 | 0.3199 | 0.3272 | -0.0141 [-0.0243, -0.0047] | -0.0067 [-0.0149, -0.0009] | +0.0073 [-0.0052, +0.0198] |
| nfcorpus / nomic | retention of calibrated t* (0.5915) | 0.3339 | 0.3325 | 0.3289 | -0.0015 [-0.0056, +0.0023] | -0.0050 [-0.0131, +0.0000] | -0.0035 [-0.0121, +0.0030] |

DocMind nDCG sensitivity to the grid list standing in for the continuous threshold (lower-floor list / nearest list / upper-floor list, mean nDCG@10 on the evaluation queries):

| Target | DocMind threshold | nDCG lower / nearest / upper | Overridden lists |
|---|---|---|---|
| 0.35 | 0.4728 | 0.3339 / 0.3339 / 0.3337 | 0 |
| 0.40 | 0.4728 | 0.3339 / 0.3339 / 0.3337 | 0 |
| 0.45 | 0.4728 | 0.3339 / 0.3339 / 0.3337 | 0 |
| 0.50 | 0.5008 | 0.3337 / 0.3337 / 0.3348 | 0 |
| 0.55 | 0.5518 | 0.3348 / 0.3348 / 0.3332 | 0 |
| 0.60 | 0.6232 | 0.3325 / 0.3325 / 0.3258 | 0 |
| 0.65 | 0.6518 | 0.3252 / 0.3252 / 0.3217 | 0 |
| 0.70 | 0.70 | 0.3199 / 0.3199 / 0.3199 | 0 |
| calibrated t* (0.5915) | 0.5929 | 0.3340 / 0.3325 / 0.3325 | 1 |

#### nfcorpus / minilm
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| nfcorpus / minilm | retention of 0.35 | 0.3614 | 0.2285 | 310 / 310 of 323 |
| nfcorpus / minilm | retention of 0.40 | 0.4212 | 0.2507 | 304 / 304 of 323 |
| nfcorpus / minilm | retention of 0.45 | 0.4519 | 0.2544 | 303 / 303 of 323 |
| nfcorpus / minilm | retention of 0.50 | 0.5071 | 0.2758 | 298 / 298 of 323 |
| nfcorpus / minilm | retention of 0.55 | 0.5987 | 0.2805 | 297 / 297 of 323 |
| nfcorpus / minilm | retention of 0.60 | 0.70 | 0.281 | 296 / 296 of 323 |
| nfcorpus / minilm | retention of 0.65 | 0.70 | 0.281 | 296 / 296 of 323 |
| nfcorpus / minilm | retention of 0.70 | 0.70 | 0.281 | 296 / 296 of 323 |
| nfcorpus / minilm | retention of calibrated t* (0.375) | 0.3837 | 0.2309 | 308 / 308 of 323 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| nfcorpus / minilm | retention of 0.35 | 195/300 (65.0%) | 158/300 (52.7%) | -12.3 [-19.3, -5.3] | 28/323 (8.7%) | 15/323 (4.6%) | -4.0 [-7.1, -1.2] |
| nfcorpus / minilm | retention of 0.40 | 199/300 (66.3%) | 203/300 (67.7%) | +1.3 [-5.7, +8.3] | 43/323 (13.3%) | 22/323 (6.8%) | -6.5 [-10.2, -2.8] |
| nfcorpus / minilm | retention of 0.45 | 199/300 (66.3%) | 210/300 (70.0%) | +3.7 [-3.0, +10.3] | 45/323 (13.9%) | 23/323 (7.1%) | -6.8 [-10.8, -3.1] |
| nfcorpus / minilm | retention of 0.50 | 199/300 (66.3%) | 242/300 (80.7%) | +14.3 [+8.0, +20.7] | 53/323 (16.4%) | 31/323 (9.6%) | -6.8 [-11.1, -2.5] |
| nfcorpus / minilm | retention of 0.55 | 199/300 (66.3%) | 250/300 (83.3%) | +17.0 [+11.0, +23.0] | 57/323 (17.6%) | 33/323 (10.2%) | -7.4 [-11.8, -3.1] |
| nfcorpus / minilm | retention of 0.60 | 199/300 (66.3%) | 251/300 (83.7%) | +17.3 [+11.3, +23.3] | 57/323 (17.6%) | 35/323 (10.8%) | -6.8 [-11.1, -2.5] |
| nfcorpus / minilm | retention of 0.65 | 199/300 (66.3%) | 251/300 (83.7%) | +17.3 [+11.3, +23.3] | 57/323 (17.6%) | 35/323 (10.8%) | -6.8 [-11.1, -2.5] |
| nfcorpus / minilm | retention of 0.70 | 199/300 (66.3%) | 251/300 (83.7%) | +17.3 [+11.3, +23.3] | 57/323 (17.6%) | 35/323 (10.8%) | -6.8 [-11.1, -2.5] |
| nfcorpus / minilm | retention of calibrated t* (0.375) | 197/300 (65.7%) | 163/300 (54.3%) | -11.3 [-18.3, -4.3] | 32/323 (9.9%) | 16/323 (5.0%) | -5.0 [-8.0, -1.9] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| nfcorpus / minilm | retention of 0.35 | 0.3279 | 0.3242 | 0.3279 | -0.0037 [-0.0087, +0.0007] | +0.0000 [+0.0000, +0.0000] | +0.0037 [-0.0007, +0.0087] |
| nfcorpus / minilm | retention of 0.40 | 0.3279 | 0.3245 | 0.3229 | -0.0034 [-0.0105, +0.0027] | -0.0049 [-0.0124, +0.0000] | -0.0016 [-0.0114, +0.0075] |
| nfcorpus / minilm | retention of 0.45 | 0.3279 | 0.3243 | 0.3229 | -0.0036 [-0.0121, +0.0040] | -0.0049 [-0.0124, +0.0000] | -0.0014 [-0.0120, +0.0090] |
| nfcorpus / minilm | retention of 0.50 | 0.3279 | 0.3192 | 0.3216 | -0.0087 [-0.0189, +0.0008] | -0.0063 [-0.0139, -0.0009] | +0.0024 [-0.0100, +0.0145] |
| nfcorpus / minilm | retention of 0.55 | 0.3279 | 0.3097 | 0.3213 | -0.0182 [-0.0308, -0.0065] | -0.0066 [-0.0142, -0.0012] | +0.0116 [-0.0025, +0.0259] |
| nfcorpus / minilm | retention of 0.60 | 0.3279 | 0.3030 | 0.3203 | -0.0249 [-0.0382, -0.0123] | -0.0075 [-0.0154, -0.0019] | +0.0174 [+0.0025, +0.0325] |
| nfcorpus / minilm | retention of 0.65 | 0.3279 | 0.3030 | 0.3203 | -0.0249 [-0.0382, -0.0123] | -0.0075 [-0.0154, -0.0019] | +0.0174 [+0.0025, +0.0325] |
| nfcorpus / minilm | retention of 0.70 | 0.3279 | 0.3030 | 0.3203 | -0.0249 [-0.0382, -0.0123] | -0.0075 [-0.0154, -0.0019] | +0.0174 [+0.0025, +0.0325] |
| nfcorpus / minilm | retention of calibrated t* (0.375) | 0.3279 | 0.3245 | 0.3239 | -0.0034 [-0.0105, +0.0027] | -0.0040 [-0.0111, +0.0000] | -0.0007 [-0.0102, +0.0081] |

DocMind nDCG sensitivity to the grid list standing in for the continuous threshold (lower-floor list / nearest list / upper-floor list, mean nDCG@10 on the evaluation queries):

| Target | DocMind threshold | nDCG lower / nearest / upper | Overridden lists |
|---|---|---|---|
| 0.35 | 0.3614 | 0.3242 / 0.3242 / 0.3252 | 0 |
| 0.40 | 0.4212 | 0.3245 / 0.3245 / 0.3247 | 0 |
| 0.45 | 0.4519 | 0.3243 / 0.3243 / 0.3207 | 0 |
| 0.50 | 0.5071 | 0.3192 / 0.3192 / 0.3131 | 0 |
| 0.55 | 0.5987 | 0.3120 / 0.3097 / 0.3097 | 1 |
| 0.60 | 0.70 | 0.3030 / 0.3030 / 0.3030 | 0 |
| 0.65 | 0.70 | 0.3030 / 0.3030 / 0.3030 | 0 |
| 0.70 | 0.70 | 0.3030 / 0.3030 / 0.3030 | 0 |
| calibrated t* (0.375) | 0.3837 | 0.3235 / 0.3245 / 0.3245 | 4 |

#### scidocs / nomic
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| scidocs / nomic | retention of 0.35 | 0.634 | 0.5612 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.40 | 0.634 | 0.5612 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.45 | 0.634 | 0.5612 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.50 | 0.634 | 0.5612 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.55 | 0.634 | 0.5612 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.60 | 0.634 | 0.5612 | 900 / 900 of 900 |
| scidocs / nomic | retention of 0.65 | 0.6501 | 0.614 | 896 / 896 of 900 |
| scidocs / nomic | retention of 0.70 | 0.70 | 0.6462 | 886 / 886 of 900 |
| scidocs / nomic | retention of calibrated t* (0.675) | 0.6789 | 0.634 | 892 / 892 of 900 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| scidocs / nomic | retention of 0.35 | 94/300 (31.3%) | 45/300 (15.0%) | -16.3 [-22.7, -9.7] | 1/900 (0.1%) | 0/900 (0.0%) | -0.1 [-0.3, +0.0] |
| scidocs / nomic | retention of 0.40 | 94/300 (31.3%) | 45/300 (15.0%) | -16.3 [-22.7, -9.7] | 1/900 (0.1%) | 0/900 (0.0%) | -0.1 [-0.3, +0.0] |
| scidocs / nomic | retention of 0.45 | 94/300 (31.3%) | 45/300 (15.0%) | -16.3 [-22.7, -9.7] | 1/900 (0.1%) | 0/900 (0.0%) | -0.1 [-0.3, +0.0] |
| scidocs / nomic | retention of 0.50 | 94/300 (31.3%) | 45/300 (15.0%) | -16.3 [-22.7, -9.7] | 1/900 (0.1%) | 0/900 (0.0%) | -0.1 [-0.3, +0.0] |
| scidocs / nomic | retention of 0.55 | 94/300 (31.3%) | 45/300 (15.0%) | -16.3 [-22.7, -9.7] | 1/900 (0.1%) | 0/900 (0.0%) | -0.1 [-0.3, +0.0] |
| scidocs / nomic | retention of 0.60 | 94/300 (31.3%) | 45/300 (15.0%) | -16.3 [-22.7, -9.7] | 1/900 (0.1%) | 0/900 (0.0%) | -0.1 [-0.3, +0.0] |
| scidocs / nomic | retention of 0.65 | 106/300 (35.3%) | 185/300 (61.7%) | +26.3 [+19.3, +33.3] | 5/900 (0.6%) | 4/900 (0.4%) | -0.1 [-0.8, +0.6] |
| scidocs / nomic | retention of 0.70 | 112/300 (37.3%) | 250/300 (83.3%) | +46.0 [+39.7, +52.3] | 19/900 (2.1%) | 15/900 (1.7%) | -0.4 [-1.6, +0.7] |
| scidocs / nomic | retention of calibrated t* (0.675) | 111/300 (37.0%) | 224/300 (74.7%) | +37.7 [+31.0, +44.3] | 11/900 (1.2%) | 9/900 (1.0%) | -0.2 [-1.1, +0.7] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| scidocs / nomic | retention of 0.35 | 0.1902 | 0.1873 | 0.1902 | -0.0029 [-0.0051, -0.0009] | +0.0000 [+0.0000, +0.0000] | +0.0029 [+0.0009, +0.0051] |
| scidocs / nomic | retention of 0.40 | 0.1902 | 0.1873 | 0.1902 | -0.0029 [-0.0051, -0.0009] | +0.0000 [+0.0000, +0.0000] | +0.0029 [+0.0009, +0.0051] |
| scidocs / nomic | retention of 0.45 | 0.1902 | 0.1873 | 0.1902 | -0.0029 [-0.0051, -0.0009] | +0.0000 [+0.0000, +0.0000] | +0.0029 [+0.0009, +0.0051] |
| scidocs / nomic | retention of 0.50 | 0.1902 | 0.1873 | 0.1902 | -0.0029 [-0.0051, -0.0009] | +0.0000 [+0.0000, +0.0000] | +0.0029 [+0.0009, +0.0051] |
| scidocs / nomic | retention of 0.55 | 0.1902 | 0.1873 | 0.1902 | -0.0029 [-0.0051, -0.0009] | +0.0000 [+0.0000, +0.0000] | +0.0029 [+0.0009, +0.0051] |
| scidocs / nomic | retention of 0.60 | 0.1902 | 0.1873 | 0.1902 | -0.0029 [-0.0051, -0.0009] | +0.0000 [+0.0000, +0.0000] | +0.0029 [+0.0009, +0.0051] |
| scidocs / nomic | retention of 0.65 | 0.1902 | 0.1869 | 0.1897 | -0.0033 [-0.0057, -0.0012] | -0.0005 [-0.0015, +0.0000] | +0.0028 [+0.0004, +0.0053] |
| scidocs / nomic | retention of 0.70 | 0.1902 | 0.1745 | 0.1885 | -0.0157 [-0.0206, -0.0110] | -0.0017 [-0.0037, -0.0002] | +0.0140 [+0.0090, +0.0190] |
| scidocs / nomic | retention of calibrated t* (0.675) | 0.1902 | 0.1748 | 0.1889 | -0.0155 [-0.0203, -0.0108] | -0.0014 [-0.0032, +0.0000] | +0.0141 [+0.0091, +0.0192] |

DocMind nDCG sensitivity to the grid list standing in for the continuous threshold (lower-floor list / nearest list / upper-floor list, mean nDCG@10 on the evaluation queries):

| Target | DocMind threshold | nDCG lower / nearest / upper | Overridden lists |
|---|---|---|---|
| 0.35 | 0.634 | 0.1902 / 0.1873 / 0.1873 | 4 |
| 0.40 | 0.634 | 0.1902 / 0.1873 / 0.1873 | 4 |
| 0.45 | 0.634 | 0.1902 / 0.1873 / 0.1873 | 4 |
| 0.50 | 0.634 | 0.1902 / 0.1873 / 0.1873 | 4 |
| 0.55 | 0.634 | 0.1902 / 0.1873 / 0.1873 | 4 |
| 0.60 | 0.634 | 0.1902 / 0.1873 / 0.1873 | 4 |
| 0.65 | 0.6501 | 0.1869 / 0.1869 / 0.1748 | 0 |
| 0.70 | 0.70 | 0.1745 / 0.1745 / 0.1745 | 0 |
| calibrated t* (0.675) | 0.6789 | 0.1869 / 0.1748 / 0.1748 | 6 |

#### scidocs / minilm
| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| scidocs / minilm | retention of 0.35 | 0.3832 | 0.3757 | 900 / 900 of 900 |
| scidocs / minilm | retention of 0.40 | 0.4056 | 0.383 | 898 / 898 of 900 |
| scidocs / minilm | retention of 0.45 | 0.4653 | 0.3946 | 896 / 896 of 900 |
| scidocs / minilm | retention of 0.50 | 0.5008 | 0.4337 | 891 / 891 of 900 |
| scidocs / minilm | retention of 0.55 | 0.5501 | 0.4757 | 876 / 876 of 900 |
| scidocs / minilm | retention of 0.60 | 0.6043 | 0.492 | 860 / 860 of 900 |
| scidocs / minilm | retention of 0.65 | 0.6553 | 0.5039 | 852 / 852 of 900 |
| scidocs / minilm | retention of 0.70 | 0.70 | 0.5119 | 845 / 845 of 900 |
| scidocs / minilm | retention of calibrated t* (0.425) | 0.433 | 0.3832 | 897 / 897 of 900 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| scidocs / minilm | retention of 0.35 | 80/300 (26.7%) | 157/300 (52.3%) | +25.7 [+20.3, +31.3] | 0/900 (0.0%) | 1/900 (0.1%) | +0.1 [+0.0, +0.3] |
| scidocs / minilm | retention of 0.40 | 89/300 (29.7%) | 178/300 (59.3%) | +29.7 [+24.0, +35.7] | 2/900 (0.2%) | 3/900 (0.3%) | +0.1 [-0.3, +0.6] |
| scidocs / minilm | retention of 0.45 | 108/300 (36.0%) | 192/300 (64.0%) | +28.0 [+21.0, +35.0] | 5/900 (0.6%) | 5/900 (0.6%) | +0.0 [-0.6, +0.7] |
| scidocs / minilm | retention of 0.50 | 111/300 (37.0%) | 240/300 (80.0%) | +43.0 [+36.3, +49.7] | 13/900 (1.4%) | 13/900 (1.4%) | +0.0 [-1.0, +0.9] |
| scidocs / minilm | retention of 0.55 | 112/300 (37.3%) | 275/300 (91.7%) | +54.3 [+48.3, +60.3] | 31/900 (3.4%) | 31/900 (3.4%) | +0.0 [-1.4, +1.4] |
| scidocs / minilm | retention of 0.60 | 112/300 (37.3%) | 279/300 (93.0%) | +55.7 [+49.7, +61.7] | 48/900 (5.3%) | 51/900 (5.7%) | +0.3 [-1.6, +2.2] |
| scidocs / minilm | retention of 0.65 | 112/300 (37.3%) | 286/300 (95.3%) | +58.0 [+52.3, +63.7] | 56/900 (6.2%) | 60/900 (6.7%) | +0.4 [-1.6, +2.4] |
| scidocs / minilm | retention of 0.70 | 112/300 (37.3%) | 286/300 (95.3%) | +58.0 [+52.3, +63.7] | 64/900 (7.1%) | 69/900 (7.7%) | +0.6 [-1.6, +2.8] |
| scidocs / minilm | retention of calibrated t* (0.425) | 98/300 (32.7%) | 178/300 (59.3%) | +26.7 [+20.3, +33.0] | 3/900 (0.3%) | 4/900 (0.4%) | +0.1 [-0.4, +0.7] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| scidocs / minilm | retention of 0.35 | 0.1971 | 0.1965 | 0.1971 | -0.0006 [-0.0019, +0.0006] | +0.0000 [+0.0000, +0.0000] | +0.0006 [-0.0006, +0.0019] |
| scidocs / minilm | retention of 0.40 | 0.1971 | 0.1965 | 0.1967 | -0.0006 [-0.0019, +0.0006] | -0.0004 [-0.0011, +0.0000] | +0.0002 [-0.0013, +0.0017] |
| scidocs / minilm | retention of 0.45 | 0.1971 | 0.1943 | 0.1967 | -0.0027 [-0.0051, -0.0005] | -0.0004 [-0.0011, +0.0000] | +0.0024 [+0.0000, +0.0048] |
| scidocs / minilm | retention of 0.50 | 0.1971 | 0.1901 | 0.1964 | -0.0069 [-0.0104, -0.0036] | -0.0007 [-0.0017, +0.0000] | +0.0062 [+0.0028, +0.0098] |
| scidocs / minilm | retention of 0.55 | 0.1971 | 0.1785 | 0.1933 | -0.0185 [-0.0240, -0.0132] | -0.0038 [-0.0070, -0.0012] | +0.0148 [+0.0094, +0.0204] |
| scidocs / minilm | retention of 0.60 | 0.1971 | 0.1637 | 0.1915 | -0.0334 [-0.0408, -0.0261] | -0.0055 [-0.0092, -0.0024] | +0.0279 [+0.0203, +0.0355] |
| scidocs / minilm | retention of 0.65 | 0.1971 | 0.1484 | 0.1900 | -0.0487 [-0.0571, -0.0405] | -0.0070 [-0.0110, -0.0037] | +0.0417 [+0.0332, +0.0504] |
| scidocs / minilm | retention of 0.70 | 0.1971 | 0.1417 | 0.1886 | -0.0554 [-0.0644, -0.0465] | -0.0084 [-0.0126, -0.0048] | +0.0470 [+0.0377, +0.0563] |
| scidocs / minilm | retention of calibrated t* (0.425) | 0.1971 | 0.1943 | 0.1967 | -0.0027 [-0.0051, -0.0005] | -0.0004 [-0.0011, +0.0000] | +0.0024 [+0.0000, +0.0048] |

DocMind nDCG sensitivity to the grid list standing in for the continuous threshold (lower-floor list / nearest list / upper-floor list, mean nDCG@10 on the evaluation queries):

| Target | DocMind threshold | nDCG lower / nearest / upper | Overridden lists |
|---|---|---|---|
| 0.35 | 0.3832 | 0.1970 / 0.1965 / 0.1965 | 2 |
| 0.40 | 0.4056 | 0.1965 / 0.1965 / 0.1943 | 0 |
| 0.45 | 0.4653 | 0.1943 / 0.1943 / 0.1905 | 0 |
| 0.50 | 0.5008 | 0.1901 / 0.1901 / 0.1810 | 0 |
| 0.55 | 0.5501 | 0.1785 / 0.1785 / 0.1648 | 0 |
| 0.60 | 0.6043 | 0.1637 / 0.1637 / 0.1503 | 0 |
| 0.65 | 0.6553 | 0.1484 / 0.1484 / 0.1433 | 0 |
| 0.70 | 0.70 | 0.1417 / 0.1417 / 0.1417 | 0 |
| calibrated t* (0.425) | 0.433 | 0.1965 / 0.1943 / 0.1943 | 1 |

## 6. A7 feasibility: IDF-weighted keyword rule and min-2-terms rule

**Min-2-terms.** Already evaluated and saved: the historical sweeps (`keyword_min_terms: 2`) store, besides the app's 1-term rule lists (`floor_*`), a second set of lists under the min-2-terms rule (`kw2_floor_*`, `kw2_hybrid_no_floor`) for SciFact and NFCorpus (test, FiQA and calibration groups; checked by the script). So FiQA rejection (empty lists), answerable kept and nDCG@10 of the min-2 rule can be read offline for those two collections on the grid. What the saved data cannot give: (i) SciDocs (no historical sweep exists; the round-four SciDocs sweeps use the 1-term rule); (ii) near-topic rejection under min-2 (historical sweeps carry no `near_topic` signals and no `max_dense_similarity`, so the symmetric comparison against max-sim cannot be repeated under min-2 without a new trace run); (iii) continuous floors for min-2: the min-2 keyword flag could be read from `kw2_floor_0.70`, but the max-sim values would have to be joined by query ID from the round-four sweeps, and the round-four test lists differ from the historical ones for 4 to 42 queries per `floor_*` config (gate-analysis `rankings_different_from_paper`), so the join is not exact. Saved comparison, grid floors (historical sweeps):

| Collection | Embedder | Floor | FiQA empty, 1-term rule (app) | Answerable kept, 1-term rule | FiQA empty, min-2-terms rule | Answerable kept, min-2-terms rule |
|---|---|---|---|---|---|---|
| scifact | nomic | 0.35 | 0/300 (0.0%) | 300/300 (100.0%) | 0/300 (0.0%) | 300/300 (100.0%) |
| scifact | nomic | 0.50 | 13/300 (4.3%) | 300/300 (100.0%) | 14/300 (4.7%) | 300/300 (100.0%) |
| scifact | nomic | 0.70 | 194/300 (64.7%) | 289/300 (96.3%) | 199/300 (66.3%) | 289/300 (96.3%) |
| scifact | minilm | 0.35 | 183/300 (61.0%) | 300/300 (100.0%) | 188/300 (62.7%) | 300/300 (100.0%) |
| scifact | minilm | 0.50 | 193/300 (64.3%) | 289/300 (96.3%) | 198/300 (66.0%) | 289/300 (96.3%) |
| scifact | minilm | 0.70 | 194/300 (64.7%) | 271/300 (90.3%) | 199/300 (66.3%) | 271/300 (90.3%) |
| nfcorpus | nomic | 0.35 | 0/300 (0.0%) | 323/323 (100.0%) | 0/300 (0.0%) | 323/323 (100.0%) |
| nfcorpus | nomic | 0.50 | 32/300 (10.7%) | 320/323 (99.1%) | 34/300 (11.3%) | 320/323 (99.1%) |
| nfcorpus | nomic | 0.70 | 199/300 (66.3%) | 297/323 (92.0%) | 207/300 (69.0%) | 282/323 (87.3%) |
| nfcorpus | minilm | 0.35 | 195/300 (65.0%) | 310/323 (96.0%) | 202/300 (67.3%) | 308/323 (95.4%) |
| nfcorpus | minilm | 0.50 | 199/300 (66.3%) | 298/323 (92.3%) | 207/300 (69.0%) | 289/323 (89.5%) |
| nfcorpus | minilm | 0.70 | 199/300 (66.3%) | 296/323 (91.6%) | 207/300 (69.0%) | 279/323 (86.4%) |

Keyword evidence under the app's 1-term rule is what lets DocMind keep queries below the floor; how often it occurs (read from `floor_0.70` as in section 1):

| Run | FiQA with keyword evidence (m < 0.70) | FiQA with max-sim ≥ 0.70 | Eval with keyword evidence (m < 0.70) | Eval with max-sim ≥ 0.70 |
|---|---|---|---|---|
| scifact / nomic | 106/300 (35.3%) | 0/300 (0.0%) | 24/300 (8.0%) | 265/300 (88.3%) |
| scifact / minilm | 106/300 (35.3%) | 0/300 (0.0%) | 187/300 (62.3%) | 84/300 (28.0%) |
| nfcorpus / nomic | 101/300 (33.7%) | 0/300 (0.0%) | 160/323 (49.5%) | 137/323 (42.4%) |
| nfcorpus / minilm | 101/300 (33.7%) | 0/300 (0.0%) | 257/323 (79.6%) | 39/323 (12.1%) |
| scidocs / nomic | 185/300 (61.7%) | 3/300 (1.0%) | 107/900 (11.9%) | 779/900 (86.6%) |
| scidocs / minilm | 188/300 (62.7%) | 0/300 (0.0%) | 708/900 (78.7%) | 137/900 (15.2%) |

**IDF-weighted rule.** Not computable from the saved results. The keyword flag is a function of each query's stemmed content terms and every chunk's token set (and the synonym tables), none of which are saved: only per-query max dense similarity, top-10 score traces, ranked document IDs and one boolean flag are. Needed: (1) re-chunk the corpora with the app chunker and tokenize chunks and queries with the app tokenizer (CPU only, no embeddings or LLM calls), compute per-term IDF over the chunk set, and re-evaluate the evidence flag per query for the full and the leave-relevant-out cases; with the saved max dense similarity this gives exact gate emptiness, hence FiQA rejection, answerable kept, newly empty lists and near-topic rejection. (2) For nDCG@10 of the gated lists, the per-chunk dense scores of the dense candidate pool (or a re-run of retrieval with the new `_keyword_evidence`, as `evaluation/retrieval_ext.py` does for min-2) because list contents depend on which chunks survive. Step (1) alone is enough for the rejection numbers if the chunker output is deterministic; it was not run here (the task is limited to saved results).
