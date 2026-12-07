# E8: stock LlamaIndex, retrieval sweeps, cutoff calibration, transfer and sample dependence (round eight)

Produced by `paper/analysis/round8/e8_stock_sweeps.py`. Every number below is computed by that script from saved results.

Rerun from the repository root (Git Bash):

```
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round8/e8_stock_sweeps.py
```

Input files:
- `paper/results/round8/stock-sweep-scifact-nomic-embed-text-latest.json`
- `paper/results/round8/stock-sweep-scifact-all-minilm-latest.json`
- `paper/results/round8/stock-sweep-nfcorpus-nomic-embed-text-latest.json`
- `paper/results/round8/stock-sweep-nfcorpus-all-minilm-latest.json`
- `paper/results/round8/stock-sweep-scidocs-nomic-embed-text-latest.json`
- `paper/results/round8/stock-sweep-scidocs-all-minilm-latest.json`
- `paper/results/round8/stock-sweep-fiqa-nomic-embed-text-latest.json`
- `paper/results/round8/stock-sweep-fiqa-all-minilm-latest.json`
- `paper/results/round8/stock-cutoff.json`
- `paper/results/round5/sweep-<collection>-<embedder>-latest-round4-refill.json (DocMind dense nDCG@10 reference)`
- `paper/results/round7/sweep-fiqa-<embedder>-latest-round4-refill.json`
- `paper/analysis/round5/out/calibration_robustness.md (DocMind Table IV)`
- `evaluation/stock.py (calibrate_cutoff, passes_cutoff, GRID; imported)`


Pre-registered (R8 pre-registration, E8; `.claude/plans/claims.md`). **System**: llama_index.core 0.14 defaults (SentenceSplitter 1024/200, in-memory VectorStoreIndex, similarity_top_k 2, SimilarityPostprocessor cutoff when set, default response synthesizer and QA prompt), Ollama embeddings on raw text, no query normalisation, no BM25, no keyword rule; the empty answer path = top-1 chunk similarity < t. **Metrics**: ranking nDCG@10 from the retriever with the top 100 chunks collapsed to documents by best chunk (descriptive vs DocMind dense `vector_only`, same queries); cutoff t by the Hit@10 98% rule on the 100 calibration queries (`stock.calibrate_cutoff`: highest t on the grid 0.35..0.70 step 0.05, and continuously, keeping >= 98% of the no-cutoff Hit@10); at t: answerable kept, nDCG@10 delta vs no cutoff (paired bootstrap 10,000 resamples, seed 20261125), rejection per negative group, near-topic rejection (`near_topic` = query without its judged documents), AUROC of top-1 similarity (answerable vs off-topic group). Transfer and sample dependence are descriptive.

## Readings

1. **Sample dependence pool.** The pre-registration says "5,000 random 100-query calibration samples (as Table IV)". Table IV samples 100 distinct queries from a larger saved pool (SciFact 809 train, NFCorpus 324 dev, SciDocs 1,000 test). The stock sweeps hold only the 100 calibration queries and the evaluation queries, so the pool here is calibration + evaluation queries (SciFact 400, NFCorpus 423, SciDocs 1,000, FiQA 748) and each draw is evaluated on the remaining pool queries (the "complement" design Table IV uses for SciDocs, where the pool is identical). Draws: `default_rng(20261125)`, `rng.choice(n, 100, replace=False)` in sequence; grid rule only. Only SciDocs is therefore directly comparable with DocMind Table IV; the other rows differ in pool and are marked.

2. **Ranking nDCG@10 of the stock retriever** uses `docs` (top-100 chunks collapsed to documents by best chunk); DocMind dense = the saved `vector_only` list of the same embedder's round-5 / round-7 sweep on the same test queries (DocMind chunks and indexes differently, so the difference is descriptive).

3. **Cutoff when no grid value qualifies**: none = cutoff off (reported "off"). Rejection of the near-domain groups uses the same top-1 rule at t.

## 0. Integrity

| Run | Generated | Documents | Chunks | Evaluation queries | Calibration queries | Calibration split | Queries verified vs `VectorIndexRetriever` | Same chunk ids | Max |similarity difference| |
|---|---|---|---|---|---|---|---|---|---|
| scifact / nomic | 2026-12-05 17:58 | 5183 | 5196 | 300 | 100 | train | 20 | True | 6.661338147750939e-16 |
| scifact / all-minilm | 2026-12-05 18:50 | 5183 | 5196 | 300 | 100 | train | 20 | True | 3.3306690738754696e-16 |
| nfcorpus / nomic | 2026-12-06 02:37 | 3633 | 3643 | 323 | 100 | dev | 20 | False | 6.661338147750939e-16 |
| nfcorpus / all-minilm | 2026-12-05 19:11 | 3633 | 3643 | 323 | 100 | dev | 20 | False | 2.7755575615628914e-16 |
| scidocs / nomic | 2026-12-06 02:54 | 25657 | 25918 | 900 | 100 | test | 20 | True | 5.551115123125783e-16 |
| scidocs / all-minilm | 2026-12-05 19:44 | 25657 | 25918 | 900 | 100 | test | 20 | True | 3.3306690738754696e-16 |
| fiqa / nomic | 2026-12-06 03:33 | 57638 | 57915 | 648 | 100 | dev | 20 | True | 5.551115123125783e-16 |
| fiqa / all-minilm | 2026-12-07 04:10 | 57638 | 57915 | 648 | 100 | dev | 20 | True | 3.3306690738754696e-16 |

Frozen live cutoff (`stock-cutoff.json`): 0.6 (grid), 0.639803 (continuous). Recomputed here from the SciFact nomic sweep: grid 0.6, continuous 0.639803, Hit@10 without cutoff on the 100 calibration claims 0.90: MATCH.

## 1. Ranking nDCG@10 (descriptive): stock retriever vs DocMind dense

| Run | Queries | Stock nDCG@10 | DocMind dense nDCG@10 | Stock - DocMind dense [95% CI] |
|---|---|---|---|---|
| scifact / nomic | 300 | 0.7027 | 0.7071 | -0.0044 [-0.0229, +0.0138] |
| scifact / all-minilm | 300 | 0.6474 | 0.6373 | +0.0101 [-0.0140, +0.0337] |
| nfcorpus / nomic | 323 | 0.3414 | 0.3228 | +0.0186 [+0.0093, +0.0281] |
| nfcorpus / all-minilm | 323 | 0.3158 | 0.2867 | +0.0291 [+0.0144, +0.0425] |
| scidocs / nomic | 900 | 0.2016 | 0.1933 | +0.0083 [+0.0037, +0.0129] |
| scidocs / all-minilm | 900 | 0.2164 | 0.2006 | +0.0158 [+0.0102, +0.0214] |
| fiqa / nomic | 648 | 0.3691 | 0.3573 | +0.0118 [-0.0010, +0.0245] |
| fiqa / all-minilm | 648 | 0.3685 | 0.3486 | +0.0200 [+0.0053, +0.0345] |

## 2. Cutoff t by the Hit@10 98% rule (100 calibration queries) and the cutoff at t

Rejection = share of the negative group whose top-1 similarity is below t (empty answer path). Answerable kept = evaluation queries with top-1 >= t. nDCG@10 delta = gated minus ungated (an emptied query scores 0). AUROC: top-1 similarity of the answerable evaluation queries vs the off-topic group (FiQA queries for the science collections, SciFact claims for FiQA).

| Run | Rule | Calibration Hit@10, no cutoff | t | Answerable kept | nDCG@10 delta [CI] | off-topic rejected | Quora rejected | SQuAD rejected | near-domain (nfcorpus) rejected | near-domain (scidocs) rejected | near-domain (scifact) rejected | Near-topic rejected | AUROC vs off-topic | AUROC vs near-topic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scifact / nomic | grid | 0.90 | 0.6000 | 297/300 (99.0%) | -0.0033 [-0.0100, +0.0000] | 291/300 (97.0%) | 252/300 (84.0%) | 227/300 (75.7%) | 116/300 (38.7%) | 197/300 (65.7%) | n/a | 5/300 (1.7%) | 0.998 | 0.693 |
| scifact / nomic | continuous | 0.90 | 0.6398 | 285/300 (95.0%) | -0.0177 [-0.0307, -0.0071] | 297/300 (99.0%) | 279/300 (93.0%) | 260/300 (86.7%) | 179/300 (59.7%) | 268/300 (89.3%) | n/a | 25/300 (8.3%) | 0.998 | 0.693 |
| scifact / all-minilm | grid | 0.82 | 0.4000 | 287/300 (95.7%) | -0.0133 [-0.0258, -0.0033] | 295/300 (98.3%) | 267/300 (89.0%) | 247/300 (82.3%) | 142/300 (47.3%) | 247/300 (82.3%) | n/a | 22/300 (7.3%) | 0.997 | 0.646 |
| scifact / all-minilm | continuous | 0.82 | 0.4356 | 277/300 (92.3%) | -0.0340 [-0.0536, -0.0170] | 295/300 (98.3%) | 278/300 (92.7%) | 263/300 (87.7%) | 177/300 (59.0%) | 268/300 (89.3%) | n/a | 36/300 (12.0%) | 0.997 | 0.646 |
| nfcorpus / nomic | grid | 0.71 | 0.5500 | 288/323 (89.2%) | -0.0041 [-0.0092, -0.0003] | 236/300 (78.7%) | 202/300 (67.3%) | 161/300 (53.7%) | n/a | 206/300 (68.7%) | 4/300 (1.3%) | 47/323 (14.6%) | 0.924 | 0.605 |
| nfcorpus / nomic | continuous | 0.71 | 0.5620 | 283/323 (87.6%) | -0.0041 [-0.0092, -0.0003] | 253/300 (84.3%) | 216/300 (72.0%) | 193/300 (64.3%) | n/a | 230/300 (76.7%) | 4/300 (1.3%) | 59/323 (18.3%) | 0.924 | 0.605 |
| nfcorpus / all-minilm | grid | 0.68 | off | 323/323 (100.0%) | +0.0000 [+0.0000, +0.0000] | 0/300 (0.0%) | 0/300 (0.0%) | 0/300 (0.0%) | n/a | 0/300 (0.0%) | 0/300 (0.0%) | 0/323 (0.0%) | 0.937 | 0.586 |
| nfcorpus / all-minilm | continuous | 0.68 | 0.2807 | 290/323 (89.8%) | -0.0035 [-0.0071, -0.0006] | 263/300 (87.7%) | 219/300 (73.0%) | 193/300 (64.3%) | n/a | 253/300 (84.3%) | 8/300 (2.7%) | 45/323 (13.9%) | 0.937 | 0.586 |
| scidocs / nomic | grid | 0.58 | 0.6500 | 879/900 (97.7%) | -0.0018 [-0.0040, -0.0002] | 259/300 (86.3%) | 224/300 (74.7%) | 248/300 (82.7%) | 201/300 (67.0%) | n/a | 118/300 (39.3%) | 23/900 (2.6%) | 0.984 | 0.549 |
| scidocs / nomic | continuous | 0.58 | 0.6700 | 856/900 (95.1%) | -0.0035 [-0.0059, -0.0015] | 281/300 (93.7%) | 255/300 (85.0%) | 273/300 (91.0%) | 235/300 (78.3%) | n/a | 171/300 (57.0%) | 66/900 (7.3%) | 0.984 | 0.549 |
| scidocs / all-minilm | grid | 0.65 | 0.4500 | 888/900 (98.7%) | -0.0007 [-0.0020, +0.0000] | 249/300 (83.0%) | 229/300 (76.3%) | 243/300 (81.0%) | 191/300 (63.7%) | n/a | 153/300 (51.0%) | 17/900 (1.9%) | 0.988 | 0.553 |
| scidocs / all-minilm | continuous | 0.65 | 0.4908 | 870/900 (96.7%) | -0.0048 [-0.0083, -0.0019] | 282/300 (94.0%) | 256/300 (85.3%) | 268/300 (89.3%) | 234/300 (78.0%) | n/a | 203/300 (67.7%) | 37/900 (4.1%) | 0.988 | 0.553 |
| fiqa / nomic | grid | 0.67 | 0.6500 | 642/648 (99.1%) | +0.0000 [+0.0000, +0.0000] | 251/300 (83.7%) | 177/300 (59.0%) | 227/300 (75.7%) | n/a | n/a | n/a | 14/648 (2.2%) | 0.990 | 0.592 |
| fiqa / nomic | continuous | 0.67 | 0.6768 | 615/648 (94.9%) | -0.0066 [-0.0123, -0.0023] | 283/300 (94.3%) | 231/300 (77.0%) | 261/300 (87.0%) | n/a | n/a | n/a | 59/648 (9.1%) | 0.990 | 0.592 |
| fiqa / all-minilm | grid | 0.65 | 0.5000 | 640/648 (98.8%) | -0.0027 [-0.0068, +0.0000] | 284/300 (94.7%) | 191/300 (63.7%) | 234/300 (78.0%) | n/a | n/a | n/a | 20/648 (3.1%) | 0.996 | 0.605 |
| fiqa / all-minilm | continuous | 0.65 | 0.5287 | 629/648 (97.1%) | -0.0038 [-0.0081, -0.0006] | 289/300 (96.3%) | 223/300 (74.3%) | 256/300 (85.3%) | n/a | n/a | n/a | 45/648 (6.9%) | 0.996 | 0.605 |

Near-domain groups: for SciFact, NFCorpus and SciDocs the other two science collections' queries; FiQA has none (as for DocMind). Held-out calibrated rows: t is set on the 100 calibration queries only; the evaluation queries enter only the metrics.

## 3. Transfer of each calibrated cutoff (descriptive)

Each source run's calibrated t (grid and continuous) applied unchanged to the other embedder on the same collection and to the other collections (same embedder and the other embedder). Kept = answerable evaluation queries of the target with top-1 >= t; off-topic = share of the target's off-topic group rejected; nDCG@10 delta vs no cutoff on the target.

### Calibrated grid

| Source run (t from) | t | Target run | Transfer kind | Answerable kept | nDCG@10 delta | Off-topic rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| scifact / nomic | 0.6000 | scifact / all-minilm | other embedder, same collection | 178/300 (59.3%) | -0.1976 | 300/300 (100.0%) | 190/300 (63.3%) |
| scifact / nomic | 0.6000 | nfcorpus / nomic | other collection, same embedder | 262/323 (81.1%) | -0.0165 | 292/300 (97.3%) | 94/323 (29.1%) |
| scifact / nomic | 0.6000 | nfcorpus / all-minilm | other collection, other embedder | 86/323 (26.6%) | -0.1947 | 300/300 (100.0%) | 278/323 (86.1%) |
| scifact / nomic | 0.6000 | scidocs / nomic | other collection, same embedder | 898/900 (99.8%) | +0.0000 | 149/300 (49.7%) | 4/900 (0.4%) |
| scifact / nomic | 0.6000 | scidocs / all-minilm | other collection, other embedder | 645/900 (71.7%) | -0.0430 | 299/300 (99.7%) | 308/900 (34.2%) |
| scifact / nomic | 0.6000 | fiqa / nomic | other collection, same embedder | 647/648 (99.8%) | +0.0000 | 153/300 (51.0%) | 1/648 (0.2%) |
| scifact / nomic | 0.6000 | fiqa / all-minilm | other collection, other embedder | 515/648 (79.5%) | -0.0503 | 300/300 (100.0%) | 205/648 (31.6%) |
| scifact / all-minilm | 0.4000 | scifact / nomic | other embedder, same collection | 300/300 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/300 (0.0%) |
| scifact / all-minilm | 0.4000 | nfcorpus / nomic | other collection, other embedder | 323/323 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/323 (0.0%) |
| scifact / all-minilm | 0.4000 | nfcorpus / all-minilm | other collection, same embedder | 235/323 (72.8%) | -0.0379 | 298/300 (99.3%) | 115/323 (35.6%) |
| scifact / all-minilm | 0.4000 | scidocs / nomic | other collection, other embedder | 900/900 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/900 (0.0%) |
| scifact / all-minilm | 0.4000 | scidocs / all-minilm | other collection, same embedder | 895/900 (99.4%) | -0.0001 | 180/300 (60.0%) | 6/900 (0.7%) |
| scifact / all-minilm | 0.4000 | fiqa / nomic | other collection, other embedder | 648/648 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/648 (0.0%) |
| scifact / all-minilm | 0.4000 | fiqa / all-minilm | other collection, same embedder | 648/648 (100.0%) | +0.0000 | 223/300 (74.3%) | 0/648 (0.0%) |
| nfcorpus / nomic | 0.5500 | scifact / nomic | other collection, same embedder | 300/300 (100.0%) | +0.0000 | 223/300 (74.3%) | 1/300 (0.3%) |
| nfcorpus / nomic | 0.5500 | scifact / all-minilm | other collection, other embedder | 225/300 (75.0%) | -0.1165 | 300/300 (100.0%) | 126/300 (42.0%) |
| nfcorpus / nomic | 0.5500 | nfcorpus / all-minilm | other embedder, same collection | 133/323 (41.2%) | -0.1443 | 300/300 (100.0%) | 238/323 (73.7%) |
| nfcorpus / nomic | 0.5500 | scidocs / nomic | other collection, same embedder | 900/900 (100.0%) | +0.0000 | 45/300 (15.0%) | 0/900 (0.0%) |
| nfcorpus / nomic | 0.5500 | scidocs / all-minilm | other collection, other embedder | 795/900 (88.3%) | -0.0137 | 294/300 (98.0%) | 140/900 (15.6%) |
| nfcorpus / nomic | 0.5500 | fiqa / nomic | other collection, same embedder | 648/648 (100.0%) | +0.0000 | 36/300 (12.0%) | 0/648 (0.0%) |
| nfcorpus / nomic | 0.5500 | fiqa / all-minilm | other collection, other embedder | 607/648 (93.7%) | -0.0106 | 294/300 (98.0%) | 76/648 (11.7%) |
| nfcorpus / all-minilm | off | scifact / nomic | other collection, other embedder | 300/300 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/300 (0.0%) |
| nfcorpus / all-minilm | off | scifact / all-minilm | other collection, same embedder | 300/300 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/300 (0.0%) |
| nfcorpus / all-minilm | off | nfcorpus / nomic | other embedder, same collection | 323/323 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/323 (0.0%) |
| nfcorpus / all-minilm | off | scidocs / nomic | other collection, other embedder | 900/900 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/900 (0.0%) |
| nfcorpus / all-minilm | off | scidocs / all-minilm | other collection, same embedder | 900/900 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/900 (0.0%) |
| nfcorpus / all-minilm | off | fiqa / nomic | other collection, other embedder | 648/648 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/648 (0.0%) |
| nfcorpus / all-minilm | off | fiqa / all-minilm | other collection, same embedder | 648/648 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/648 (0.0%) |
| scidocs / nomic | 0.6500 | scifact / nomic | other collection, same embedder | 283/300 (94.3%) | -0.0210 | 298/300 (99.3%) | 28/300 (9.3%) |
| scidocs / nomic | 0.6500 | scifact / all-minilm | other collection, other embedder | 122/300 (40.7%) | -0.3283 | 300/300 (100.0%) | 239/300 (79.7%) |
| scidocs / nomic | 0.6500 | nfcorpus / nomic | other collection, same embedder | 206/323 (63.8%) | -0.0614 | 299/300 (99.7%) | 164/323 (50.8%) |
| scidocs / nomic | 0.6500 | nfcorpus / all-minilm | other collection, other embedder | 55/323 (17.0%) | -0.2383 | 300/300 (100.0%) | 294/323 (91.0%) |
| scidocs / nomic | 0.6500 | scidocs / all-minilm | other embedder, same collection | 420/900 (46.7%) | -0.0914 | 299/300 (99.7%) | 546/900 (60.7%) |
| scidocs / nomic | 0.6500 | fiqa / nomic | other collection, same embedder | 642/648 (99.1%) | +0.0000 | 251/300 (83.7%) | 14/648 (2.2%) |
| scidocs / nomic | 0.6500 | fiqa / all-minilm | other collection, other embedder | 360/648 (55.6%) | -0.1338 | 300/300 (100.0%) | 380/648 (58.6%) |
| scidocs / all-minilm | 0.4500 | scifact / nomic | other collection, other embedder | 300/300 (100.0%) | +0.0000 | 3/300 (1.0%) | 0/300 (0.0%) |
| scidocs / all-minilm | 0.4500 | scifact / all-minilm | other collection, same embedder | 274/300 (91.3%) | -0.0364 | 297/300 (99.0%) | 44/300 (14.7%) |
| scidocs / all-minilm | 0.4500 | nfcorpus / nomic | other collection, other embedder | 322/323 (99.7%) | +0.0000 | 6/300 (2.0%) | 1/323 (0.3%) |
| scidocs / all-minilm | 0.4500 | nfcorpus / all-minilm | other collection, same embedder | 208/323 (64.4%) | -0.0598 | 300/300 (100.0%) | 153/323 (47.4%) |
| scidocs / all-minilm | 0.4500 | scidocs / nomic | other embedder, same collection | 900/900 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/900 (0.0%) |
| scidocs / all-minilm | 0.4500 | fiqa / nomic | other collection, other embedder | 648/648 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/648 (0.0%) |
| scidocs / all-minilm | 0.4500 | fiqa / all-minilm | other collection, same embedder | 646/648 (99.7%) | +0.0000 | 262/300 (87.3%) | 4/648 (0.6%) |
| fiqa / nomic | 0.6500 | scifact / nomic | other collection, same embedder | 283/300 (94.3%) | -0.0210 | 298/300 (99.3%) | 28/300 (9.3%) |
| fiqa / nomic | 0.6500 | scifact / all-minilm | other collection, other embedder | 122/300 (40.7%) | -0.3283 | 300/300 (100.0%) | 239/300 (79.7%) |
| fiqa / nomic | 0.6500 | nfcorpus / nomic | other collection, same embedder | 206/323 (63.8%) | -0.0614 | 299/300 (99.7%) | 164/323 (50.8%) |
| fiqa / nomic | 0.6500 | nfcorpus / all-minilm | other collection, other embedder | 55/323 (17.0%) | -0.2383 | 300/300 (100.0%) | 294/323 (91.0%) |
| fiqa / nomic | 0.6500 | scidocs / nomic | other collection, same embedder | 879/900 (97.7%) | -0.0018 | 259/300 (86.3%) | 23/900 (2.6%) |
| fiqa / nomic | 0.6500 | scidocs / all-minilm | other collection, other embedder | 420/900 (46.7%) | -0.0914 | 299/300 (99.7%) | 546/900 (60.7%) |
| fiqa / nomic | 0.6500 | fiqa / all-minilm | other embedder, same collection | 360/648 (55.6%) | -0.1338 | 300/300 (100.0%) | 380/648 (58.6%) |
| fiqa / all-minilm | 0.5000 | scifact / nomic | other collection, other embedder | 300/300 (100.0%) | +0.0000 | 65/300 (21.7%) | 0/300 (0.0%) |
| fiqa / all-minilm | 0.5000 | scifact / all-minilm | other collection, same embedder | 258/300 (86.0%) | -0.0678 | 299/300 (99.7%) | 74/300 (24.7%) |
| fiqa / all-minilm | 0.5000 | nfcorpus / nomic | other collection, other embedder | 311/323 (96.3%) | -0.0012 | 80/300 (26.7%) | 12/323 (3.7%) |
| fiqa / all-minilm | 0.5000 | nfcorpus / all-minilm | other collection, same embedder | 172/323 (53.3%) | -0.1081 | 300/300 (100.0%) | 189/323 (58.5%) |
| fiqa / all-minilm | 0.5000 | scidocs / nomic | other collection, other embedder | 900/900 (100.0%) | +0.0000 | 3/300 (1.0%) | 0/900 (0.0%) |
| fiqa / all-minilm | 0.5000 | scidocs / all-minilm | other collection, same embedder | 863/900 (95.9%) | -0.0052 | 284/300 (94.7%) | 44/900 (4.9%) |
| fiqa / all-minilm | 0.5000 | fiqa / nomic | other embedder, same collection | 648/648 (100.0%) | +0.0000 | 1/300 (0.3%) | 0/648 (0.0%) |

### Calibrated continuous

| Source run (t from) | t | Target run | Transfer kind | Answerable kept | nDCG@10 delta | Off-topic rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| scifact / nomic | 0.6398 | scifact / all-minilm | other embedder, same collection | 131/300 (43.7%) | -0.3075 | 300/300 (100.0%) | 233/300 (77.7%) |
| scifact / nomic | 0.6398 | nfcorpus / nomic | other collection, same embedder | 221/323 (68.4%) | -0.0444 | 296/300 (98.7%) | 149/323 (46.1%) |
| scifact / nomic | 0.6398 | nfcorpus / all-minilm | other collection, other embedder | 63/323 (19.5%) | -0.2283 | 300/300 (100.0%) | 290/323 (89.8%) |
| scifact / nomic | 0.6398 | scidocs / nomic | other collection, same embedder | 886/900 (98.4%) | -0.0012 | 239/300 (79.7%) | 16/900 (1.8%) |
| scifact / nomic | 0.6398 | scidocs / all-minilm | other collection, other embedder | 460/900 (51.1%) | -0.0832 | 299/300 (99.7%) | 507/900 (56.3%) |
| scifact / nomic | 0.6398 | fiqa / nomic | other collection, same embedder | 645/648 (99.5%) | +0.0000 | 237/300 (79.0%) | 7/648 (1.1%) |
| scifact / nomic | 0.6398 | fiqa / all-minilm | other collection, other embedder | 392/648 (60.5%) | -0.1199 | 300/300 (100.0%) | 346/648 (53.4%) |
| scifact / all-minilm | 0.4356 | scifact / nomic | other embedder, same collection | 300/300 (100.0%) | +0.0000 | 1/300 (0.3%) | 0/300 (0.0%) |
| scifact / all-minilm | 0.4356 | nfcorpus / nomic | other collection, other embedder | 323/323 (100.0%) | +0.0000 | 2/300 (0.7%) | 0/323 (0.0%) |
| scifact / all-minilm | 0.4356 | nfcorpus / all-minilm | other collection, same embedder | 217/323 (67.2%) | -0.0526 | 300/300 (100.0%) | 143/323 (44.3%) |
| scifact / all-minilm | 0.4356 | scidocs / nomic | other collection, other embedder | 900/900 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/900 (0.0%) |
| scifact / all-minilm | 0.4356 | scidocs / all-minilm | other collection, same embedder | 890/900 (98.9%) | -0.0002 | 233/300 (77.7%) | 14/900 (1.6%) |
| scifact / all-minilm | 0.4356 | fiqa / nomic | other collection, other embedder | 648/648 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/648 (0.0%) |
| scifact / all-minilm | 0.4356 | fiqa / all-minilm | other collection, same embedder | 646/648 (99.7%) | +0.0000 | 251/300 (83.7%) | 3/648 (0.5%) |
| nfcorpus / nomic | 0.5620 | scifact / nomic | other collection, same embedder | 299/300 (99.7%) | +0.0000 | 245/300 (81.7%) | 2/300 (0.7%) |
| nfcorpus / nomic | 0.5620 | scifact / all-minilm | other collection, other embedder | 216/300 (72.0%) | -0.1320 | 300/300 (100.0%) | 141/300 (47.0%) |
| nfcorpus / nomic | 0.5620 | nfcorpus / all-minilm | other embedder, same collection | 119/323 (36.8%) | -0.1546 | 300/300 (100.0%) | 249/323 (77.1%) |
| nfcorpus / nomic | 0.5620 | scidocs / nomic | other collection, same embedder | 899/900 (99.9%) | +0.0000 | 60/300 (20.0%) | 1/900 (0.1%) |
| nfcorpus / nomic | 0.5620 | scidocs / all-minilm | other collection, other embedder | 764/900 (84.9%) | -0.0199 | 296/300 (98.7%) | 177/900 (19.7%) |
| nfcorpus / nomic | 0.5620 | fiqa / nomic | other collection, same embedder | 648/648 (100.0%) | +0.0000 | 61/300 (20.3%) | 0/648 (0.0%) |
| nfcorpus / nomic | 0.5620 | fiqa / all-minilm | other collection, other embedder | 596/648 (92.0%) | -0.0140 | 297/300 (99.0%) | 99/648 (15.3%) |
| nfcorpus / all-minilm | 0.2807 | scifact / nomic | other collection, other embedder | 300/300 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/300 (0.0%) |
| nfcorpus / all-minilm | 0.2807 | scifact / all-minilm | other collection, same embedder | 300/300 (100.0%) | +0.0000 | 215/300 (71.7%) | 2/300 (0.7%) |
| nfcorpus / all-minilm | 0.2807 | nfcorpus / nomic | other embedder, same collection | 323/323 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/323 (0.0%) |
| nfcorpus / all-minilm | 0.2807 | scidocs / nomic | other collection, other embedder | 900/900 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/900 (0.0%) |
| nfcorpus / all-minilm | 0.2807 | scidocs / all-minilm | other collection, same embedder | 900/900 (100.0%) | +0.0000 | 23/300 (7.7%) | 0/900 (0.0%) |
| nfcorpus / all-minilm | 0.2807 | fiqa / nomic | other collection, other embedder | 648/648 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/648 (0.0%) |
| nfcorpus / all-minilm | 0.2807 | fiqa / all-minilm | other collection, same embedder | 648/648 (100.0%) | +0.0000 | 56/300 (18.7%) | 0/648 (0.0%) |
| scidocs / nomic | 0.6700 | scifact / nomic | other collection, same embedder | 276/300 (92.0%) | -0.0298 | 300/300 (100.0%) | 42/300 (14.0%) |
| scidocs / nomic | 0.6700 | scifact / all-minilm | other collection, other embedder | 99/300 (33.0%) | -0.3833 | 300/300 (100.0%) | 255/300 (85.0%) |
| scidocs / nomic | 0.6700 | nfcorpus / nomic | other collection, same embedder | 182/323 (56.3%) | -0.0836 | 300/300 (100.0%) | 193/323 (59.8%) |
| scidocs / nomic | 0.6700 | nfcorpus / all-minilm | other collection, other embedder | 42/323 (13.0%) | -0.2577 | 300/300 (100.0%) | 299/323 (92.6%) |
| scidocs / nomic | 0.6700 | scidocs / all-minilm | other embedder, same collection | 331/900 (36.8%) | -0.1116 | 300/300 (100.0%) | 632/900 (70.2%) |
| scidocs / nomic | 0.6700 | fiqa / nomic | other collection, same embedder | 620/648 (95.7%) | -0.0060 | 277/300 (92.3%) | 48/648 (7.4%) |
| scidocs / nomic | 0.6700 | fiqa / all-minilm | other collection, other embedder | 276/648 (42.6%) | -0.1730 | 300/300 (100.0%) | 463/648 (71.5%) |
| scidocs / all-minilm | 0.4908 | scifact / nomic | other collection, other embedder | 300/300 (100.0%) | +0.0000 | 44/300 (14.7%) | 0/300 (0.0%) |
| scidocs / all-minilm | 0.4908 | scifact / all-minilm | other collection, same embedder | 261/300 (87.0%) | -0.0612 | 299/300 (99.7%) | 68/300 (22.7%) |
| scidocs / all-minilm | 0.4908 | nfcorpus / nomic | other collection, other embedder | 314/323 (97.2%) | -0.0012 | 59/300 (19.7%) | 9/323 (2.8%) |
| scidocs / all-minilm | 0.4908 | nfcorpus / all-minilm | other collection, same embedder | 175/323 (54.2%) | -0.1030 | 300/300 (100.0%) | 186/323 (57.6%) |
| scidocs / all-minilm | 0.4908 | scidocs / nomic | other embedder, same collection | 900/900 (100.0%) | +0.0000 | 2/300 (0.7%) | 0/900 (0.0%) |
| scidocs / all-minilm | 0.4908 | fiqa / nomic | other collection, other embedder | 648/648 (100.0%) | +0.0000 | 0/300 (0.0%) | 0/648 (0.0%) |
| scidocs / all-minilm | 0.4908 | fiqa / all-minilm | other collection, same embedder | 641/648 (98.9%) | -0.0020 | 282/300 (94.0%) | 18/648 (2.8%) |
| fiqa / nomic | 0.6768 | scifact / nomic | other collection, same embedder | 274/300 (91.3%) | -0.0311 | 300/300 (100.0%) | 47/300 (15.7%) |
| fiqa / nomic | 0.6768 | scifact / all-minilm | other collection, other embedder | 96/300 (32.0%) | -0.3921 | 300/300 (100.0%) | 259/300 (86.3%) |
| fiqa / nomic | 0.6768 | nfcorpus / nomic | other collection, same embedder | 171/323 (52.9%) | -0.0998 | 300/300 (100.0%) | 204/323 (63.2%) |
| fiqa / nomic | 0.6768 | nfcorpus / all-minilm | other collection, other embedder | 41/323 (12.7%) | -0.2584 | 300/300 (100.0%) | 301/323 (93.2%) |
| fiqa / nomic | 0.6768 | scidocs / nomic | other collection, same embedder | 839/900 (93.2%) | -0.0053 | 285/300 (95.0%) | 86/900 (9.6%) |
| fiqa / nomic | 0.6768 | scidocs / all-minilm | other collection, other embedder | 304/900 (33.8%) | -0.1169 | 300/300 (100.0%) | 663/900 (73.7%) |
| fiqa / nomic | 0.6768 | fiqa / all-minilm | other embedder, same collection | 251/648 (38.7%) | -0.1852 | 300/300 (100.0%) | 488/648 (75.3%) |
| fiqa / all-minilm | 0.5287 | scifact / nomic | other collection, other embedder | 300/300 (100.0%) | +0.0000 | 146/300 (48.7%) | 1/300 (0.3%) |
| fiqa / all-minilm | 0.5287 | scifact / all-minilm | other collection, same embedder | 239/300 (79.7%) | -0.0989 | 300/300 (100.0%) | 98/300 (32.7%) |
| fiqa / all-minilm | 0.5287 | nfcorpus / nomic | other collection, other embedder | 297/323 (92.0%) | -0.0041 | 176/300 (58.7%) | 30/323 (9.3%) |
| fiqa / all-minilm | 0.5287 | nfcorpus / all-minilm | other collection, same embedder | 149/323 (46.1%) | -0.1287 | 300/300 (100.0%) | 219/323 (67.8%) |
| fiqa / all-minilm | 0.5287 | scidocs / nomic | other collection, other embedder | 900/900 (100.0%) | +0.0000 | 19/300 (6.3%) | 0/900 (0.0%) |
| fiqa / all-minilm | 0.5287 | scidocs / all-minilm | other collection, same embedder | 833/900 (92.6%) | -0.0094 | 292/300 (97.3%) | 83/900 (9.2%) |
| fiqa / all-minilm | 0.5287 | fiqa / nomic | other embedder, same collection | 648/648 (100.0%) | +0.0000 | 9/300 (3.0%) | 0/648 (0.0%) |

## 4. Sample dependence of the calibrated cutoff (5,000 random 100-query calibration samples, grid rule)

Share of draws with evaluation nDCG@10 loss > 0.01 (no cutoff minus chosen cutoff, over the pool queries not in the sample) and the median off-topic rejection at the chosen cutoff (0 when no grid value qualifies = cutoff off). Pool = calibration + evaluation queries (see Readings 1).

| Run | Pool queries | Draws with nDCG@10 loss > 0.01 | Median loss (5th to 95th) | Off-topic rejection, median (5th to 95th) | Cutoffs chosen (draws) | DocMind Table IV: draws with loss > 0.01 (round 5, larger pools for SciFact/NFCorpus) | DocMind Table IV: FiQA rejection median |
|---|---|---|---|---|---|---|---|
| scifact / nomic | 400 | 619/5000 (12.4%) | 0.0033 (0.0000 to 0.0241) | 97.0% (97.0% to 99.3%) | 0.60 4381, 0.65 608, 0.70 11 | 3319/5000 (66.4%) | 64.7% |
| scifact / all-minilm | 400 | 2110/5000 (42.2%) | 0.0100 (0.0000 to 0.0133) | 98.3% (95.3% to 98.3%) | 0.35 2317, 0.40 2471, 0.45 208, 0.50 4 | 1649/5000 (33.0%) | 63.3% |
| nfcorpus / nomic | 423 | 41/5000 (0.8%) | 0.0037 (0.0000 to 0.0044) | 78.7% (26.7% to 78.7%) | 0.50 1670, 0.55 3289, 0.60 41 | 6/5000 (0.1%) | 65.3% |
| nfcorpus / all-minilm | 423 | 28/5000 (0.6%) | 0.0000 (0.0000 to 0.0000) | 0.0% (0.0% to 0.0%) | off 4972, 0.35 28 | 14/5000 (0.3%) | 65.0% |
| scidocs / nomic | 1000 | 179/5000 (3.6%) | 0.0018 (0.0000 to 0.0018) | 86.3% (49.7% to 86.3%) | 0.60 332, 0.65 4489, 0.70 179 | 496/5000 (9.9%) | 35.3% |
| scidocs / all-minilm | 1000 | 225/5000 (4.5%) | 0.0052 (0.0001 to 0.0058) | 94.7% (60.0% to 94.7%) | 0.40 257, 0.45 1839, 0.50 2679, 0.55 225 | 409/5000 (8.2%) | 34.3% |
| fiqa / nomic | 748 | 113/5000 (2.3%) | 0.0010 (0.0000 to 0.0010) | 83.7% (83.7% to 83.7%) | 0.65 4887, 0.70 113 | n/a (FiQA not in Table IV) | n/a |
| fiqa / all-minilm | 748 | 1285/5000 (25.7%) | 0.0030 (0.0000 to 0.0131) | 94.7% (87.3% to 98.0%) | 0.45 461, 0.50 3254, 0.55 1285 | n/a (FiQA not in Table IV) | n/a |

## 5. Inputs for the generality paragraph: where stock LlamaIndex and DocMind agree or differ

DocMind's gate analogous to the stock cutoff is the max-similarity gate calibrated by the same Hit@10 98% rule (round-5 `gates_symmetric.calibrate_ms`); DocMind's own floor f* is shown too. Transfer for DocMind max-sim: its calibrated t applied unchanged to the other embedder (same collection) with kept = share of answerable evaluation queries with max similarity >= t and off-topic = share of the off-topic group below t.

| Run | Stock cutoff grid | Stock cutoff continuous | DocMind max-sim t grid | DocMind max-sim t continuous | DocMind floor f* (grid) |
|---|---|---|---|---|---|
| scifact / nomic | 0.6000 | 0.6398 | 0.6000 | 0.6450 | 0.6000 |
| scifact / all-minilm | 0.4000 | 0.4356 | 0.4000 | 0.4238 | 0.4000 |
| nfcorpus / nomic | 0.5500 | 0.5620 | 0.5500 | 0.5696 | 0.5500 |
| nfcorpus / all-minilm | off | 0.2807 | off | off | 0.3500 |
| scidocs / nomic | 0.6500 | 0.6700 | 0.6500 | 0.6902 | 0.6500 |
| scidocs / all-minilm | 0.4500 | 0.4908 | 0.5000 | 0.5131 | 0.4000 |
| fiqa / nomic | 0.6500 | 0.6768 | 0.6500 | 0.6565 | 0.7000 |
| fiqa / all-minilm | 0.5000 | 0.5287 | 0.4500 | 0.4890 | 0.5500 |

### Grid thresholds applied across embedders (same collection)

| Transfer | t (stock / DocMind) | Stock cutoff at the target | DocMind max-sim at the target | Target's own calibrated t |
|---|---|---|---|---|
| scifact: t from nomic -> all-minilm | stock 0.6000 / DocMind 0.6000 | kept 178/300 (59.3%); off-topic 300/300 (100.0%) | kept 202/300 (67.3%); off-topic 300/300 (100.0%) | target's own t: stock 0.4000 / DocMind 0.4000 |
| scifact: t from all-minilm -> nomic | stock 0.4000 / DocMind 0.4000 | kept 300/300 (100.0%); off-topic 0/300 (0.0%) | kept 300/300 (100.0%); off-topic 0/300 (0.0%) | target's own t: stock 0.6000 / DocMind 0.6000 |
| nfcorpus: t from nomic -> all-minilm | stock 0.5500 / DocMind 0.5500 | kept 133/323 (41.2%); off-topic 300/300 (100.0%) | kept 151/323 (46.7%); off-topic 300/300 (100.0%) | target's own t: stock off / DocMind off |
| nfcorpus: t from all-minilm -> nomic | stock off / DocMind off | kept 323/323 (100.0%); off-topic 0/300 (0.0%) | source gate off | target's own t: stock 0.5500 / DocMind 0.5500 |
| scidocs: t from nomic -> all-minilm | stock 0.6500 / DocMind 0.6500 | kept 420/900 (46.7%); off-topic 299/300 (99.7%) | kept 342/900 (38.0%); off-topic 299/300 (99.7%) | target's own t: stock 0.4500 / DocMind 0.5000 |
| scidocs: t from all-minilm -> nomic | stock 0.4500 / DocMind 0.5000 | kept 900/900 (100.0%); off-topic 0/300 (0.0%) | kept 900/900 (100.0%); off-topic 1/300 (0.3%) | target's own t: stock 0.6500 / DocMind 0.6500 |
| fiqa: t from nomic -> all-minilm | stock 0.6500 / DocMind 0.6500 | kept 360/648 (55.6%); off-topic 300/300 (100.0%) | kept 276/648 (42.6%); off-topic 299/300 (99.7%) | target's own t: stock 0.5000 / DocMind 0.4500 |
| fiqa: t from all-minilm -> nomic | stock 0.5000 / DocMind 0.4500 | kept 648/648 (100.0%); off-topic 1/300 (0.3%) | kept 648/648 (100.0%); off-topic 0/300 (0.0%) | target's own t: stock 0.6500 / DocMind 0.6500 |

The paper states a finding as common to both systems only where both rows above show it (threshold not transferring across embedders; sample dependence; see also the end-to-end result in `e8_endtoend.md` and E7 for "no gate catching missing evidence"). Compare the Table IV columns in section 4 for sample dependence.
