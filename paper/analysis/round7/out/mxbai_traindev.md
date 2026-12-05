# mxbai-embed-large train / dev rows for Table I (existing round-five sweeps), round seven

Produced by `paper/analysis/round7/mxbai_traindev.py`. Every number below is computed by that script from saved results.

Rerun from the repository root (Git Bash):

```
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round7/mxbai_traindev.py
```

Input files:
- `paper/results/round5/sweep-scifact-train-mxbai-embed-large-latest-plain-round4-refill.json`
- `paper/results/round5/sweep-nfcorpus-dev-mxbai-embed-large-latest-plain-round4-refill.json`
- `paper/results/sweep-scifact-train-nomic-embed-text-latest-plain-kw2.json`
- `paper/results/sweep-scifact-train-all-minilm-latest-plain-kw2.json`
- `paper/results/sweep-nfcorpus-dev-nomic-embed-text-latest-plain-kw2.json`
- `paper/results/sweep-nfcorpus-dev-all-minilm-latest-plain-kw2.json`


Table I columns as in the paper: nDCG@10 of DocMind dense / BM25 / hybrid (channels without the floor: saved `vector_only`, `bm25_only`, `hybrid_no_floor` lists), Δ hybrid − dense with the sweeps' own unadjusted 95% paired bootstrap (`evaluation.stats.paired_bootstrap`, seed 7; asserted equal to the saved `paired` entry), and the plain baselines BM25, dense, RRF, convex (alpha tuned on the 100 calibration queries) and cross-encoder rerank. Every per-query nDCG@10 is recomputed from the saved lists and asserted equal to the saved `per_query_ndcg`. The mxbai sweeps are the same files used for the mxbai calibration rows (`round5/out/gapfill.md`).

## 1. New rows (mxbai)

| Queries | Emb. | n | DocMind dense | DocMind BM25 | DocMind hybrid | Δ hybrid − dense [95% CI] | Plain BM25 | Plain dense | Plain RRF | Plain convex | Plain rerank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SciFact train | mxbai | 809 | 0.765 | 0.580 | 0.764 | -0.0010 [-0.0162, +0.0143] | 0.667 | 0.770 | 0.744 | 0.786 | missing (not run) |
| NFCorpus dev | mxbai | 324 | 0.328 | 0.250 | 0.327 | -0.0005 [-0.0133, +0.0122] | 0.273 | 0.356 | 0.342 | 0.359 | missing (not run) |

### What is missing

The **Rerank column cannot be filled** for the new mxbai train / dev rows: the round-five mxbai SciFact-train and NFCorpus-dev sweeps were run without the cross-encoder (SciFact train: saved plain.reranker = None, rerank list stored: False; NFCorpus dev: saved plain.reranker = None, rerank list stored: False), and the older mxbai sweeps that do carry `rerank` cover only the SciFact and NFCorpus test queries, not the 809 train / 324 dev queries. Filling it would need a new cross-encoder pass (CPU) over these sweeps' top-50 RRF candidates, which this task does not run. Consequence: "best plain baseline" for these two rows is the best of BM25 / dense / RRF / convex, and the row-best bold in Table I could change if a rerank value were added (for nomic on SciFact train the rerank value was 0.715, not the best; for minilm it was the best).

Best plain baseline per new row (descriptive; chosen after seeing the evaluation numbers):

| Queries | Best available plain baseline | nDCG@10 | Hybrid − best (point) | Hybrid − best [95% CI] |
|---|---|---|---|---|
| SciFact train | Convex | 0.7857 | -0.0213 | -0.0213 [-0.0341, -0.0086] |
| NFCorpus dev | Convex | 0.3591 | -0.0320 | -0.0320 [-0.0425, -0.0213] |

## 2. Reproduction rows (existing nomic / minilm train / dev rows of Table I, same function)

The same code applied to the existing sweeps behind the paper's Table I rows; compare with the paper's rows (SciFact train: nomic 0.710 / 0.580 / 0.728, +0.018 [0.004, 0.033]; minilm 0.662 / 0.580 / 0.697, +0.035 [0.021, 0.050]; NFCorpus dev: nomic 0.302 / 0.250 / 0.313 +0.010; minilm 0.267 / 0.250 / 0.303, +0.036).

| Queries | Emb. | n | DocMind dense | DocMind BM25 | DocMind hybrid | Δ hybrid − dense [95% CI] | Plain BM25 | Plain dense | Plain RRF | Plain convex | Plain rerank |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SciFact train | nomic | 809 | 0.710 | 0.580 | 0.728 | +0.0184 [+0.0041, +0.0327] | 0.667 | 0.716 | 0.723 | 0.716 | 0.715 |
| SciFact train | minilm | 809 | 0.662 | 0.580 | 0.697 | +0.0353 [+0.0211, +0.0495] | 0.667 | 0.669 | 0.694 | 0.706 | 0.715 |
| NFCorpus dev | nomic | 324 | 0.302 | 0.250 | 0.313 | +0.0105 [-0.0013, +0.0219] | 0.273 | 0.326 | 0.323 | 0.336 | 0.331 |
| NFCorpus dev | minilm | 324 | 0.267 | 0.250 | 0.303 | +0.0355 [+0.0222, +0.0493] | 0.273 | 0.301 | 0.316 | 0.319 | 0.330 |
