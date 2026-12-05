# E5: FiQA as a main collection (non-scientific domain), round seven

Produced by `paper/analysis/round7/e5_fiqa.py`. Every number below is computed by that script from saved results.

Rerun from the repository root (Git Bash):

```
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round7/e5_fiqa.py
```

Input files:
- `paper/results/round7/sweep-fiqa-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round7/sweep-fiqa-all-minilm-latest-round4-refill.json`
- `paper/results/round7/sweep-fiqa-nomic-embed-text-latest-plain-round4-refill.json`
- `paper/results/round7/sweep-fiqa-all-minilm-latest-plain-round4-refill.json`
- `paper/results/round7/sufficiency-fiqa-qwen2.5-7b.jsonl`
- `paper/results/round7/sufficiency-fiqa-qwen2.5-7b.done.json`
- `data/benchmarks/fiqa/qrels/{dev,test}.tsv`
- `paper/analysis/round5/{lib5,gapfill,gates_symmetric,sufficiency_gate,calibration_robustness}.py (imported)`


**Status of the plain baselines.** Complete: both embedders' plain sweeps were present for this run.

Pre-registered design (R7 pre-registration, E5; `.claude/plans/claims.md`): FiQA corpus (57,638 documents); all 648 test queries are the evaluation set; calibration on 100 dev queries (`beir.sample` seed 13). Negatives: 300 SciFact test claims as the off-topic group (`offtopic` key; seed 13), 300 Quora and 300 SQuAD questions (seed 13), `near_topic` = the 648 test queries with their judged documents removed. No near-domain group. Embedders nomic-embed-text (GPU) and all-minilm (CPU). Same configurations and plain baselines (BM25, dense, RRF, convex) as SciDocs; **the cross-encoder rerank was skipped** (CPU cost), so the Table I `Rerank` column does not exist for FiQA and "best plain baseline" is the best of BM25 / dense / RRF / convex (chosen per row after seeing the test numbers: descriptive). Stronger gates run: max-sim and the LLM sufficiency check (qwen2.5:7b, round-5 prompt, nomic only); classifier (trained on FiQA negatives) and cross-encoder were not run. Bootstrap: 10,000 paired resamples, seed 20261125 (nDCG deltas of gates), and the sweeps' own paired bootstrap (`evaluation.stats.paired_bootstrap`, seed 7) for Table I, as in the existing Table I. Thresholds chosen on the test queries (matched retention) are descriptive; the quality-bounded rule is post hoc. FiQA queries are questions with long documents, so the "off-topic" group here is the scientific claims, not FiQA questions.

## 1. Table I rows: nDCG@10, DocMind channels and plain baselines (648 test queries)

| Emb. | n | DocMind dense | DocMind BM25 | DocMind hybrid | Δ hybrid − dense [95% CI] | Plain BM25 | Plain dense | Plain RRF | Plain convex | Plain rerank |
|---|---|---|---|---|---|---|---|---|---|---|
| nomic | 648 | 0.357 | 0.214 | 0.337 | -0.0206 [-0.0370, -0.0046] | 0.221 | 0.360 | 0.320 | 0.373 | not run |
| minilm | 648 | 0.349 | 0.214 | 0.346 | -0.0026 [-0.0187, +0.0131] | 0.221 | 0.351 | 0.330 | 0.367 | not run |

Plain-baseline `Rerank` = not run for FiQA (CPU cost). Convex fusion alpha (tuned on the 100 dev queries by nDCG@10): nomic 0.8; minilm 0.8.

Best plain baseline and contrasts (paired bootstrap of the sweep, 95%; descriptive because the best baseline is chosen after seeing the test numbers):

| Emb. | Best plain baseline | Hybrid − best (point) | Hybrid − best [95% CI] | DocMind dense − best [95% CI] |
|---|---|---|---|---|
| nomic | Convex (0.3729) | -0.0363 | -0.0363 [-0.0510, -0.0218] | -0.0157 [-0.0222, -0.0091] |
| minilm | Convex (0.3671) | -0.0211 | -0.0211 [-0.0354, -0.0071] | -0.0185 [-0.0263, -0.0110] |

Cross-check of the two sweep files of one embedder: nomic: max |per-query nDCG difference| between the negatives sweep and the plain sweep over DocMind dense/BM25/hybrid and all floors = 0; minilm: max |per-query nDCG difference| between the negatives sweep and the plain sweep over DocMind dense/BM25/hybrid and all floors = 0.

## 2. Table II rows: floors calibrated on the 100 dev queries, applied to the 648 test queries

Rules as in rounds four and five: **Hit@10 rule** (f*) = highest floor keeping at least 98% of the no-floor hybrid's calibration Hit@10; **quality-bounded** (post hoc) = also at most 0.01 calibration nDCG@10 loss and at most two newly empty answerable lists. Lists are the saved non-refilled grid lists (`hybrid_no_floor`, `floor_*`). Δ = nDCG@10 of the floor list minus the no-floor hybrid, with the 10,000-resample paired bootstrap interval. Empty = answerable test lists that are empty (no floor → floor); newly empty = empty with the floor and not without. Rejected = empty lists among the 300 queries of the group, no floor / floor.

| Emb. | Rule | Floor | nDCG@10 none → floor | Δ [95% CI] | Hit@10 none → floor | Empty answerable none → floor | Newly empty | Calibration Δ | Calibration newly empty | SciFact claims (off-topic) empty (no floor / floor) | Quora empty (no floor / floor) | SQuAD empty (no floor / floor) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nomic | default 0.50 | 0.50 | 0.3367 → 0.3367 | +0.0000 [+0.0000, +0.0000] | 396 → 396 | 0 → 0 | 0 | +0.0000 | 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| nomic | f* Hit@10 rule | 0.70 | 0.3367 → 0.3288 | -0.0079 [-0.0166, +0.0004] | 396 → 389 | 0 → 4 | 4 | +0.0015 | 0 | 0 / 249 | 0 / 37 | 0 / 75 |
| nomic | quality-bounded (post hoc) | 0.70 | 0.3367 → 0.3288 | -0.0079 [-0.0166, +0.0004] | 396 → 389 | 0 → 4 | 4 | +0.0015 | 0 | 0 / 249 | 0 / 37 | 0 / 75 |
| minilm | default 0.50 | 0.50 | 0.3459 → 0.3459 | -0.0000 [-0.0057, +0.0054] | 403 → 403 | 0 → 0 | 0 | -0.0034 | 0 | 81 / 244 | 3 / 32 | 9 / 70 |
| minilm | f* Hit@10 rule | 0.55 | 0.3459 → 0.3346 | -0.0113 [-0.0205, -0.0028] | 403 → 390 | 0 → 1 | 1 | -0.0045 | 0 | 81 / 249 | 3 / 36 | 9 / 75 |
| minilm | quality-bounded (post hoc) | 0.55 | 0.3459 → 0.3346 | -0.0113 [-0.0205, -0.0028] | 403 → 390 | 0 → 1 | 1 | -0.0045 | 0 | 81 / 249 | 3 / 36 | 9 / 75 |

Calibration bootstrap (5,000 resamples of the 100 dev queries): share choosing each floor (`none`, 0.35, ..., 0.70):

| Emb. | Rule | none | 0.35 | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---|---|---|---|---|---|---|---|
| nomic | Hit@10 rule | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 9.84% | 17.74% | 72.42% |
| nomic | quality-bounded | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 14.08% | 18.08% | 67.84% |
| minilm | Hit@10 rule | 0.00% | 0.00% | 0.00% | 10.68% | 26.18% | 54.48% | 7.16% | 0.00% | 1.50% |
| minilm | quality-bounded | 0.00% | 0.00% | 1.68% | 15.30% | 28.28% | 49.24% | 5.12% | 0.00% | 0.38% |

Checks: nomic: gapfill.direction_row (round-five direction-table code) reproduces the quality-bounded-rule Δ -0.007885, interval and counts; minilm: gapfill.direction_row (round-five direction-table code) reproduces the quality-bounded-rule Δ -0.011335, interval and counts.

## 3. Rejection per negative group and answerable kept (floor and max-sim gates)

Rejection = empty list (DocMind floor) or gate closed (max-sim gate). Wilson 95% intervals. The off-topic group is the 300 SciFact claims; near-topic = the 648 test queries with judged documents removed. nDCG Δ vs ungated chunk RRF (10,000 paired resamples, seed 20261125).

### fiqa / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind default 0.50 | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/648 = 0.0% [0.0%, 0.6%] |
| DocMind f* Hit@10 rule (0.70) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3288 | -0.0079 [-0.0166, +0.0004] | 249/300 = 83.0% [78.3%, 86.8%] | 37/300 = 12.3% [9.1%, 16.5%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/648 = 0.8% [0.3%, 1.8%] |
| DocMind f* quality-bounded rule (0.70) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3288 | -0.0079 [-0.0166, +0.0004] | 249/300 = 83.0% [78.3%, 86.8%] | 37/300 = 12.3% [9.1%, 16.5%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/648 = 0.8% [0.3%, 1.8%] |
| Max-sim calibrated, grid (0.6500) | 642/648 = 99.1% [98.0%, 99.6%] | 0.3350 | -0.0017 [-0.0050, +0.0000] | 247/300 = 82.3% [77.6%, 86.2%] | 186/300 = 62.0% [56.4%, 67.3%] | 211/300 = 70.3% [64.9%, 75.2%] | 12/648 = 1.9% [1.1%, 3.2%] |
| Max-sim calibrated, continuous (0.6565) | 641/648 = 98.9% [97.8%, 99.5%] | 0.3350 | -0.0017 [-0.0050, +0.0000] | 261/300 = 87.0% [82.7%, 90.3%] | 200/300 = 66.7% [61.2%, 71.8%] | 227/300 = 75.7% [70.5%, 80.2%] | 17/648 = 2.6% [1.6%, 4.2%] |

### fiqa / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind default 0.50 | 648/648 = 100.0% [99.4%, 100.0%] | 0.3459 | -0.0000 [-0.0057, +0.0054] | 244/300 = 81.3% [76.5%, 85.3%] | 32/300 = 10.7% [7.7%, 14.7%] | 70/300 = 23.3% [18.9%, 28.4%] | 0/648 = 0.0% [0.0%, 0.6%] |
| DocMind f* Hit@10 rule (0.55) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3346 | -0.0113 [-0.0206, -0.0028] | 249/300 = 83.0% [78.3%, 86.8%] | 36/300 = 12.0% [8.8%, 16.2%] | 75/300 = 25.0% [20.4%, 30.2%] | 3/648 = 0.5% [0.2%, 1.4%] |
| DocMind f* quality-bounded rule (0.55) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3346 | -0.0113 [-0.0206, -0.0028] | 249/300 = 83.0% [78.3%, 86.8%] | 36/300 = 12.0% [8.8%, 16.2%] | 75/300 = 25.0% [20.4%, 30.2%] | 3/648 = 0.5% [0.2%, 1.4%] |
| Max-sim calibrated, grid (0.4500) | 646/648 = 99.7% [98.9%, 99.9%] | 0.3444 | -0.0015 [-0.0046, +0.0000] | 265/300 = 88.3% [84.2%, 91.5%] | 163/300 = 54.3% [48.7%, 59.9%] | 186/300 = 62.0% [56.4%, 67.3%] | 5/648 = 0.8% [0.3%, 1.8%] |
| Max-sim calibrated, continuous (0.4890) | 637/648 = 98.3% [97.0%, 99.0%] | 0.3437 | -0.0022 [-0.0060, +0.0000] | 282/300 = 94.0% [90.7%, 96.2%] | 216/300 = 72.0% [66.7%, 76.8%] | 235/300 = 78.3% [73.3%, 82.6%] | 19/648 = 2.9% [1.9%, 4.5%] |

## 4. Table III rows: max-sim AUROC, held-out calibrated max-sim, matched retention (descriptive)

Section A below has the max-sim AUROC against each negative group (the two AUROC columns coincide here because the score is max-sim itself). Section B: held-out calibrated max-sim; the threshold of the first row is the 98% Hit@10 rule applied continuously to the calibration max-sim values, the third row is the grid-calibrated max-sim (Table III convention). Section C: matched retention, thresholds set on the evaluation queries (oracle, descriptive).

## A. AUROC: answerable evaluation queries (positive) against each negative group

| Run | Negative group | Negatives | AUROC max dense similarity | AUROC max dense similarity |
|---|---|---|---|---|
| fiqa / nomic | SciFact claims (off-topic) | 300 | 0.988 | 0.988 |
| fiqa / nomic | Quora | 300 | 0.954 | 0.954 |
| fiqa / nomic | SQuAD | 300 | 0.972 | 0.972 |
| fiqa / nomic | Near-topic (relevant documents removed) | 648 | 0.599 | 0.599 |
| fiqa / minilm | SciFact claims (off-topic) | 300 | 0.992 | 0.992 |
| fiqa / minilm | Quora | 300 | 0.960 | 0.960 |
| fiqa / minilm | SQuAD | 300 | 0.968 | 0.968 |
| fiqa / minilm | Near-topic (relevant documents removed) | 648 | 0.596 | 0.596 |

## B. Held-out calibrated operating point (threshold from the 100 calibration queries, evaluated on the evaluation queries)

| Run | Threshold | Calibration Hit@10 kept (ungated RRF reference) | Calibration queries passing | Calibration queries |
|---|---|---|---|---|
| fiqa / nomic | 0.6565 | 55 of 56 | 98 | 100 |
| fiqa / minilm | 0.4890 | 59 of 60 | 98 | 100 |

### fiqa / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| max dense similarity (calibrated, threshold 0.6565) | 641/648 = 98.9% [97.8%, 99.5%] | 0.3350 | -0.0017 [-0.0050, +0.0000] | 261/300 = 87.0% [82.7%, 90.3%] | 200/300 = 66.7% [61.2%, 71.8%] | 227/300 = 75.7% [70.5%, 80.2%] | 17/648 = 2.6% [1.6%, 4.2%] |
| DocMind f* Hit@10 rule (0.70) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3288 | -0.0079 [-0.0166, +0.0004] | 249/300 = 83.0% [78.3%, 86.8%] | 37/300 = 12.3% [9.1%, 16.5%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/648 = 0.8% [0.3%, 1.8%] |
| Max-sim calibrated, grid (0.65) | 642/648 = 99.1% [98.0%, 99.6%] | 0.3350 | -0.0017 [-0.0050, +0.0000] | 247/300 = 82.3% [77.6%, 86.2%] | 186/300 = 62.0% [56.4%, 67.3%] | 211/300 = 70.3% [64.9%, 75.2%] | 12/648 = 1.9% [1.1%, 3.2%] |

### fiqa / minilm

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| max dense similarity (calibrated, threshold 0.4890) | 637/648 = 98.3% [97.0%, 99.0%] | 0.3437 | -0.0022 [-0.0060, +0.0000] | 282/300 = 94.0% [90.7%, 96.2%] | 216/300 = 72.0% [66.7%, 76.8%] | 235/300 = 78.3% [73.3%, 82.6%] | 19/648 = 2.9% [1.9%, 4.5%] |
| DocMind f* Hit@10 rule (0.55) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3346 | -0.0113 [-0.0206, -0.0028] | 249/300 = 83.0% [78.3%, 86.8%] | 36/300 = 12.0% [8.8%, 16.2%] | 75/300 = 25.0% [20.4%, 30.2%] | 3/648 = 0.5% [0.2%, 1.4%] |
| Max-sim calibrated, grid (0.45) | 646/648 = 99.7% [98.9%, 99.9%] | 0.3444 | -0.0015 [-0.0046, +0.0000] | 265/300 = 88.3% [84.2%, 91.5%] | 163/300 = 54.3% [48.7%, 59.9%] | 186/300 = 62.0% [56.4%, 67.3%] | 5/648 = 0.8% [0.3%, 1.8%] |

## C. Matched retention (descriptive; thresholds of the score gates set on the evaluation queries)

The max dense similarity and max-similarity thresholds are the highest observed evaluation-query values retaining at least as many answerable evaluation queries as DocMind keeps at its calibrated floor f* (Hit@10 rule) and at the default floor 0.50; DocMind rows are the actual floor lists.

#### Target: retention of DocMind f* (Hit@10 rule)

### fiqa / nomic (retention target 644 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.70 | 644/648 = 99.4% [98.4%, 99.8%] | 0.3288 | -0.0079 [-0.0166, +0.0004] | 249/300 = 83.0% [78.3%, 86.8%] | 37/300 = 12.3% [9.1%, 16.5%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/648 = 0.8% [0.3%, 1.8%] |
| Max-sim matched (0.6434) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 234/300 = 78.0% [73.0%, 82.3%] | 172/300 = 57.3% [51.7%, 62.8%] | 199/300 = 66.3% [60.8%, 71.4%] | 10/648 = 1.5% [0.8%, 2.8%] |
| max dense similarity matched (0.6434) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 234/300 = 78.0% [73.0%, 82.3%] | 172/300 = 57.3% [51.7%, 62.8%] | 199/300 = 66.3% [60.8%, 71.4%] | 10/648 = 1.5% [0.8%, 2.8%] |

### fiqa / minilm (retention target 647 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.55 | 647/648 = 99.8% [99.1%, 100.0%] | 0.3346 | -0.0113 [-0.0206, -0.0028] | 249/300 = 83.0% [78.3%, 86.8%] | 36/300 = 12.0% [8.8%, 16.2%] | 75/300 = 25.0% [20.4%, 30.2%] | 3/648 = 0.5% [0.2%, 1.4%] |
| Max-sim matched (0.4302) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 255/300 = 85.0% [80.5%, 88.6%] | 145/300 = 48.3% [42.7%, 54.0%] | 157/300 = 52.3% [46.7%, 57.9%] | 4/648 = 0.6% [0.2%, 1.6%] |
| max dense similarity matched (0.4302) | 647/648 = 99.8% [99.1%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 255/300 = 85.0% [80.5%, 88.6%] | 145/300 = 48.3% [42.7%, 54.0%] | 157/300 = 52.3% [46.7%, 57.9%] | 4/648 = 0.6% [0.2%, 1.6%] |

#### Target: retention of DocMind default floor 0.50

### fiqa / nomic (retention target 648 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/648 = 0.0% [0.0%, 0.6%] |
| Max-sim matched (0.5984) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 103/300 = 34.3% [29.2%, 39.9%] | 62/300 = 20.7% [16.5%, 25.6%] | 63/300 = 21.0% [16.8%, 26.0%] | 0/648 = 0.0% [0.0%, 0.6%] |
| max dense similarity matched (0.5984) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 103/300 = 34.3% [29.2%, 39.9%] | 62/300 = 20.7% [16.5%, 25.6%] | 63/300 = 21.0% [16.8%, 26.0%] | 0/648 = 0.0% [0.0%, 0.6%] |

### fiqa / minilm (retention target 648 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 648/648 = 100.0% [99.4%, 100.0%] | 0.3459 | -0.0000 [-0.0057, +0.0054] | 244/300 = 81.3% [76.5%, 85.3%] | 32/300 = 10.7% [7.7%, 14.7%] | 70/300 = 23.3% [18.9%, 28.4%] | 0/648 = 0.0% [0.0%, 0.6%] |
| Max-sim matched (0.4126) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 238/300 = 79.3% [74.4%, 83.5%] | 118/300 = 39.3% [34.0%, 45.0%] | 137/300 = 45.7% [40.1%, 51.3%] | 2/648 = 0.3% [0.1%, 1.1%] |
| max dense similarity matched (0.4126) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3459 | +0.0000 [+0.0000, +0.0000] | 238/300 = 79.3% [74.4%, 83.5%] | 118/300 = 39.3% [34.0%, 45.0%] | 137/300 = 45.7% [40.1%, 51.3%] | 2/648 = 0.3% [0.1%, 1.1%] |

## 5. LLM sufficiency gate on FiQA (qwen2.5:7b, round-5 prompt 1, nomic)

**Score.** As in `round5/out/sufficiency_gate.md`: `qwen2.5:7b` through Ollama, temperature 0, seed 0, one generated token, 120 words per document, top-5 documents of the saved `refill_hybrid_no_floor` list, prompt variant `p1` (the round-5 prompt); score = log-odds of P(yes) clipped to [1e-12, 1-1e-12]; an empty list or a first token that is neither yes nor no scores -inf and is rejected. **Threshold**: the 98% Hit@10 rule on the 100 dev calibration queries (reference: ungated chunk RRF hits). **Gate**: the ungated chunk RRF list when the score reaches the threshold, else an empty list. Near-topic = the 648 test queries with their judged documents removed. Records per group: test 648, calib 100, neg_quora 300, neg_squad 300, offtopic 300, near_topic 648; prompt text in `paper/results/round7/sufficiency-fiqa-qwen2.5-7b.jsonl.meta.json`.

## Latency (Ollama call per query, from the saved `latency_ms`)

Queries with no documents (no model call) are counted under 'No call'; mean and median are over queries with a call, in seconds per query, total in minutes. The first query of each file includes model loading; means include pauses of the shared laptop.

| Collection | Group | Queries | Model calls | No call | Mean s/query | Median s/query | Total min |
|---|---|---|---|---|---|---|---|
| fiqa | test | 648 | 648 | 0 | 2.79 | 2.73 | 30.1 |
| fiqa | calib | 100 | 100 | 0 | 2.73 | 2.73 | 4.6 |
| fiqa | offtopic | 300 | 300 | 0 | 2.66 | 2.66 | 13.3 |
| fiqa | neg_quora | 300 | 300 | 0 | 2.68 | 2.68 | 13.4 |
| fiqa | neg_squad | 300 | 300 | 0 | 2.69 | 2.69 | 13.4 |
| fiqa | near_topic | 648 | 648 | 0 | 2.72 | 2.72 | 29.4 |
| fiqa | all groups | 2296 | 2296 | 0 | 2.72 | 2.71 | 104.1 |

All groups: 2296 model calls, mean 2.72 s, median 2.71 s, total 1.74 h.

## Score diagnostics (saturation and ties)

| Collection | Group | Queries | Scored | Median p_yes | p >= 0.5 | p >= 0.99 | p <= 0.01 | Clipped | Distinct | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| fiqa | test | 648 | 648 | 0.985 | 59.4% | 49.4% | 30.4% | 1 | 648/648 | logprobs: 648 |
| fiqa | calib | 100 | 100 | 0.911 | 56.0% | 46.0% | 33.0% | 0 | 100/100 | logprobs: 100 |
| fiqa | offtopic | 300 | 300 | 0 | 0.0% | 0.0% | 99.7% | 215 | 86/300 | logprobs: 300 |
| fiqa | neg_quora | 300 | 300 | 5.79e-10 | 8.7% | 7.0% | 87.0% | 72 | 229/300 | logprobs: 300 |
| fiqa | neg_squad | 300 | 300 | 2.05e-11 | 4.0% | 3.0% | 92.7% | 133 | 168/300 | logprobs: 300 |
| fiqa | near_topic | 648 | 648 | 0.109 | 44.3% | 33.6% | 44.8% | 5 | 644/648 | logprobs: 648 |

## A. AUROC: answerable evaluation queries (positive) against each negative group

| Run | Negative group | Negatives | AUROC sufficiency (log-odds) | AUROC max dense similarity |
|---|---|---|---|---|
| fiqa / nomic | SciFact claims (off-topic) | 300 | 0.992 | 0.988 |
| fiqa / nomic | Quora | 300 | 0.882 | 0.954 |
| fiqa / nomic | SQuAD | 300 | 0.948 | 0.972 |
| fiqa / nomic | Near-topic (relevant documents removed) | 648 | 0.605 | 0.599 |

## B. Held-out calibrated operating point (threshold from the 100 calibration queries, evaluated on the evaluation queries)

| Run | Threshold | Calibration Hit@10 kept (ungated RRF reference) | Calibration queries passing | Calibration queries |
|---|---|---|---|---|
| fiqa / nomic | -18.1494 | 55 of 56 | 92 | 100 |

### fiqa / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| sufficiency (log-odds) (calibrated, threshold -18.1494) | 619/648 = 95.5% [93.6%, 96.9%] | 0.3302 | -0.0064 [-0.0120, -0.0022] | 285/300 = 95.0% [91.9%, 96.9%] | 178/300 = 59.3% [53.7%, 64.7%] | 244/300 = 81.3% [76.5%, 85.3%] | 62/648 = 9.6% [7.5%, 12.1%] |
| DocMind f* Hit@10 rule (0.70) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3288 | -0.0079 [-0.0166, +0.0004] | 249/300 = 83.0% [78.3%, 86.8%] | 37/300 = 12.3% [9.1%, 16.5%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/648 = 0.8% [0.3%, 1.8%] |
| Max-sim calibrated, grid (0.65) | 642/648 = 99.1% [98.0%, 99.6%] | 0.3350 | -0.0017 [-0.0050, +0.0000] | 247/300 = 82.3% [77.6%, 86.2%] | 186/300 = 62.0% [56.4%, 67.3%] | 211/300 = 70.3% [64.9%, 75.2%] | 12/648 = 1.9% [1.1%, 3.2%] |

## C. Matched retention (descriptive; thresholds of the score gates set on the evaluation queries)

The sufficiency (log-odds) and max-similarity thresholds are the highest observed evaluation-query values retaining at least as many answerable evaluation queries as DocMind keeps at its calibrated floor f* (Hit@10 rule) and at the default floor 0.50; DocMind rows are the actual floor lists.

#### Target: retention of DocMind f* (Hit@10 rule)

### fiqa / nomic (retention target 644 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.70 | 644/648 = 99.4% [98.4%, 99.8%] | 0.3288 | -0.0079 [-0.0166, +0.0004] | 249/300 = 83.0% [78.3%, 86.8%] | 37/300 = 12.3% [9.1%, 16.5%] | 75/300 = 25.0% [20.4%, 30.2%] | 5/648 = 0.8% [0.3%, 1.8%] |
| Max-sim matched (0.6434) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 234/300 = 78.0% [73.0%, 82.3%] | 172/300 = 57.3% [51.7%, 62.8%] | 199/300 = 66.3% [60.8%, 71.4%] | 10/648 = 1.5% [0.8%, 2.8%] |
| sufficiency (log-odds) matched (-23.0654) | 644/648 = 99.4% [98.4%, 99.8%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 260/300 = 86.7% [82.4%, 90.1%] | 118/300 = 39.3% [34.0%, 45.0%] | 203/300 = 67.7% [62.2%, 72.7%] | 16/648 = 2.5% [1.5%, 4.0%] |

#### Target: retention of DocMind default floor 0.50

### fiqa / nomic (retention target 648 of 648)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/648 = 0.0% [0.0%, 0.6%] |
| Max-sim matched (0.5984) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 103/300 = 34.3% [29.2%, 39.9%] | 62/300 = 20.7% [16.5%, 25.6%] | 63/300 = 21.0% [16.8%, 26.0%] | 0/648 = 0.0% [0.0%, 0.6%] |
| sufficiency (log-odds) matched (-27.6310) | 648/648 = 100.0% [99.4%, 100.0%] | 0.3367 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/648 = 0.0% [0.0%, 0.6%] |

## D. Complement check: max similarity, sufficiency and their rank average

AUROC of the answerable evaluation queries (positive) against the hardest negatives; 'rank average' = mean of the two scores' pooled ranks, then AUROC (no fitting, no threshold). Near-topic uses the same queries on both sides.

| Collection | Negative group | Negatives | AUROC max dense similarity | AUROC sufficiency | AUROC rank average |
|---|---|---|---|---|---|
| fiqa | Near-topic (relevant documents removed) | 648 | 0.599 | 0.605 | 0.625 |

### Headline row (qwen2.5:7b prompt 1, FiQA, nomic; Table V format)

| Threshold | Kept | Δ nDCG@10 [CI] | SciFact claims (off-topic) rejected | Quora rejected | SQuAD rejected | Near-topic rejected | AUROC vs off-topic claims | AUROC vs near-topic |
|---|---|---|---|---|---|---|---|---|
| -18.1494 (Hit@10 55 of 56) | 619/648 = 95.5% [93.6%, 96.9%] | -0.0064 [-0.0120, -0.0022] | 285/300 = 95.0% [91.9%, 96.9%] | 178/300 = 59.3% [53.7%, 64.7%] | 244/300 = 81.3% [76.5%, 85.3%] | 62/648 = 9.6% [7.5%, 12.1%] | 0.992 | 0.605 |

## 6. Table III, all columns (DocMind gate vs max-sim gate, both calibrated by the Hit@10 rule on the 100 dev queries)

Computed with the round-five `gates_symmetric.py` functions imported unchanged (`calibrate_doc_grid`, `calibrate_doc_cont`, `calibrate_ms`, `doc_point`, `ms_point`, `compare`): the continuous DocMind gate is emulated (a list is empty iff no candidate has keyword evidence and the best dense similarity is below max(0.3, f); nDCG@10 from the nearest grid list) and calibrated over [0.35, 0.70] by the 98% Hit@10 rule on the 100 dev queries; max-sim thresholds by the same rule on the grid and over the observed calibration values (plus 0.35, 0.70). FiQA column = the 300 SciFact claims (`offtopic`), Near = `near_topic` (648 test queries without judged documents). Δ = max-sim minus DocMind nDCG@10 with the 95% interval of 10,000 paired resamples (seed 20261125, thresholds fixed); Δ is bold in the paper if its interval excludes zero. The matched-retention columns of Table III are section 4C above (unchanged).

### Calibrated grid

| Run | Calibration Hit@10 under DocMind gate | Calibration Hit@10 under max-sim gate | Test lists whose emulated emptiness disagrees with the nearest grid list |
|---|---|---|---|
| fiqa / nomic | 56 of 56 (hybrid no floor) | 55 of 56 (ungated RRF) | 0 |
| fiqa / minilm | 59 of 60 (hybrid no floor) | 59 of 60 (ungated RRF) | 0 |

| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| fiqa / nomic | calibrated | 0.70 | 0.65 | 644 / 642 of 648 |
| fiqa / minilm | calibrated | 0.55 | 0.45 | 647 / 646 of 648 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| fiqa / nomic | calibrated | 249/300 (83.0%) | 247/300 (82.3%) | -0.7 [-5.7, +4.3] | 5/648 (0.8%) | 12/648 (1.9%) | +1.1 [+0.0, +2.3] |
| fiqa / minilm | calibrated | 249/300 (83.0%) | 265/300 (88.3%) | +5.3 [+1.0, +9.7] | 3/648 (0.5%) | 5/648 (0.8%) | +0.3 [-0.5, +1.2] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| fiqa / nomic | calibrated | 0.3367 | 0.3288 | 0.3350 | -0.0079 [-0.0166, +0.0004] | -0.0017 [-0.0050, +0.0000] | +0.0062 [-0.0023, +0.0151] |
| fiqa / minilm | calibrated | 0.3459 | 0.3346 | 0.3444 | -0.0113 [-0.0206, -0.0028] | -0.0015 [-0.0046, +0.0000] | +0.0098 [+0.0004, +0.0197] |

### Calibrated continuously

| Run | Calibration Hit@10 under DocMind gate | Calibration Hit@10 under max-sim gate | Test lists whose emulated emptiness disagrees with the nearest grid list |
|---|---|---|---|
| fiqa / nomic | 56 of 56 (hybrid no floor) | 55 of 56 (ungated RRF) | 0 |
| fiqa / minilm | 59 of 60 (hybrid no floor) | 59 of 60 (ungated RRF) | 2 |

| Run | Point | DocMind threshold | Max-sim threshold | Eval kept (DocMind / max-sim) |
|---|---|---|---|---|
| fiqa / nomic | calibrated | 0.70 | 0.6565 | 644 / 641 of 648 |
| fiqa / minilm | calibrated | 0.575 | 0.489 | 645 / 637 of 648 |

| Run | Point | FiQA rejected DocMind | FiQA rejected max-sim | FiQA Δ pp (max − DocMind) [CI] | Near-topic rejected DocMind | Near-topic rejected max-sim | Near-topic Δ pp [CI] |
|---|---|---|---|---|---|---|---|
| fiqa / nomic | calibrated | 249/300 (83.0%) | 261/300 (87.0%) | +4.0 [-0.7, +9.0] | 5/648 (0.8%) | 17/648 (2.6%) | +1.9 [+0.6, +3.2] |
| fiqa / minilm | calibrated | 250/300 (83.3%) | 282/300 (94.0%) | +10.7 [+6.3, +15.0] | 6/648 (0.9%) | 19/648 (2.9%) | +2.0 [+0.5, +3.5] |

| Run | Point | nDCG@10 ungated RRF | nDCG DocMind | nDCG max-sim | DocMind − ungated [CI] | Max-sim − ungated [CI] | Max-sim − DocMind [CI] |
|---|---|---|---|---|---|---|---|
| fiqa / nomic | calibrated | 0.3367 | 0.3288 | 0.3350 | -0.0079 [-0.0166, +0.0004] | -0.0017 [-0.0050, +0.0000] | +0.0062 [-0.0023, +0.0151] |
| fiqa / minilm | calibrated | 0.3459 | 0.3331 | 0.3437 | -0.0129 [-0.0227, -0.0039] | -0.0022 [-0.0060, +0.0000] | +0.0107 [+0.0010, +0.0209] |

### Table III cells (FiQA rows)

| Run | Calibration | DM threshold | MS threshold | FiQA DM | FiQA MS | Kept DM | Kept MS | Δ MS − DM [95% CI] | CI excludes 0 | Near DM | Near MS | Δ as TeX |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fiqa / nomic | grid | 0.70 | 0.65 | 83.0 | 82.3 | 644 | 642 | +0.0062 [-0.0023, +0.0151] | False | 0.8 | 1.9 | $+0.006$ |
| fiqa / nomic | cont | 0.70 | 0.6565 | 83.0 | 87.0 | 644 | 641 | +0.0062 [-0.0023, +0.0151] | False | 0.8 | 2.6 | $+0.006$ |
| fiqa / minilm | grid | 0.55 | 0.45 | 83.0 | 88.3 | 647 | 646 | +0.0098 [+0.0004, +0.0197] | True | 0.5 | 0.8 | $\mathbf{+0.010}$ |
| fiqa / minilm | cont | 0.575 | 0.489 | 83.3 | 94.0 | 645 | 637 | +0.0107 [+0.0010, +0.0209] | True | 0.9 | 2.9 | $\mathbf{+0.011}$ |

Check 1: for both embedders the grid FiQA rejection, kept and near-topic counts of both gates equal those of the `lib5` summaries in section 3 (asserted).

### Check 2: the same code path on the six round-five rows of Table III

Compared with the printed cells (FiQA DM/MS, Kept DM/MS, Δ to three decimals, bold, Near DM/MS), calibrated on the grid and continuously:

| Run | Calibration | Reproduces the paper row |
|---|---|---|
| scifact / nomic | grid | yes |
| scifact / nomic | cont | yes |
| scifact / minilm | grid | yes |
| scifact / minilm | cont | yes |
| nfcorpus / nomic | grid | yes |
| nfcorpus / nomic | cont | yes |
| nfcorpus / minilm | grid | yes |
| nfcorpus / minilm | cont | yes |
| scidocs / nomic | grid | yes |
| scidocs / nomic | cont | yes |
| scidocs / minilm | grid | yes |
| scidocs / minilm | cont | yes |

All 12 cell groups reproduce.
