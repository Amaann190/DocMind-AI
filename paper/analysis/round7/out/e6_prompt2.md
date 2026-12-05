# E6: second sufficiency prompt (qwen2.5:7b, P2) and the maximum near-topic rejection X, round seven

Produced by `paper/analysis/round7/e6_prompt2.py`. Every number below is computed by that script from saved results.

Rerun from the repository root (Git Bash):

```
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round7/e6_prompt2.py   # run e5_fiqa.py first
```

Input files:
- `paper/results/round7/sufficiency-scifact-qwen2.5-7b-p2.jsonl`
- `paper/results/round7/sufficiency-scifact-qwen2.5-7b-p2.done.json`
- `paper/results/round7/sufficiency-scifact-qwen2.5-7b-p2.jsonl.meta.json`
- `paper/results/round5/sufficiency-scifact-qwen2.5-7b.jsonl`
- `paper/results/round5/sweep-scifact-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round7/sufficiency-nfcorpus-qwen2.5-7b-p2.jsonl`
- `paper/results/round7/sufficiency-nfcorpus-qwen2.5-7b-p2.done.json`
- `paper/results/round7/sufficiency-nfcorpus-qwen2.5-7b-p2.jsonl.meta.json`
- `paper/results/round5/sufficiency-nfcorpus-qwen2.5-7b.jsonl`
- `paper/results/round5/sweep-nfcorpus-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round7/sufficiency-scidocs-qwen2.5-7b-p2.jsonl`
- `paper/results/round7/sufficiency-scidocs-qwen2.5-7b-p2.done.json`
- `paper/results/round7/sufficiency-scidocs-qwen2.5-7b-p2.jsonl.meta.json`
- `paper/results/round5/sufficiency-scidocs-qwen2.5-7b.jsonl`
- `paper/results/round5/sweep-scidocs-nomic-embed-text-latest-round4-refill.json`
- `paper/analysis/round5/out/{negatives,classifier,cross_encoder_gate,sufficiency_gate,gates_symmetric}.md`
- `paper/analysis/round6/out/sufficiency_gate-llama3.1-8b.md`
- `paper/analysis/round7/out/e5_gate_rows.json (from e5_fiqa.py)`


Pre-registered design (R7 pre-registration, E6; `.claude/plans/claims.md`): qwen2.5:7b with prompt P2 on SciFact, NFCorpus and SciDocs, the same groups, top 5 documents, 120 words per document, temperature 0, seed 0, the same threshold rule as the round-5 qwen prompt-1 run (98% Hit@10 rule on the 100 calibration queries, reference: ungated chunk RRF hits; score = log-odds of P(yes) clipped to [1e-12, 1-1e-12]; gate = ungated chunk RRF list if score >= threshold, else empty) and the same metrics as `round5/out/sufficiency_gate.md`. The prompt stored in every `.meta.json` equals the pre-registered P2 text (asserted):

```
You will see numbered passages and then a query, which is a question or a claim.

Passages:
{passages}

Query: {query}

Do the passages state the answer to the question, or state evidence that supports or refutes the claim? A passage on the same topic that does not state it does not count. Answer with one word: Yes or No.
```

Comparison with prompt 1 (section 2) is descriptive. Thresholds are set on the calibration queries only (held-out); matched-retention rows in the sufficiency sections set thresholds on the evaluation queries and are descriptive.

## 1. Prompt P2: the round-5 sufficiency analysis

### Latency (Ollama call per query, from the saved `latency_ms`)

Queries with no documents (no model call) are counted under 'No call'; mean and median are over queries with a call, in seconds per query, total in minutes. The first query of each file includes model loading; means include pauses of the shared laptop.

| Collection | Group | Queries | Model calls | No call | Mean s/query | Median s/query | Total min |
|---|---|---|---|---|---|---|---|
| scifact | test | 300 | 300 | 0 | 2.97 | 2.86 | 14.9 |
| scifact | calib | 100 | 100 | 0 | 2.86 | 2.86 | 4.8 |
| scifact | offtopic | 300 | 300 | 0 | 2.80 | 2.81 | 14.0 |
| scifact | neg_quora | 300 | 300 | 0 | 2.81 | 2.82 | 14.1 |
| scifact | neg_squad | 300 | 300 | 0 | 2.81 | 2.81 | 14.1 |
| scifact | neg_near_nfcorpus | 300 | 300 | 0 | 2.85 | 2.84 | 14.2 |
| scifact | neg_near_scidocs | 300 | 300 | 0 | 2.80 | 2.80 | 14.0 |
| scifact | near_topic | 300 | 300 | 0 | 2.98 | 2.87 | 14.9 |
| scifact | all groups | 2200 | 2200 | 0 | 2.86 | 2.83 | 104.9 |
| nfcorpus | test | 323 | 323 | 0 | 2.82 | 2.81 | 15.2 |
| nfcorpus | calib | 100 | 100 | 0 | 2.98 | 2.83 | 5.0 |
| nfcorpus | offtopic | 300 | 300 | 0 | 2.91 | 2.81 | 14.6 |
| nfcorpus | neg_quora | 300 | 300 | 0 | 2.81 | 2.81 | 14.0 |
| nfcorpus | neg_squad | 300 | 300 | 0 | 2.87 | 2.81 | 14.3 |
| nfcorpus | neg_near_scifact | 300 | 300 | 0 | 2.85 | 2.84 | 14.2 |
| nfcorpus | neg_near_scidocs | 300 | 300 | 0 | 2.92 | 2.82 | 14.6 |
| nfcorpus | near_topic | 323 | 313 | 10 | 2.80 | 2.81 | 14.6 |
| nfcorpus | all groups | 2246 | 2236 | 10 | 2.86 | 2.81 | 106.6 |
| scidocs | test | 900 | 900 | 0 | 2.86 | 2.79 | 42.9 |
| scidocs | calib | 100 | 100 | 0 | 2.79 | 2.80 | 4.7 |
| scidocs | offtopic | 300 | 300 | 0 | 2.76 | 2.77 | 13.8 |
| scidocs | neg_quora | 300 | 300 | 0 | 2.78 | 2.79 | 13.9 |
| scidocs | neg_squad | 300 | 300 | 0 | 2.79 | 2.79 | 14.0 |
| scidocs | neg_near_scifact | 300 | 300 | 0 | 2.87 | 2.81 | 14.3 |
| scidocs | neg_near_nfcorpus | 300 | 300 | 0 | 2.96 | 2.80 | 14.8 |
| scidocs | near_topic | 900 | 900 | 0 | 2.82 | 2.79 | 42.3 |
| scidocs | all groups | 3400 | 3400 | 0 | 2.84 | 2.79 | 160.7 |

All groups: 7836 model calls, mean 2.85 s, median 2.81 s, total 6.20 h.

### Score diagnostics (saturation and ties)

| Collection | Group | Queries | Scored | Median p_yes | p >= 0.5 | p >= 0.99 | p <= 0.01 | Clipped | Distinct | Sources |
|---|---|---|---|---|---|---|---|---|---|---|
| scifact | test | 300 | 300 | 6.71e-05 | 35.3% | 26.7% | 59.3% | 0 | 300/300 | logprobs: 300 |
| scifact | calib | 100 | 100 | 2.09e-05 | 34.0% | 28.0% | 63.0% | 0 | 100/100 | logprobs: 100 |
| scifact | offtopic | 300 | 300 | 4.39e-11 | 0.3% | 0.0% | 99.7% | 121 | 180/300 | logprobs: 300 |
| scifact | neg_quora | 300 | 300 | 8.49e-11 | 2.0% | 1.0% | 97.3% | 95 | 206/300 | logprobs: 300 |
| scifact | neg_squad | 300 | 300 | 1.08e-10 | 0.3% | 0.3% | 98.3% | 81 | 220/300 | logprobs: 300 |
| scifact | neg_near_nfcorpus | 300 | 300 | 4.81e-08 | 27.0% | 23.0% | 68.7% | 6 | 295/300 | logprobs: 300 |
| scifact | neg_near_scidocs | 300 | 300 | 6.54e-11 | 1.0% | 0.3% | 99.0% | 106 | 195/300 | logprobs: 300 |
| scifact | near_topic | 300 | 300 | 8.79e-09 | 10.3% | 6.7% | 86.0% | 1 | 300/300 | logprobs: 300 |
| nfcorpus | test | 323 | 323 | 1 | 61.3% | 56.0% | 31.0% | 1 | 323/323 | logprobs: 323 |
| nfcorpus | calib | 100 | 100 | 1 | 64.0% | 53.0% | 30.0% | 0 | 100/100 | logprobs: 100 |
| nfcorpus | offtopic | 300 | 300 | 1.74e-11 | 1.0% | 0.3% | 99.0% | 149 | 152/300 | logprobs: 300 |
| nfcorpus | neg_quora | 300 | 300 | 7.77e-11 | 0.7% | 0.3% | 98.7% | 109 | 192/300 | logprobs: 300 |
| nfcorpus | neg_squad | 300 | 300 | 8.87e-11 | 0.3% | 0.0% | 98.0% | 101 | 200/300 | logprobs: 300 |
| nfcorpus | neg_near_scifact | 300 | 300 | 1.68e-10 | 2.7% | 1.7% | 96.7% | 38 | 263/300 | logprobs: 300 |
| nfcorpus | neg_near_scidocs | 300 | 300 | 0 | 1.3% | 0.7% | 98.7% | 189 | 112/300 | logprobs: 300 |
| nfcorpus | near_topic | 323 | 313 | 0.00136 | 40.9% | 32.6% | 53.4% | 1 | 313/313 | logprobs: 313, no_documents: 10 |
| scidocs | test | 900 | 900 | 8.69e-05 | 30.3% | 23.8% | 59.9% | 1 | 900/900 | logprobs: 900 |
| scidocs | calib | 100 | 100 | 6.07e-05 | 28.0% | 19.0% | 62.0% | 0 | 100/100 | logprobs: 100 |
| scidocs | offtopic | 300 | 300 | 1.74e-09 | 2.7% | 1.0% | 95.0% | 19 | 282/300 | logprobs: 300 |
| scidocs | neg_quora | 300 | 300 | 1.22e-09 | 3.7% | 2.3% | 93.0% | 24 | 277/300 | logprobs: 300 |
| scidocs | neg_squad | 300 | 300 | 2.53e-10 | 0.3% | 0.3% | 98.3% | 44 | 257/300 | logprobs: 300 |
| scidocs | neg_near_scifact | 300 | 300 | 3.17e-10 | 1.7% | 0.7% | 97.3% | 14 | 287/300 | logprobs: 300 |
| scidocs | neg_near_nfcorpus | 300 | 300 | 2.52e-08 | 26.3% | 20.7% | 72.0% | 7 | 294/300 | logprobs: 300 |
| scidocs | near_topic | 900 | 900 | 1.99e-05 | 26.7% | 19.2% | 66.0% | 1 | 900/900 | logprobs: 900 |

### A. AUROC: answerable evaluation queries (positive) against each negative group

| Run | Negative group | Negatives | AUROC sufficiency P2 (log-odds) | AUROC max dense similarity |
|---|---|---|---|---|
| scifact / nomic | FiQA | 300 | 0.949 | 0.998 |
| scifact / nomic | Quora | 300 | 0.900 | 0.990 |
| scifact / nomic | SQuAD | 300 | 0.902 | 0.978 |
| scifact / nomic | Near-domain (nfcorpus queries) | 300 | 0.624 | 0.935 |
| scifact / nomic | Near-domain (scidocs queries) | 300 | 0.934 | 0.976 |
| scifact / nomic | Near-topic (relevant documents removed) | 300 | 0.722 | 0.693 |
| nfcorpus / nomic | FiQA | 300 | 0.966 | 0.939 |
| nfcorpus / nomic | Quora | 300 | 0.948 | 0.907 |
| nfcorpus / nomic | SQuAD | 300 | 0.950 | 0.865 |
| nfcorpus / nomic | Near-domain (scifact queries) | 300 | 0.925 | 0.533 |
| nfcorpus / nomic | Near-domain (scidocs queries) | 300 | 0.975 | 0.896 |
| nfcorpus / nomic | Near-topic (relevant documents removed) | 323 | 0.672 | 0.607 |
| scidocs / nomic | FiQA | 300 | 0.840 | 0.988 |
| scidocs / nomic | Quora | 300 | 0.814 | 0.977 |
| scidocs / nomic | SQuAD | 300 | 0.899 | 0.980 |
| scidocs / nomic | Near-domain (scifact queries) | 300 | 0.908 | 0.899 |
| scidocs / nomic | Near-domain (nfcorpus queries) | 300 | 0.663 | 0.955 |
| scidocs / nomic | Near-topic (relevant documents removed) | 900 | 0.539 | 0.548 |

### B. Held-out calibrated operating point (threshold from the 100 calibration queries, evaluated on the evaluation queries)

| Run | Threshold | Calibration Hit@10 kept (ungated RRF reference) | Calibration queries passing | Calibration queries |
|---|---|---|---|---|
| scifact / nomic | -23.4408 | 87 of 88 | 99 | 100 |
| nfcorpus / nomic | -20.6079 | 69 of 70 | 92 | 100 |
| scidocs / nomic | -21.7707 | 55 of 56 | 98 | 100 |

### scifact / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| sufficiency P2 (log-odds) (calibrated, threshold -23.4408) | 298/300 = 99.3% [97.6%, 99.8%] | 0.7172 | -0.0033 [-0.0100, +0.0000] | 178/300 = 59.3% [53.7%, 64.7%] | 131/300 = 43.7% [38.2%, 49.3%] | 115/300 = 38.3% [33.0%, 43.9%] | 19/300 = 6.3% [4.1%, 9.7%] | 152/300 = 50.7% [45.0%, 56.3%] | 10/300 = 3.3% [1.8%, 6.0%] |
| DocMind f* Hit@10 rule (0.60) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7135 | -0.0070 [-0.0167, +0.0000] | 180/300 = 60.0% [54.4%, 65.4%] | 108/300 = 36.0% [30.8%, 41.6%] | 114/300 = 38.0% [32.7%, 43.6%] | 44/300 = 14.7% [11.1%, 19.1%] | 96/300 = 32.0% [27.0%, 37.5%] | 2/300 = 0.7% [0.2%, 2.4%] |
| Max-sim calibrated, grid (0.60) | 298/300 = 99.3% [97.6%, 99.8%] | 0.7174 | -0.0031 [-0.0084, +0.0000] | 271/300 = 90.3% [86.5%, 93.2%] | 232/300 = 77.3% [72.3%, 81.7%] | 192/300 = 64.0% [58.4%, 69.2%] | 90/300 = 30.0% [25.1%, 35.4%] | 136/300 = 45.3% [39.8%, 51.0%] | 3/300 = 1.0% [0.3%, 2.9%] |

### nfcorpus / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| sufficiency P2 (log-odds) (calibrated, threshold -20.6079) | 298/323 = 92.3% [88.8%, 94.7%] | 0.3275 | -0.0060 [-0.0120, -0.0014] | 260/300 = 86.7% [82.4%, 90.1%] | 235/300 = 78.3% [73.3%, 82.6%] | 240/300 = 80.0% [75.1%, 84.1%] | 215/300 = 71.7% [66.3%, 76.5%] | 276/300 = 92.0% [88.4%, 94.6%] | 78/323 = 24.1% [19.8%, 29.1%] |
| DocMind f* Hit@10 rule (0.55) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3344 | +0.0008 [-0.0003, +0.0024] | 153/300 = 51.0% [45.4%, 56.6%] | 82/300 = 27.3% [22.6%, 32.6%] | 52/300 = 17.3% [13.5%, 22.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 99/300 = 33.0% [27.9%, 38.5%] | 14/323 = 4.3% [2.6%, 7.1%] |
| Max-sim calibrated, grid (0.55) | 303/323 = 93.8% [90.6%, 96.0%] | 0.3276 | -0.0059 [-0.0141, -0.0009] | 206/300 = 68.7% [63.2%, 73.7%] | 164/300 = 54.7% [49.0%, 60.2%] | 93/300 = 31.0% [26.0%, 36.4%] | 1/300 = 0.3% [0.1%, 1.9%] | 125/300 = 41.7% [36.2%, 47.3%] | 24/323 = 7.4% [5.0%, 10.8%] |

### scidocs / nomic

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| sufficiency P2 (log-odds) (calibrated, threshold -21.7707) | 884/900 = 98.2% [97.1%, 98.9%] | 0.1890 | -0.0012 [-0.0028, -0.0001] | 107/300 = 35.7% [30.5%, 41.2%] | 116/300 = 38.7% [33.3%, 44.3%] | 163/300 = 54.3% [48.7%, 59.9%] | 153/300 = 51.0% [45.4%, 56.6%] | 73/300 = 24.3% [19.8%, 29.5%] | 27/900 = 3.0% [2.1%, 4.3%] |
| DocMind f* Hit@10 rule (0.65) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1869 | -0.0033 [-0.0057, -0.0012] | 106/300 = 35.3% [30.1%, 40.9%] | 58/300 = 19.3% [15.3%, 24.2%] | 88/300 = 29.3% [24.5%, 34.7%] | 43/300 = 14.3% [10.8%, 18.8%] | 56/300 = 18.7% [14.7%, 23.5%] | 5/900 = 0.6% [0.2%, 1.3%] |
| Max-sim calibrated, grid (0.65) | 885/900 = 98.3% [97.3%, 99.0%] | 0.1881 | -0.0022 [-0.0043, -0.0004] | 256/300 = 85.3% [80.9%, 88.9%] | 235/300 = 78.3% [73.3%, 82.6%] | 245/300 = 81.7% [76.9%, 85.6%] | 88/300 = 29.3% [24.5%, 34.7%] | 196/300 = 65.3% [59.8%, 70.5%] | 18/900 = 2.0% [1.3%, 3.1%] |

### C. Matched retention (descriptive; thresholds of the score gates set on the evaluation queries)

The sufficiency P2 (log-odds) and max-similarity thresholds are the highest observed evaluation-query values retaining at least as many answerable evaluation queries as DocMind keeps at its calibrated floor f* (Hit@10 rule) and at the default floor 0.50; DocMind rows are the actual floor lists.

#### Target: retention of DocMind f* (Hit@10 rule)

### scifact / nomic (retention target 299 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.60 | 299/300 = 99.7% [98.1%, 99.9%] | 0.7135 | -0.0070 [-0.0167, +0.0000] | 180/300 = 60.0% [54.4%, 65.4%] | 108/300 = 36.0% [30.8%, 41.6%] | 114/300 = 38.0% [32.7%, 43.6%] | 44/300 = 14.7% [11.1%, 19.1%] | 96/300 = 32.0% [27.0%, 37.5%] | 2/300 = 0.7% [0.2%, 2.4%] |
| Max-sim matched (0.5979) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7184 | -0.0021 [-0.0063, +0.0000] | 268/300 = 89.3% [85.3%, 92.3%] | 228/300 = 76.0% [70.9%, 80.5%] | 188/300 = 62.7% [57.1%, 67.9%] | 88/300 = 29.3% [24.5%, 34.7%] | 131/300 = 43.7% [38.2%, 49.3%] | 1/300 = 0.3% [0.1%, 1.9%] |
| sufficiency P2 (log-odds) matched (-23.6103) | 299/300 = 99.7% [98.1%, 99.9%] | 0.7172 | -0.0033 [-0.0100, +0.0000] | 168/300 = 56.0% [50.3%, 61.5%] | 119/300 = 39.7% [34.3%, 45.3%] | 102/300 = 34.0% [28.9%, 39.5%] | 17/300 = 5.7% [3.6%, 8.9%] | 138/300 = 46.0% [40.4%, 51.7%] | 6/300 = 2.0% [0.9%, 4.3%] |

### nfcorpus / nomic (retention target 315 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.55 | 315/323 = 97.5% [95.2%, 98.7%] | 0.3344 | +0.0008 [-0.0003, +0.0024] | 153/300 = 51.0% [45.4%, 56.6%] | 82/300 = 27.3% [22.6%, 32.6%] | 52/300 = 17.3% [13.5%, 22.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 99/300 = 33.0% [27.9%, 38.5%] | 14/323 = 4.3% [2.6%, 7.1%] |
| Max-sim matched (0.5013) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3316 | -0.0019 [-0.0048, +0.0000] | 45/300 = 15.0% [11.4%, 19.5%] | 45/300 = 15.0% [11.4%, 19.5%] | 10/300 = 3.3% [1.8%, 6.0%] | 0/300 = 0.0% [0.0%, 1.3%] | 15/300 = 5.0% [3.1%, 8.1%] | 8/323 = 2.5% [1.3%, 4.8%] |
| sufficiency P2 (log-odds) matched (-23.0437) | 315/323 = 97.5% [95.2%, 98.7%] | 0.3331 | -0.0004 [-0.0012, +0.0000] | 206/300 = 68.7% [63.2%, 73.7%] | 160/300 = 53.3% [47.7%, 58.9%] | 159/300 = 53.0% [47.3%, 58.6%] | 124/300 = 41.3% [35.9%, 47.0%] | 237/300 = 79.0% [74.0%, 83.2%] | 37/323 = 11.5% [8.4%, 15.4%] |

### scidocs / nomic (retention target 896 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.65 | 896/900 = 99.6% [98.9%, 99.8%] | 0.1869 | -0.0033 [-0.0057, -0.0012] | 106/300 = 35.3% [30.1%, 40.9%] | 58/300 = 19.3% [15.3%, 24.2%] | 88/300 = 29.3% [24.5%, 34.7%] | 43/300 = 14.3% [10.8%, 18.8%] | 56/300 = 18.7% [14.7%, 23.5%] | 5/900 = 0.6% [0.2%, 1.3%] |
| Max-sim matched (0.6140) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1897 | -0.0005 [-0.0015, +0.0000] | 185/300 = 61.7% [56.1%, 67.0%] | 155/300 = 51.7% [46.0%, 57.3%] | 161/300 = 53.7% [48.0%, 59.2%] | 18/300 = 6.0% [3.8%, 9.3%] | 126/300 = 42.0% [36.6%, 47.7%] | 4/900 = 0.4% [0.2%, 1.1%] |
| sufficiency P2 (log-odds) matched (-23.5413) | 896/900 = 99.6% [98.9%, 99.8%] | 0.1898 | -0.0004 [-0.0012, +0.0000] | 43/300 = 14.3% [10.8%, 18.8%] | 41/300 = 13.7% [10.2%, 18.0%] | 63/300 = 21.0% [16.8%, 26.0%] | 53/300 = 17.7% [13.8%, 22.4%] | 24/300 = 8.0% [5.4%, 11.6%] | 4/900 = 0.4% [0.2%, 1.1%] |

#### Target: retention of DocMind default floor 0.50

### scifact / nomic (retention target 300 of 300)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (nfcorpus queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 300/300 = 100.0% [98.7%, 100.0%] | 0.7183 | -0.0022 [-0.0058, +0.0001] | 13/300 = 4.3% [2.5%, 7.3%] | 11/300 = 3.7% [2.1%, 6.4%] | 2/300 = 0.7% [0.2%, 2.4%] | 7/300 = 2.3% [1.1%, 4.7%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] |
| Max-sim matched (0.5860) | 300/300 = 100.0% [98.7%, 100.0%] | 0.7206 | +0.0000 [+0.0000, +0.0000] | 251/300 = 83.7% [79.1%, 87.4%] | 208/300 = 69.3% [63.9%, 74.3%] | 159/300 = 53.0% [47.3%, 58.6%] | 76/300 = 25.3% [20.7%, 30.5%] | 94/300 = 31.3% [26.3%, 36.8%] | 1/300 = 0.3% [0.1%, 1.9%] |
| sufficiency P2 (log-odds) matched (-23.6561) | 300/300 = 100.0% [98.7%, 100.0%] | 0.7206 | +0.0000 [+0.0000, +0.0000] | 166/300 = 55.3% [49.7%, 60.9%] | 119/300 = 39.7% [34.3%, 45.3%] | 100/300 = 33.3% [28.2%, 38.8%] | 16/300 = 5.3% [3.3%, 8.5%] | 138/300 = 46.0% [40.4%, 51.7%] | 6/300 = 2.0% [0.9%, 4.3%] |

### nfcorpus / nomic (retention target 320 of 323)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (scidocs queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 320/323 = 99.1% [97.3%, 99.7%] | 0.3333 | -0.0003 [-0.0008, +0.0000] | 32/300 = 10.7% [7.7%, 14.7%] | 22/300 = 7.3% [4.9%, 10.9%] | 5/300 = 1.7% [0.7%, 3.8%] | 0/300 = 0.0% [0.0%, 1.3%] | 12/300 = 4.0% [2.3%, 6.9%] | 4/323 = 1.2% [0.5%, 3.1%] |
| Max-sim matched (0.4813) | 320/323 = 99.1% [97.3%, 99.7%] | 0.3326 | -0.0009 [-0.0028, +0.0000] | 16/300 = 5.3% [3.3%, 8.5%] | 15/300 = 5.0% [3.1%, 8.1%] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 7/300 = 2.3% [1.1%, 4.7%] | 3/323 = 0.9% [0.3%, 2.7%] |
| sufficiency P2 (log-odds) matched (-23.8876) | 320/323 = 99.1% [97.3%, 99.7%] | 0.3335 | +0.0000 [+0.0000, +0.0000] | 163/300 = 54.3% [48.7%, 59.9%] | 120/300 = 40.0% [34.6%, 45.6%] | 109/300 = 36.3% [31.1%, 41.9%] | 66/300 = 22.0% [17.7%, 27.0%] | 210/300 = 70.0% [64.6%, 74.9%] | 21/323 = 6.5% [4.3%, 9.7%] |

### scidocs / nomic (retention target 900 of 900)

| Gate | Answerable kept | nDCG@10 gated | nDCG@10 Δ vs ungated RRF [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain (scifact queries) rejected | Near-domain (nfcorpus queries) rejected | Near-topic rejected |
|---|---|---|---|---|---|---|---|---|---|
| DocMind floor 0.50 | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 1/300 = 0.3% [0.1%, 1.9%] | 0/300 = 0.0% [0.0%, 1.3%] | 6/300 = 2.0% [0.9%, 4.3%] | 0/900 = 0.0% [0.0%, 0.4%] |
| Max-sim matched (0.5612) | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 45/300 = 15.0% [11.4%, 19.5%] | 42/300 = 14.0% [10.5%, 18.4%] | 27/300 = 9.0% [6.3%, 12.8%] | 0/300 = 0.0% [0.0%, 1.3%] | 40/300 = 13.3% [9.9%, 17.6%] | 0/900 = 0.0% [0.0%, 0.4%] |
| sufficiency P2 (log-odds) matched (-27.6310) | 900/900 = 100.0% [99.6%, 100.0%] | 0.1902 | +0.0000 [+0.0000, +0.0000] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/300 = 0.0% [0.0%, 1.3%] | 0/900 = 0.0% [0.0%, 0.4%] |

### D. Complement check: max similarity, sufficiency and their rank average

AUROC of the answerable evaluation queries (positive) against the hardest negatives; 'rank average' = mean of the two scores' pooled ranks, then AUROC (no fitting, no threshold). Near-topic uses the same queries on both sides.

| Collection | Negative group | Negatives | AUROC max dense similarity | AUROC sufficiency | AUROC rank average |
|---|---|---|---|---|---|
| scifact | Near-topic (relevant documents removed) | 300 | 0.693 | 0.722 | 0.740 |
| scifact | Near-domain (nfcorpus queries) | 300 | 0.935 | 0.624 | 0.828 |
| scifact | Near-domain (scidocs queries) | 300 | 0.976 | 0.934 | 0.978 |
| nfcorpus | Near-topic (relevant documents removed) | 323 | 0.607 | 0.672 | 0.664 |
| nfcorpus | Near-domain (scifact queries) | 300 | 0.533 | 0.925 | 0.778 |
| nfcorpus | Near-domain (scidocs queries) | 300 | 0.896 | 0.975 | 0.964 |
| scidocs | Near-topic (relevant documents removed) | 900 | 0.548 | 0.539 | 0.552 |
| scidocs | Near-domain (scifact queries) | 300 | 0.899 | 0.908 | 0.935 |
| scidocs | Near-domain (nfcorpus queries) | 300 | 0.955 | 0.663 | 0.850 |

## 2. Prompt 1 vs prompt 2 side by side (descriptive), held-out calibrated thresholds

Near-domain order: SciFact -> NFCorpus, SciDocs; NFCorpus -> SciFact, SciDocs; SciDocs -> SciFact, NFCorpus (as in the round-5 tables).

| Collection | Prompt | Threshold | Kept | Δ nDCG@10 [CI] | FiQA rejected | Quora rejected | SQuAD rejected | Near-domain A rejected | Near-domain B rejected | Near-topic rejected | AUROC vs FiQA | AUROC vs near-topic | Median p_yes (test) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scifact | P1 | -27.6310 | 300/300 (100.0%) | +0.0000 [+0.0000, +0.0000] | 0/300 (0.0%) | 0/300 (0.0%) | 0/300 (0.0%) | 0/300 (0.0%) | 0/300 (0.0%) | 0/300 (0.0%) | 0.968 | 0.731 | 7.44e-06 |
| scifact | P2 | -23.4408 | 298/300 (99.3%) | -0.0033 [-0.0100, +0.0000] | 178/300 (59.3%) | 131/300 (43.7%) | 115/300 (38.3%) | 19/300 (6.3%) | 152/300 (50.7%) | 10/300 (3.3%) | 0.949 | 0.722 | 6.71e-05 |
| nfcorpus | P1 | -20.2262 | 283/323 (87.6%) | -0.0116 [-0.0192, -0.0051] | 276/300 (92.0%) | 268/300 (89.3%) | 271/300 (90.3%) | 251/300 (83.7%) | 288/300 (96.0%) | 109/323 (33.7%) | 0.968 | 0.677 | 0.973 |
| nfcorpus | P2 | -20.6079 | 298/323 (92.3%) | -0.0060 [-0.0120, -0.0014] | 260/300 (86.7%) | 235/300 (78.3%) | 240/300 (80.0%) | 215/300 (71.7%) | 276/300 (92.0%) | 78/323 (24.1%) | 0.966 | 0.672 | 1 |
| scidocs | P1 | -22.8991 | 879/900 (97.7%) | -0.0023 [-0.0045, -0.0005] | 170/300 (56.7%) | 175/300 (58.3%) | 225/300 (75.0%) | 204/300 (68.0%) | 116/300 (38.7%) | 33/900 (3.7%) | 0.898 | 0.541 | 3.62e-05 |
| scidocs | P2 | -21.7707 | 884/900 (98.2%) | -0.0012 [-0.0028, -0.0001] | 107/300 (35.7%) | 116/300 (38.7%) | 163/300 (54.3%) | 153/300 (51.0%) | 73/300 (24.3%) | 27/900 (3.0%) | 0.840 | 0.539 | 8.69e-05 |

Reproduction check (asserted): the prompt-1 kept and near-topic counts recomputed here equal `round5/out/sufficiency_gate.md` section B for scifact, nfcorpus, scidocs.

Saturation: SciFact prompt 1 gave a median test p_yes of 7.44e-06 (threshold at the clip floor, nothing rejected); the P2 median above shows whether prompt 2 removes that saturation.

## 3. Pre-registered rule: X = maximum near-topic rejection over all gates (Lesson 4)

Rule fixed before the round-7 runs: Lesson 4 / conclusion keep "no gate rejected more than X% of on-topic queries without evidence" with X = the maximum over all gates; if any gate rejects a **majority** of near-topic queries while keeping **at least 90%** of the answerable queries on a collection, Lesson 4 / conclusion change to say so. Rows are every gate row with an 'Answerable kept' and a 'Near-topic rejected' column in the committed outputs (section B = thresholds from the 100 calibration queries, held-out; section C and `gates_symmetric.md` sections 3-5 = thresholds set on the evaluation queries, descriptive), plus the new E6 and FiQA rows. `gates_symmetric.md` has no retention column in the near-topic tables (kept = n/a); the classifier cannot score near-topic (n/a).

| Group of gates | Rows with a near-topic rate | Max near-topic rejection | Answerable kept in that row | Source | Row |
|---|---|---|---|---|---|
| all earlier gates (rounds 5-6) | 402 | 109/323 (33.7%) | 283/323 (87.6%) | round5/out/sufficiency_gate.md | nfcorpus / nomic: sufficiency (log-odds) (calibrated, threshold -20.2262) |
| E6 (qwen2.5:7b prompt 2) sections | 27 | 78/323 (24.1%) | 298/323 (92.3%) | round7/out/e6_prompt2.md | nfcorpus / nomic: sufficiency P2 (log-odds) (calibrated, threshold -20.6079) |
| FiQA rows (E5) | 37 | 62/648 (9.6%) | 619/648 (95.5%) | round7/out/e5_fiqa.md | fiqa / nomic: sufficiency (log-odds) (calibrated, threshold -18.1494) |

**X (all gates, all rows) = 109/323 (33.7%)**, from round5/out/sufficiency_gate.md, nfcorpus / nomic: sufficiency (log-odds) (calibrated, threshold -20.2262) (answerable kept 283/323 (87.6%)).

Held-out calibrated rows only: X = 109/323 (33.7%), from round5/out/sufficiency_gate.md, nfcorpus / nomic: sufficiency (log-odds) (calibrated, threshold -20.2262).

Ten highest near-topic rejection rates over all rows:

| Near-topic rejected | Answerable kept | Source | Section | Run | Gate |
|---|---|---|---|---|---|
| 109/323 (33.7%) | 283/323 (87.6%) | round5/out/sufficiency_gate.md | B. Held-out calibrated operating point (threshold from the 1 | nfcorpus / nomic | sufficiency (log-odds) (calibrated, threshold -20.2262) |
| 90/323 (27.9%) | 281/323 (87.0%) | round6/out/sufficiency_gate-llama3.1-8b.md | B. Held-out calibrated operating point (threshold from the 1 | nfcorpus / nomic | sufficiency (log-odds) (calibrated, threshold -4.4114) |
| 78/323 (24.1%) | 298/323 (92.3%) | round7/out/e6_prompt2.md | 1. Prompt P2: the round-5 sufficiency analysis | nfcorpus / nomic | sufficiency P2 (log-odds) (calibrated, threshold -20.6079) |
| 68/300 (22.7%) | n/a | round5/out/gates_symmetric.md | 4. Matched retention, both on the grid (descriptive; thresho | scifact / minilm | DocMind floor (retention of 0.70) |
| 68/300 (22.7%) | n/a | round5/out/gates_symmetric.md | 5. Matched retention, both continuous (descriptive; threshol | scifact / minilm | DocMind floor (retention of 0.70) |
| 65/300 (21.7%) | n/a | round5/out/gates_symmetric.md | 5. Matched retention, both continuous (descriptive; threshol | scifact / minilm | DocMind floor (retention of 0.65) |
| 64/300 (21.3%) | n/a | round5/out/gates_symmetric.md | 4. Matched retention, both on the grid (descriptive; thresho | scifact / minilm | DocMind floor (retention of 0.65) |
| 65/323 (20.1%) | 294/323 (91.0%) | round5/out/cross_encoder_gate.md | B. Held-out calibrated operating point (threshold from the 1 | nfcorpus / nomic | cross-encoder (calibrated, threshold -5.8234) |
| 63/323 (19.5%) | 298/323 (92.3%) | round5/out/cross_encoder_gate.md | C. Matched retention (descriptive; thresholds of the score g | nfcorpus / minilm | cross-encoder matched (-6.4488) |
| 62/323 (19.2%) | 298/323 (92.3%) | round5/out/cross_encoder_gate.md | B. Held-out calibrated operating point (threshold from the 1 | nfcorpus / minilm | cross-encoder (calibrated, threshold -6.5201) |

Rows rejecting a majority (> 50%) of near-topic queries: 0; of these, rows keeping at least 90% of the answerable queries: 0.

**Pre-registered Lesson-4 rule (a gate rejecting a majority of near-topic queries while keeping >= 90% of answerable ones): NOT fired.** The paper wording "no gate rejected more than X% of on-topic queries without evidence" stays, with X = 109/323 (33.7%).
