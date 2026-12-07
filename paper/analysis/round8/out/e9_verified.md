# E9: near-topic queries checked as unanswerable by two LLM judges; X recomputed (round eight)

Produced by `paper/analysis/round8/e9_verified.py`. Every number below is computed by that script from saved results.

Rerun from the repository root (Git Bash):

```
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round8/e9_verified.py
```

Input files:
- `paper/results/round8/judge-scifact-qwen3-8b.jsonl`
- `paper/results/round8/judge-scifact-qwen3-8b.done.json`
- `paper/results/round8/judge-scifact-gemma3-4b.jsonl`
- `paper/results/round8/judge-scifact-gemma3-4b.done.json`
- `paper/results/round8/judge-nfcorpus-qwen3-8b.jsonl`
- `paper/results/round8/judge-nfcorpus-qwen3-8b.done.json`
- `paper/results/round8/judge-nfcorpus-gemma3-4b.jsonl`
- `paper/results/round8/judge-nfcorpus-gemma3-4b.done.json`
- `paper/results/round8/judge-scidocs-qwen3-8b.jsonl`
- `paper/results/round8/judge-scidocs-qwen3-8b.done.json`
- `paper/results/round8/judge-scidocs-gemma3-4b.jsonl`
- `paper/results/round8/judge-scidocs-gemma3-4b.done.json`
- `paper/results/round8/judge-fiqa-qwen3-8b.jsonl`
- `paper/results/round8/judge-fiqa-qwen3-8b.done.json`
- `paper/results/round8/judge-fiqa-gemma3-4b.jsonl`
- `paper/results/round8/judge-fiqa-gemma3-4b.done.json`


Pre-registered (R8 pre-registration, E9; `.claude/plans/claims.md`). **Judges** (LLM judges used nowhere else in the paper): qwen3:8b (thinking off) and gemma3:4b, temperature 0, one call per query, one-word answer, `think: false` for qwen3. **Passages**: the top 5 documents of the query's near-topic list (nomic `refill_hybrid_no_floor`, judged documents removed), 300 words each, in the fixed prompt (identical in all 8 `.meta.json` files, asserted). **Verified unanswerable** = both judges answer No (an unparsed reply is not a No). **Validation**: the same judges on 100 answerable test queries per collection (`beir.sample(seed 13)`) shown their top 5 documents with the judged documents present; their Yes rates show whether they recognise an answer. **X**: every held-out calibrated gate's near-topic rejection (all rounds) is recomputed on the verified subset per collection; if any held-out calibrated gate rejects a majority of verified near-topic queries while keeping >= 90% of the answerable queries, Lesson 4 / the conclusion change to say so. Agreement between the judges is descriptive (counts and Cohen's kappa). All labels are produced by the two LLM judges; no person labelled or checked any query.

## Readings

1. **Gate set**: "every gate's near-topic rejection (all rounds, held-out calibrated rows)" = every gate whose threshold is set on the 100 calibration queries by the 98% Hit@10 rule and for which a per-query near-topic decision exists: DocMind floor f* (grid, continuous), max-similarity (grid, continuous), cross-encoder gate, LLM sufficiency (qwen2.5:7b prompt 1, llama3.1:8b prompt 1, qwen2.5:7b prompt 2; nomic, as run; FiQA qwen2.5:7b prompt 1), both embedders where the gate exists, plus the E8 stock-LlamaIndex cutoffs (grid, continuous) and the E10 FiQA cross-encoder gate when finished. The classifier cannot score near-topic queries. Matched-retention rows (thresholds set on evaluation queries, descriptive) are not recomputed; in round 7 none exceeded the held-out maximum.
2. **Judged lists are nomic's**: the judges saw the nomic near-topic lists; the same query ids are used as the near-topic set for the minilm and stock gates (their own retrieval decides whether they reject).
3. **X** is reported as the maximum verified near-topic rejection share over the gate set, per collection and overall, next to the same maximum over the unverified set (reproduction of the round-7 X = 109/323 for the held-out rows).
4. **Answerable kept** is each gate's kept share over all evaluation queries of the collection (unchanged by verification).

## 1. Judge answers on the near-topic queries

| Collection | Near-topic queries | qwen3:8b Yes/No/unparsed | gemma3:4b Yes/No/unparsed | Verified unanswerable (both No) | Both Yes | Only qwen3 Yes | Only gemma3 Yes | Judges agree (both parsed) | Cohen's kappa (descriptive) | Truncated prompts (qwen3 / gemma3) |
|---|---|---|---|---|---|---|---|---|---|---|
| scifact | 300 | 40/260/0 | 155/145/0 | 145 (48.3%) | 40 | 0 | 115 | 185/300 (61.7%) | 0.252 | 0/0 |
| nfcorpus | 323 | 128/185/10 | 223/90/10 | 90 (27.9%) | 128 | 0 | 95 | 218/313 (69.6%) | 0.437 | 0/0 |
| scidocs | 900 | 181/719/0 | 654/246/0 | 244 (27.1%) | 179 | 2 | 475 | 423/900 (47.0%) | 0.166 | 0/0 |
| fiqa | 648 | 340/308/0 | 583/65/0 | 58 (9.0%) | 333 | 7 | 250 | 391/648 (60.3%) | 0.174 | 0/0 |

### Validation on 100 answerable test queries per collection (judged documents present)

Share of the 100 answerable queries each judge answers Yes (the passages contain the answer, since the judged documents are in the top 5 when retrieved; a Yes rate below 100% reflects retrieval misses, an answer spread over passages and judge strictness).

| Collection | Queries | qwen3:8b Yes | gemma3:4b Yes | Both Yes | Either Yes | Unparsed replies (both judges) |
|---|---|---|---|---|---|---|
| scifact | 100 | 38/100 | 82/100 | 38/100 | 82/100 | 0 |
| nfcorpus | 100 | 62/100 | 81/100 | 61/100 | 82/100 | 0 |
| scidocs | 100 | 24/100 | 70/100 | 24/100 | 70/100 | 0 |
| fiqa | 100 | 59/100 | 90/100 | 59/100 | 90/100 | 0 |

## 2. X recomputed on the verified subset (held-out calibrated gates)

Gate rows: 66 (collection x embedder x gate). Reproduction check against the round-5/6/7 committed outputs: 47 of 50 rounds-5-7 rows have a near-topic count (k/n) that appears in the committed tables for the same run (the others are gates not tabulated there, e.g. the continuous variants, listed below).

Not found in the committed tables (computed here, not cross-checked): fiqa / nomic: cross-encoder gate (threshold -3.4650) (41/648); fiqa / minilm: DocMind floor continuous (0.575) (6/648); fiqa / minilm: cross-encoder gate (threshold -2.5829) (62/648)

### scifact: 145 verified of 300 near-topic queries

| Run | Source | Gate | Answerable kept | Near-topic rejected (all queries) | Near-topic rejected (verified subset) | Majority at >= 90% kept |
|---|---|---|---|---|---|---|
| scifact / nomic | round5/6/7 sufficiency | sufficiency llama3.1:8b prompt 1 (threshold -7.8563) | 292/300 (97.3%) | 37/300 (12.3%) | 34/145 (23.4%) |  |
| scifact / minilm | round8 stock LlamaIndex (E8) | stock cutoff continuous (0.4356) | 277/300 (92.3%) | 36/300 (12.0%) | 27/145 (18.6%) |  |
| scifact / minilm | round5/8 cross-encoder | cross-encoder gate (threshold -4.4232) | 287/300 (95.7%) | 23/300 (7.7%) | 20/145 (13.8%) |  |
| scifact / nomic | round8 stock LlamaIndex (E8) | stock cutoff continuous (0.6398) | 285/300 (95.0%) | 25/300 (8.3%) | 17/145 (11.7%) |  |
| scifact / minilm | round8 stock LlamaIndex (E8) | stock cutoff grid (0.4000) | 287/300 (95.7%) | 22/300 (7.3%) | 16/145 (11.0%) |  |
| scifact / nomic | round5/7 max-sim | max-sim calibrated continuous (0.645) | 285/300 (95.0%) | 21/300 (7.0%) | 15/145 (10.3%) |  |
| scifact / minilm | round5/7 max-sim | max-sim calibrated continuous (0.4238) | 289/300 (96.3%) | 20/300 (6.7%) | 15/145 (10.3%) |  |
| scifact / nomic | round5/8 cross-encoder | cross-encoder gate (threshold -5.7046) | 294/300 (98.0%) | 12/300 (4.0%) | 11/145 (7.6%) |  |
| scifact / minilm | round5/7 DocMind | DocMind floor continuous (0.425) | 296/300 (98.7%) | 11/300 (3.7%) | 10/145 (6.9%) |  |
| scifact / minilm | round5/7 max-sim | max-sim calibrated grid (0.40) | 295/300 (98.3%) | 13/300 (4.3%) | 10/145 (6.9%) |  |
| scifact / nomic | round5/6/7 sufficiency | sufficiency qwen2.5:7b prompt 2 (threshold -23.4408) | 298/300 (99.3%) | 10/300 (3.3%) | 8/145 (5.5%) |  |
| scifact / minilm | round5/7 DocMind | DocMind floor f* (0.40), grid rule | 299/300 (99.7%) | 7/300 (2.3%) | 7/145 (4.8%) |  |
| scifact / nomic | round5/7 DocMind | DocMind floor continuous (0.625) | 299/300 (99.7%) | 3/300 (1.0%) | 3/145 (2.1%) |  |
| scifact / nomic | round8 stock LlamaIndex (E8) | stock cutoff grid (0.6000) | 297/300 (99.0%) | 5/300 (1.7%) | 3/145 (2.1%) |  |
| scifact / nomic | round5/7 DocMind | DocMind floor f* (0.60), grid rule | 299/300 (99.7%) | 2/300 (0.7%) | 2/145 (1.4%) |  |
| scifact / nomic | round5/7 max-sim | max-sim calibrated grid (0.60) | 298/300 (99.3%) | 3/300 (1.0%) | 2/145 (1.4%) |  |
| scifact / nomic | round5/6/7 sufficiency | sufficiency qwen2.5:7b prompt 1 (threshold -27.6310) | 300/300 (100.0%) | 0/300 (0.0%) | 0/145 (0.0%) |  |

### nfcorpus: 90 verified of 323 near-topic queries

| Run | Source | Gate | Answerable kept | Near-topic rejected (all queries) | Near-topic rejected (verified subset) | Majority at >= 90% kept |
|---|---|---|---|---|---|---|
| nfcorpus / nomic | round5/6/7 sufficiency | sufficiency qwen2.5:7b prompt 1 (threshold -20.2262) | 283/323 (87.6%) | 109/323 (33.7%) | 70/90 (77.8%) | majority, kept < 90% |
| nfcorpus / nomic | round5/6/7 sufficiency | sufficiency llama3.1:8b prompt 1 (threshold -4.4114) | 281/323 (87.0%) | 90/323 (27.9%) | 59/90 (65.6%) | majority, kept < 90% |
| nfcorpus / nomic | round5/6/7 sufficiency | sufficiency qwen2.5:7b prompt 2 (threshold -20.6079) | 298/323 (92.3%) | 78/323 (24.1%) | 51/90 (56.7%) | FIRES |
| nfcorpus / nomic | round5/8 cross-encoder | cross-encoder gate (threshold -5.8234) | 294/323 (91.0%) | 65/323 (20.1%) | 40/90 (44.4%) |  |
| nfcorpus / minilm | round5/8 cross-encoder | cross-encoder gate (threshold -6.5201) | 298/323 (92.3%) | 62/323 (19.2%) | 37/90 (41.1%) |  |
| nfcorpus / nomic | round5/7 DocMind | DocMind floor continuous (0.5914) | 306/323 (94.7%) | 34/323 (10.5%) | 30/90 (33.3%) |  |
| nfcorpus / nomic | round8 stock LlamaIndex (E8) | stock cutoff continuous (0.5620) | 283/323 (87.6%) | 59/323 (18.3%) | 30/90 (33.3%) |  |
| nfcorpus / minilm | round5/7 DocMind | DocMind floor continuous (0.375) | 308/323 (95.4%) | 32/323 (9.9%) | 29/90 (32.2%) |  |
| nfcorpus / nomic | round5/7 max-sim | max-sim calibrated continuous (0.5696) | 289/323 (89.5%) | 46/323 (14.2%) | 28/90 (31.1%) |  |
| nfcorpus / minilm | round8 stock LlamaIndex (E8) | stock cutoff continuous (0.2807) | 290/323 (89.8%) | 45/323 (13.9%) | 26/90 (28.9%) |  |
| nfcorpus / minilm | round5/7 DocMind | DocMind floor f* (0.35), grid rule | 310/323 (96.0%) | 27/323 (8.4%) | 25/90 (27.8%) |  |
| nfcorpus / nomic | round8 stock LlamaIndex (E8) | stock cutoff grid (0.5500) | 288/323 (89.2%) | 47/323 (14.6%) | 25/90 (27.8%) |  |
| nfcorpus / nomic | round5/7 DocMind | DocMind floor f* (0.55), grid rule | 315/323 (97.5%) | 14/323 (4.3%) | 14/90 (15.6%) |  |
| nfcorpus / nomic | round5/7 max-sim | max-sim calibrated grid (0.55) | 303/323 (93.8%) | 24/323 (7.4%) | 14/90 (15.6%) |  |
| nfcorpus / minilm | round5/7 max-sim | max-sim calibrated grid (none) | 323/323 (100.0%) | 0/323 (0.0%) | 0/90 (0.0%) |  |
| nfcorpus / minilm | round5/7 max-sim | max-sim calibrated continuous (none) | 323/323 (100.0%) | 0/323 (0.0%) | 0/90 (0.0%) |  |
| nfcorpus / minilm | round8 stock LlamaIndex (E8) | stock cutoff grid (off) | 323/323 (100.0%) | 0/323 (0.0%) | 0/90 (0.0%) |  |

### scidocs: 244 verified of 900 near-topic queries

| Run | Source | Gate | Answerable kept | Near-topic rejected (all queries) | Near-topic rejected (verified subset) | Majority at >= 90% kept |
|---|---|---|---|---|---|---|
| scidocs / nomic | round5/8 cross-encoder | cross-encoder gate (threshold -1.2376) | 806/900 (89.6%) | 126/900 (14.0%) | 63/244 (25.8%) |  |
| scidocs / nomic | round5/7 max-sim | max-sim calibrated continuous (0.6902) | 817/900 (90.8%) | 110/900 (12.2%) | 50/244 (20.5%) |  |
| scidocs / minilm | round5/7 max-sim | max-sim calibrated continuous (0.5131) | 841/900 (93.4%) | 74/900 (8.2%) | 37/244 (15.2%) |  |
| scidocs / minilm | round5/7 max-sim | max-sim calibrated grid (0.50) | 854/900 (94.9%) | 57/900 (6.3%) | 32/244 (13.1%) |  |
| scidocs / nomic | round8 stock LlamaIndex (E8) | stock cutoff continuous (0.6700) | 856/900 (95.1%) | 66/900 (7.3%) | 31/244 (12.7%) |  |
| scidocs / nomic | round5/6/7 sufficiency | sufficiency qwen2.5:7b prompt 1 (threshold -22.8991) | 879/900 (97.7%) | 33/900 (3.7%) | 28/244 (11.5%) |  |
| scidocs / nomic | round5/6/7 sufficiency | sufficiency qwen2.5:7b prompt 2 (threshold -21.7707) | 884/900 (98.2%) | 27/900 (3.0%) | 23/244 (9.4%) |  |
| scidocs / minilm | round5/8 cross-encoder | cross-encoder gate (threshold -3.8542) | 873/900 (97.0%) | 40/900 (4.4%) | 21/244 (8.6%) |  |
| scidocs / minilm | round8 stock LlamaIndex (E8) | stock cutoff continuous (0.4908) | 870/900 (96.7%) | 37/900 (4.1%) | 19/244 (7.8%) |  |
| scidocs / nomic | round8 stock LlamaIndex (E8) | stock cutoff grid (0.6500) | 879/900 (97.7%) | 23/900 (2.6%) | 13/244 (5.3%) |  |
| scidocs / nomic | round5/6/7 sufficiency | sufficiency llama3.1:8b prompt 1 (threshold -7.0933) | 888/900 (98.7%) | 15/900 (1.7%) | 12/244 (4.9%) |  |
| scidocs / nomic | round5/7 max-sim | max-sim calibrated grid (0.65) | 885/900 (98.3%) | 18/900 (2.0%) | 11/244 (4.5%) |  |
| scidocs / nomic | round5/7 DocMind | DocMind floor continuous (0.675) | 892/900 (99.1%) | 11/900 (1.2%) | 9/244 (3.7%) |  |
| scidocs / minilm | round8 stock LlamaIndex (E8) | stock cutoff grid (0.4500) | 888/900 (98.7%) | 17/900 (1.9%) | 9/244 (3.7%) |  |
| scidocs / nomic | round5/7 DocMind | DocMind floor f* (0.65), grid rule | 896/900 (99.6%) | 5/900 (0.6%) | 4/244 (1.6%) |  |
| scidocs / minilm | round5/7 DocMind | DocMind floor continuous (0.425) | 897/900 (99.7%) | 3/900 (0.3%) | 3/244 (1.2%) |  |
| scidocs / minilm | round5/7 DocMind | DocMind floor f* (0.40), grid rule | 898/900 (99.8%) | 2/900 (0.2%) | 2/244 (0.8%) |  |

### fiqa: 58 verified of 648 near-topic queries

| Run | Source | Gate | Answerable kept | Near-topic rejected (all queries) | Near-topic rejected (verified subset) | Majority at >= 90% kept |
|---|---|---|---|---|---|---|
| fiqa / nomic | round5/6/7 sufficiency | sufficiency qwen2.5:7b prompt 1 (threshold -18.1494) | 619/648 (95.5%) | 62/648 (9.6%) | 26/58 (44.8%) |  |
| fiqa / minilm | round5/8 cross-encoder | cross-encoder gate (threshold -2.5829) | 618/648 (95.4%) | 62/648 (9.6%) | 14/58 (24.1%) |  |
| fiqa / nomic | round8 stock LlamaIndex (E8) | stock cutoff continuous (0.6768) | 615/648 (94.9%) | 59/648 (9.1%) | 12/58 (20.7%) |  |
| fiqa / nomic | round5/8 cross-encoder | cross-encoder gate (threshold -3.4650) | 631/648 (97.4%) | 41/648 (6.3%) | 10/58 (17.2%) |  |
| fiqa / minilm | round8 stock LlamaIndex (E8) | stock cutoff continuous (0.5287) | 629/648 (97.1%) | 45/648 (6.9%) | 10/58 (17.2%) |  |
| fiqa / minilm | round5/7 DocMind | DocMind floor continuous (0.575) | 645/648 (99.5%) | 6/648 (0.9%) | 3/58 (5.2%) |  |
| fiqa / minilm | round5/7 max-sim | max-sim calibrated continuous (0.489) | 637/648 (98.3%) | 19/648 (2.9%) | 3/58 (5.2%) |  |
| fiqa / minilm | round8 stock LlamaIndex (E8) | stock cutoff grid (0.5000) | 640/648 (98.8%) | 20/648 (3.1%) | 3/58 (5.2%) |  |
| fiqa / nomic | round5/7 DocMind | DocMind floor f* (0.70), grid rule | 644/648 (99.4%) | 5/648 (0.8%) | 2/58 (3.4%) |  |
| fiqa / nomic | round5/7 DocMind | DocMind floor continuous (0.70) | 644/648 (99.4%) | 5/648 (0.8%) | 2/58 (3.4%) |  |
| fiqa / nomic | round5/7 max-sim | max-sim calibrated grid (0.65) | 642/648 (99.1%) | 12/648 (1.9%) | 2/58 (3.4%) |  |
| fiqa / nomic | round5/7 max-sim | max-sim calibrated continuous (0.6565) | 641/648 (98.9%) | 17/648 (2.6%) | 2/58 (3.4%) |  |
| fiqa / minilm | round5/7 DocMind | DocMind floor f* (0.55), grid rule | 647/648 (99.8%) | 3/648 (0.5%) | 2/58 (3.4%) |  |
| fiqa / minilm | round5/7 max-sim | max-sim calibrated grid (0.45) | 646/648 (99.7%) | 5/648 (0.8%) | 2/58 (3.4%) |  |
| fiqa / nomic | round8 stock LlamaIndex (E8) | stock cutoff grid (0.6500) | 642/648 (99.1%) | 14/648 (2.2%) | 2/58 (3.4%) |  |

## 3. X and the pre-registered rule

| Collection | Max near-topic rejection, all queries | Gate | Max near-topic rejection, verified subset | Gate | Answerable kept (verified-max gate) |
|---|---|---|---|---|---|
| scifact | 37/300 (12.3%) | scifact / nomic: sufficiency llama3.1:8b prompt 1 (threshold -7.8563) | 34/145 (23.4%) | scifact / nomic: sufficiency llama3.1:8b prompt 1 (threshold -7.8563) | 292/300 (97.3%) |
| nfcorpus | 109/323 (33.7%) | nfcorpus / nomic: sufficiency qwen2.5:7b prompt 1 (threshold -20.2262) | 70/90 (77.8%) | nfcorpus / nomic: sufficiency qwen2.5:7b prompt 1 (threshold -20.2262) | 283/323 (87.6%) |
| scidocs | 126/900 (14.0%) | scidocs / nomic: cross-encoder gate (threshold -1.2376) | 63/244 (25.8%) | scidocs / nomic: cross-encoder gate (threshold -1.2376) | 806/900 (89.6%) |
| fiqa | 62/648 (9.6%) | fiqa / nomic: sufficiency qwen2.5:7b prompt 1 (threshold -18.1494) | 26/58 (44.8%) | fiqa / nomic: sufficiency qwen2.5:7b prompt 1 (threshold -18.1494) | 619/648 (95.5%) |

**X (all queries, same gate set) = 109/323 (33.7%)**, nfcorpus / nomic: sufficiency qwen2.5:7b prompt 1 (threshold -20.2262) (round-7 held-out X = 109/323 (33.7%), nfcorpus / nomic, sufficiency qwen2.5:7b prompt 1).

**X recomputed on the verified subsets = 70/90 (77.8%)** (77.8%), nfcorpus / nomic: sufficiency qwen2.5:7b prompt 1 (threshold -20.2262), answerable kept 283/323 (87.6%).

Gate rows rejecting a majority (> 50%) of the verified near-topic queries: 3; of these, rows keeping at least 90% of the answerable queries: 1.

**Pre-registered rule (a held-out calibrated gate rejecting a majority of verified near-topic queries while keeping >= 90% of answerable ones): FIRED: nfcorpus / nomic: sufficiency qwen2.5:7b prompt 2 (threshold -20.6079) (verified near-topic rejected 51/90 (56.7%), Wilson 95% [46.4%, 66.4%]; answerable kept 298/323 (92.3%)).** Lesson 4 / the conclusion change to say so.

### Descriptive sensitivity: other definitions of the verified subset (not the pre-registered one)

Gate rows rejecting a majority of the subset, and of those keeping >= 90% of answerable queries, when "verified" is defined by one judge only (a larger, less strict subset). Reported for context; the paper rule uses the pre-registered definition.

| Definition of the verified subset | Subset sizes | Gate rows with a majority rejected | Of these keeping >= 90% answerable |
|---|---|---|---|
| both judges No (pre-registered) | scifact 145, nfcorpus 90, scidocs 244, fiqa 58 | 3 | 1 |
| qwen3:8b No | scifact 260, nfcorpus 185, scidocs 719, fiqa 308 | 1 | 0 |
| gemma3:4b No | scifact 145, nfcorpus 90, scidocs 246, fiqa 65 | 3 | 1 |

## 4. Verified counts (for the paper)

| Collection | Near-topic queries | Verified unanswerable | Share |
|---|---|---|---|
| scifact | 300 | 145 | 48.3% |
| nfcorpus | 323 | 90 | 27.9% |
| scidocs | 900 | 244 | 27.1% |
| fiqa | 648 | 58 | 9.0% |
