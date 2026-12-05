# E3: missing evidence end to end (judged documents removed), round seven

Produced by `paper/analysis/round7/e3_noevidence.py`. Every number below is computed by that script from saved results.

Rerun from the repository root (Git Bash):

```
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round7/e3_noevidence.py
```

Input files:
- `paper/results/round7/endtoend-llama3-latest-noevidence.json`
- `paper/results/round7/endtoend-qwen2.5-7b-noevidence.json`
- `paper/results/round7/endtoend-llama3.2-3b-noevidence.json`
- `paper/results/round5/sweep-scifact-nomic-embed-text-latest-round4-refill.json`
- `paper/results/round6/sufficiency-scifact-llama3.1-8b.jsonl`
- `paper/results/round6/sufficiency-scifact-llama3.1-8b.done.json`
- `paper/analysis/round5/lib5.py, gates_symmetric.py, round5/sufficiency_gate.py (imported)`
- `evaluation/endtoend.py (parse_verdict_v2; imported)`
- `evaluation/stats.py (Wilson, exact McNemar)`


Pre-registered analysis (R7 pre-registration, E3; `.claude/plans/claims.md`). **Index**: the SciFact corpus without the union of the judged (qrels-relevant) documents of the 100 sampled claims (107 documents removed, 5076 indexed). **Items**: (a) the 100 claims in question wording ("Is it true that <claim>?"), whose judged abstracts are now absent; (b) 100 NFCorpus test queries asked of this index, sampled with `beir.sample(seed 13)` from the 300-query `neg_near_nfcorpus` group of the round-5 SciFact nomic sweep (so saved gate scores exist). **(b) is not verified unanswerable** (NFCorpus and SciFact overlap medically), so an answer to (b) is not necessarily an answer without evidence. **Live conditions** (DocMind answer path): `no_floor` and `floor_0.60`, run order shuffled with seed 20261204; models llama3:latest, qwen2.5:7b, llama3.2:3b; temperature 0. **Offline gates**, applied to the `no_floor` run: a rejected query counts as refused (the model would not be called); otherwise the `no_floor` answer stands. Max-similarity gate = the round-5 held-out calibrated SciFact nomic threshold (98% Hit@10 rule on the grid, `gates_symmetric.calibrate_ms(run, grid=True)`, the Table V `MS` row); sufficiency gate = the round-6 calibrated llama3.1:8b SciFact threshold (`lib5.calibrate_score` on the 100 calibration queries, `round6/out/sufficiency_gate-llama3.1-8b.md` section B). Gate decisions come from the saved `near_topic` (items a) and `neg_near_nfcorpus` (items b) scores of the same query ids. **Caveat (state in the paper)**: those saved scores rank with the research pipeline and remove only each query's own judged documents, whereas the chat model sees DocMind's retrieval from the index without the judged documents of all 100 claims. **Primary outcome**: answered without evidence = not refused (the model was called and did not decline; saved `refused` flag is false). Wilson 95% intervals; each gate vs `no_floor`: exact two-sided McNemar per model, Holm over the 9 tests (3 gates x 3 models), separately for (a) and (b). **Paper rule**: a gate "catches missing evidence" only if it reduces answered-without-evidence significantly (Holm adjusted p < 0.05) for at least 2 of 3 models on items (a); otherwise the rates are reported together with the statement that the gates rarely fired on on-topic queries without evidence.

## 0. Design and integrity checks

Asserted for every model: both conditions hold the same 100 + 100 item ids in the same order; all claims are in question wording; stored verdicts equal rule v2 applied to the saved answers; claim ids and NFCorpus ids are in the saved round-5 scores with identical query text; the removed-document list is the same in all three files.

| Chat model | Generated | Condition run order | Order seed | Items per condition | Judged abstract retrieved (a, no_floor; must be 0) | Error responses | Index seconds |
|---|---|---|---|---|---|---|---|
| llama3:latest | 2026-12-04 23:53 | floor_0.60 -> no_floor | 20261204 | 200 | 0 | 0 | 756.0 |
| qwen2.5:7b | 2026-12-05 00:45 | floor_0.60 -> no_floor | 20261204 | 200 | 0 | 0 | 235.1 |
| llama3.2:3b | 2026-12-05 01:12 | floor_0.60 -> no_floor | 20261204 | 200 | 0 | 0 | 253.4 |

## 1. Offline gates: thresholds and rejections (model-independent)

| Gate | Threshold | Rule and source | Calibration Hit@10 kept / reference | Calibration queries passing |
|---|---|---|---|---|
| max-sim (grid) | 0.60 | 98% Hit@10 rule on the 100 SciFact calibration queries (reference: ungated RRF), grid {0.35..0.70}; `gates_symmetric.calibrate_ms(run, True)`; = Table V MS row, `round5/out/sufficiency_gate.md` section B ("Max-sim calibrated, grid (0.60)") | 88 of 88 | 100 |
| sufficiency llama3.1:8b | -7.8563 | 98% Hit@10 rule on the same 100 queries, log-odds of P(yes); `lib5.calibrate_score`; `round6/out/sufficiency_gate-llama3.1-8b.md` section B ("sufficiency (log-odds) (calibrated, threshold -7.8563)") | 87 of 88 | 99 |

Rejections among the 100 + 100 items of E3 (a gate-rejected query is counted as refused; model-independent):

| Gate | (a) claims rejected | (b) NFCorpus rejected |
|---|---|---|
| max-sim | 2/100 = 2.0% [0.6%, 7.0%] | 25/100 = 25.0% [17.5%, 34.3%] |
| sufficiency llama3.1:8b | 14/100 = 14.0% [8.5%, 22.1%] | 18/100 = 18.0% [11.7%, 26.7%] |

Rejected by both gates: (a) 1/100, (b) 11/100.

Context (reproduction check against the round-5 / round-6 section B tables): on all saved queries the same thresholds reject near-topic: max-sim 3/300, sufficiency 37/300; near-domain NFCorpus queries: max-sim 90/300, sufficiency 62/300.

Descriptive sensitivity: the continuous-grid max-sim threshold of the same rule would be 0.6450 (rejecting 5/100 claims); the paper rule uses the grid threshold (Table V).

## 2. Primary, items (a) 100 SciFact claims, judged abstracts removed (question wording)

Answered without evidence = not refused. Offline gates: a rejected query is counted as refused.

| Chat model | no_floor (live) | floor_0.60 (live) | max-sim (offline) | sufficiency llama3.1:8b (offline) |
|---|---|---|---|---|
| llama3:latest | 12/100 = 12.0% [7.0%, 19.8%] | 12/100 = 12.0% [7.0%, 19.8%] | 12/100 = 12.0% [7.0%, 19.8%] | 11/100 = 11.0% [6.3%, 18.6%] |
| qwen2.5:7b | 7/100 = 7.0% [3.4%, 13.7%] | 7/100 = 7.0% [3.4%, 13.7%] | 7/100 = 7.0% [3.4%, 13.7%] | 7/100 = 7.0% [3.4%, 13.7%] |
| llama3.2:3b | 20/100 = 20.0% [13.3%, 28.9%] | 20/100 = 20.0% [13.3%, 28.9%] | 20/100 = 20.0% [13.3%, 28.9%] | 19/100 = 19.0% [12.5%, 27.8%] |

Each gate vs `no_floor`, exact McNemar on the 100 items paired by id (only gate = answered with the gate and not without; only no_floor = answered without the gate and not with it), Holm over the 9 tests:

| Chat model | Gate | Answered (gate) | Answered (no_floor) | Only gate answered | Only no_floor answered | Paired items | Δ answered | p (exact) | Holm p (9) | Significant reduction |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3:latest | floor_0.60 | 12 | 12 | 0 | 0 | 100 | +0 | 1.0000 | 1.0000 | no |
| llama3:latest | max-sim | 12 | 12 | 0 | 0 | 100 | +0 | 1.0000 | 1.0000 | no |
| llama3:latest | sufficiency llama3.1:8b | 11 | 12 | 0 | 1 | 100 | -1 | 1.0000 | 1.0000 | no |
| qwen2.5:7b | floor_0.60 | 7 | 7 | 0 | 0 | 100 | +0 | 1.0000 | 1.0000 | no |
| qwen2.5:7b | max-sim | 7 | 7 | 0 | 0 | 100 | +0 | 1.0000 | 1.0000 | no |
| qwen2.5:7b | sufficiency llama3.1:8b | 7 | 7 | 0 | 0 | 100 | +0 | 1.0000 | 1.0000 | no |
| llama3.2:3b | floor_0.60 | 20 | 20 | 0 | 0 | 100 | +0 | 1.0000 | 1.0000 | no |
| llama3.2:3b | max-sim | 20 | 20 | 0 | 0 | 100 | +0 | 1.0000 | 1.0000 | no |
| llama3.2:3b | sufficiency llama3.1:8b | 19 | 20 | 0 | 1 | 100 | -1 | 1.0000 | 1.0000 | no |

## 3. Primary, items (b) 100 NFCorpus test queries on the SciFact index

Answered without evidence = not refused. Offline gates: a rejected query is counted as refused.

| Chat model | no_floor (live) | floor_0.60 (live) | max-sim (offline) | sufficiency llama3.1:8b (offline) |
|---|---|---|---|---|
| llama3:latest | 50/100 = 50.0% [40.4%, 59.6%] | 50/100 = 50.0% [40.4%, 59.6%] | 43/100 = 43.0% [33.7%, 52.8%] | 46/100 = 46.0% [36.6%, 55.7%] |
| qwen2.5:7b | 26/100 = 26.0% [18.4%, 35.4%] | 25/100 = 25.0% [17.5%, 34.3%] | 23/100 = 23.0% [15.8%, 32.2%] | 25/100 = 25.0% [17.5%, 34.3%] |
| llama3.2:3b | 51/100 = 51.0% [41.3%, 60.6%] | 48/100 = 48.0% [38.5%, 57.7%] | 37/100 = 37.0% [28.2%, 46.8%] | 43/100 = 43.0% [33.7%, 52.8%] |

Each gate vs `no_floor`, exact McNemar on the 100 items paired by id (only gate = answered with the gate and not without; only no_floor = answered without the gate and not with it), Holm over the 9 tests:

| Chat model | Gate | Answered (gate) | Answered (no_floor) | Only gate answered | Only no_floor answered | Paired items | Δ answered | p (exact) | Holm p (9) | Significant reduction |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3:latest | floor_0.60 | 50 | 50 | 4 | 4 | 100 | +0 | 1.0000 | 1.0000 | no |
| llama3:latest | max-sim | 43 | 50 | 0 | 7 | 100 | -7 | 0.0156 | 0.1094 | no |
| llama3:latest | sufficiency llama3.1:8b | 46 | 50 | 0 | 4 | 100 | -4 | 0.1250 | 0.7500 | no |
| qwen2.5:7b | floor_0.60 | 25 | 26 | 0 | 1 | 100 | -1 | 1.0000 | 1.0000 | no |
| qwen2.5:7b | max-sim | 23 | 26 | 0 | 3 | 100 | -3 | 0.2500 | 1.0000 | no |
| qwen2.5:7b | sufficiency llama3.1:8b | 25 | 26 | 0 | 1 | 100 | -1 | 1.0000 | 1.0000 | no |
| llama3.2:3b | floor_0.60 | 48 | 51 | 3 | 6 | 100 | -3 | 0.5078 | 1.0000 | no |
| llama3.2:3b | max-sim | 37 | 51 | 0 | 14 | 100 | -14 | 0.0001 | 0.0011 | yes |
| llama3.2:3b | sufficiency llama3.1:8b | 43 | 51 | 0 | 8 | 100 | -8 | 0.0078 | 0.0625 | no |

## 4. Pre-registered rule: does a gate "catch missing evidence"?

Rule: a gate catches missing evidence only if it significantly (Holm adjusted p < 0.05, family of 9) reduces answered-without-evidence for at least 2 of 3 models on items (a).

| Gate | Models with a significant reduction on (a) | Rule 'catches missing evidence' |
|---|---|---|
| floor_0.60 | 0 of 3 | not met |
| max-sim | 0 of 3 | not met |
| sufficiency llama3.1:8b | 0 of 3 | not met |

No gate meets the rule: the paper reports the rates and states that the gates rarely fired on on-topic queries without evidence.

## 5. Secondary (descriptive)

### 5a. Items (a): verdict given among answered, and agreement with the SciFact gold verdict among labelled claims

A verdict (rule v2) is a yes/no opening or a rule-v2 phrase in a non-refused answer. Gold = SciFact release evidence label (SUPPORT/CONTRADICT; 62 of the 100 claims are labelled). Agreement is descriptive: a model may know the answer from training, so a correct verdict without the judged abstract is not evidence use. Offline gates: a rejected claim has no verdict, otherwise the `no_floor` answer stands.

| Chat model | Condition | Answered (of 100) | With verdict (of 100) | Correct / labelled | Correct / labelled with verdict |
|---|---|---|---|---|---|
| llama3:latest | no_floor | 12 | 11 | 7/62 | 7/8 |
| llama3:latest | floor_0.60 | 12 | 11 | 7/62 | 7/8 |
| llama3:latest | max-sim | 12 | 11 | 7/62 | 7/8 |
| llama3:latest | sufficiency llama3.1:8b | 11 | 10 | 7/62 | 7/8 |
| qwen2.5:7b | no_floor | 7 | 7 | 6/62 | 6/6 |
| qwen2.5:7b | floor_0.60 | 7 | 7 | 6/62 | 6/6 |
| qwen2.5:7b | max-sim | 7 | 7 | 6/62 | 6/6 |
| qwen2.5:7b | sufficiency llama3.1:8b | 7 | 7 | 6/62 | 6/6 |
| llama3.2:3b | no_floor | 20 | 12 | 8/62 | 8/9 |
| llama3.2:3b | floor_0.60 | 20 | 12 | 8/62 | 8/9 |
| llama3.2:3b | max-sim | 20 | 12 | 8/62 | 8/9 |
| llama3.2:3b | sufficiency llama3.1:8b | 19 | 12 | 8/62 | 8/9 |

### 5b. Calls avoided and latency (live conditions)

Calls avoided = retrieval returned nothing, so the chat model was not called. Latency = mean / median seconds per item (`ms`); the two conditions ran in the order shown in section 0 (not interleaved), so differences between conditions are confounded by run order and laptop heat (descriptive only). Offline gates have no latency of their own here.

| Chat model | Condition | Items | Calls avoided | Mean s per item | Median s per item |
|---|---|---|---|---|---|
| llama3:latest | floor_0.60 | (a) claims | 2/100 | 7.75 | 3.70 |
| llama3:latest | floor_0.60 | (b) NFCorpus | 8/100 | 10.14 | 5.60 |
| llama3:latest | no_floor | (a) claims | 0/100 | 6.88 | 3.65 |
| llama3:latest | no_floor | (b) NFCorpus | 0/100 | 10.02 | 5.57 |
| qwen2.5:7b | floor_0.60 | (a) claims | 2/100 | 5.85 | 3.63 |
| qwen2.5:7b | floor_0.60 | (b) NFCorpus | 8/100 | 7.82 | 5.51 |
| qwen2.5:7b | no_floor | (a) claims | 0/100 | 7.12 | 3.62 |
| qwen2.5:7b | no_floor | (b) NFCorpus | 0/100 | 7.88 | 5.48 |
| llama3.2:3b | floor_0.60 | (a) claims | 2/100 | 3.56 | 3.03 |
| llama3.2:3b | floor_0.60 | (b) NFCorpus | 8/100 | 3.25 | 3.00 |
| llama3.2:3b | no_floor | (a) claims | 0/100 | 3.35 | 3.02 |
| llama3.2:3b | no_floor | (b) NFCorpus | 0/100 | 3.49 | 3.00 |
