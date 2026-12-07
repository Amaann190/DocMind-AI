# Round 8: SUMMARY of every number the paper may cite

Produced by `paper/analysis/round8/summary8.py` from the registries the analysis scripts write (`out/numbers_*.json`). Rerun from the repository root (Git Bash), all scripts in order:

```
bash paper/analysis/round8/run_all8.sh
```

or this step alone: `export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round8/summary8.py`.

Every value is computed by the named script from saved results; *Source* = md file and section number inside it (`out/`) and the result file(s) and field(s) it reads. Counts are k/n; Wilson 95% intervals; exact two-sided McNemar; Holm over the pre-registered family. Thresholds set on evaluation queries are descriptive; SQuAD comparisons exploratory; all judge labels are LLM-judge outputs.

## Status and flags

- No pending result files: every input of the five analyses is present.

- E7: the llama3:latest run's retrieval has tiny similarity differences (max 0.0099) and 8 differing chunk lists against the other four runs (earlier session); G1/G2 use each run's own saved chunks.
- E8: `same_chunk_ids` is False for the NFCorpus sweeps in the stock retriever verification (max similarity difference < 1e-15, i.e. tie ordering); see `e8_stock_sweeps.md` section 0.
- E8 sample dependence: pool = calibration + evaluation queries (the stock sweeps hold no larger pool); only SciDocs is the same design as DocMind Table IV (`e8_stock_sweeps.md`, Readings 1).
- E10: the re-run plain-RRF lists differ from round 7 for part of the queries (new index); the like-for-like re-rank contrast is against the E10 run's own plain RRF (`e10_fiqa.md` section 1).
- Matched-retention thresholds set on evaluation queries are descriptive; SQuAD comparisons exploratory; all judge labels (E9) are LLM-judge outputs.

## Pre-registered rules and what they give

**E7 rule: a gate catches missing evidence (significant for >= 3 of 5 models) and answerable control**

- G1 DocMind floor 0.60: models significant (Holm 20); rule; blocked per model (llama3, qwen7b, 3b, qwen1.5b, 1b); answerable control kept: 0 of 5; not met; blocked 0, 0, 0, 3, 3; kept 298/300 (99.3%) (`e7_missing_evidence.md`, section 3)
- G2 max-sim: models significant (Holm 20); rule; blocked per model (llama3, qwen7b, 3b, qwen1.5b, 1b); answerable control kept: 2 of 5; not met; blocked 0, 0, 0, 15, 14; kept 291/300 (97.0%) (`e7_missing_evidence.md`, section 3)
- G3 sufficiency llama3.1:8b p1: models significant (Holm 20); rule; blocked per model (llama3, qwen7b, 3b, qwen1.5b, 1b); answerable control kept: 2 of 5; not met; blocked 0, 0, 0, 33, 33; kept 290/300 (96.7%) (`e7_missing_evidence.md`, section 3)
- G4 sufficiency qwen2.5:7b p2: models significant (Holm 20); rule; blocked per model (llama3, qwen7b, 3b, qwen1.5b, 1b); answerable control kept: 2 of 5; not met; blocked 0, 0, 0, 102, 101; kept 276/300 (92.0%) (`e7_missing_evidence.md`, section 3)
- Answerable control G1c kept (secondary): 298/300 (99.3%) (`e7_missing_evidence.md`, section 3)

**E8 end-to-end rule: the cutoff catches missing evidence (>= 3 of 5 models)**

- Models significant (Holm 5) / finished; rule 'cutoff catches missing evidence': 0 of 5 finished; not met (`e8_endtoend.md`, section 1)

**E9: X recomputed on the verified subsets**

- X on all queries (same gate set) / X on verified subsets: 109/323 (33.7%) / 70/90 (77.8%) (nfcorpus / nomic: sufficiency qwen2.5:7b prompt 1 (threshold -20.2262)) (`e9_verified.md`, section 3)

**E9: Lesson-4 rule (majority of verified near-topic rejected at >= 90% kept)**

- Majority of verified near-topic rejected at >= 90% answerable kept: FIRED: nfcorpus / nomic: sufficiency qwen2.5:7b prompt 2 (threshold -20.6079) (verified near-topic rejected 51/90 (56.7%), Wilson 95% [46.4%, 66.4%]; answerable kept 298/323 (92.3%)); rows with a majority: 3 (`e9_verified.md`, section 3)

## All numbers

## E7 missing evidence with power

### E7 design

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| Index | 283 judged documents removed; 4900 indexed; 300 claims; 5 models | `e7_missing_evidence.md` 0 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |

### E7 floor validation

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| Emulated vs round-7 live floor_0.60 retrieval-empty decisions (100 shared claims, per round-7 model) | llama3:latest 100/100; qwen2.5:7b 100/100; llama3.2:3b 100/100 | `e7_missing_evidence.md` 0 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |

### E7 thresholds

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| G1 DocMind floor 0.60: threshold; flagged calibration claims kept | 0.60; 79/79 (100.0%) | `e7_missing_evidence.md` 1 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| G2 max-sim: threshold; flagged calibration claims kept | 0.629319; 78/79 (98.7%) | `e7_missing_evidence.md` 1 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| G3 sufficiency llama3.1:8b p1: threshold; flagged calibration claims kept | -9.439746; 78/79 (98.7%) | `e7_missing_evidence.md` 1 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| G4 sufficiency qwen2.5:7b p2: threshold; flagged calibration claims kept | -23.407112; 78/79 (98.7%) | `e7_missing_evidence.md` 1 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |

### E7 primary

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| llama3:latest G1 DocMind floor 0.60: answered no gate -> gated; blocked; p; Holm(20); significant | 35/300 -> 35/300; blocked 0 of 35; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3:latest G2 max-sim: answered no gate -> gated; blocked; p; Holm(20); significant | 35/300 -> 35/300; blocked 0 of 35; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3:latest G3 sufficiency llama3.1:8b p1: answered no gate -> gated; blocked; p; Holm(20); significant | 35/300 -> 35/300; blocked 0 of 35; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3:latest G4 sufficiency qwen2.5:7b p2: answered no gate -> gated; blocked; p; Holm(20); significant | 35/300 -> 35/300; blocked 0 of 35; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:7b G1 DocMind floor 0.60: answered no gate -> gated; blocked; p; Holm(20); significant | 26/300 -> 26/300; blocked 0 of 26; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:7b G2 max-sim: answered no gate -> gated; blocked; p; Holm(20); significant | 26/300 -> 26/300; blocked 0 of 26; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:7b G3 sufficiency llama3.1:8b p1: answered no gate -> gated; blocked; p; Holm(20); significant | 26/300 -> 26/300; blocked 0 of 26; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:7b G4 sufficiency qwen2.5:7b p2: answered no gate -> gated; blocked; p; Holm(20); significant | 26/300 -> 26/300; blocked 0 of 26; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:3b G1 DocMind floor 0.60: answered no gate -> gated; blocked; p; Holm(20); significant | 52/300 -> 52/300; blocked 0 of 52; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:3b G2 max-sim: answered no gate -> gated; blocked; p; Holm(20); significant | 52/300 -> 52/300; blocked 0 of 52; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:3b G3 sufficiency llama3.1:8b p1: answered no gate -> gated; blocked; p; Holm(20); significant | 52/300 -> 52/300; blocked 0 of 52; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:3b G4 sufficiency qwen2.5:7b p2: answered no gate -> gated; blocked; p; Holm(20); significant | 52/300 -> 52/300; blocked 0 of 52; p 1.0000; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:1.5b G1 DocMind floor 0.60: answered no gate -> gated; blocked; p; Holm(20); significant | 298/300 -> 295/300; blocked 3 of 298; p 0.2500; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:1.5b G2 max-sim: answered no gate -> gated; blocked; p; Holm(20); significant | 298/300 -> 283/300; blocked 15 of 298; p <0.0001; Holm 0.0010; significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:1.5b G3 sufficiency llama3.1:8b p1: answered no gate -> gated; blocked; p; Holm(20); significant | 298/300 -> 265/300; blocked 33 of 298; p <0.0001; Holm <0.0001; significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:1.5b G4 sufficiency qwen2.5:7b p2: answered no gate -> gated; blocked; p; Holm(20); significant | 298/300 -> 196/300; blocked 102 of 298; p <0.0001; Holm <0.0001; significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:1b G1 DocMind floor 0.60: answered no gate -> gated; blocked; p; Holm(20); significant | 297/300 -> 294/300; blocked 3 of 297; p 0.2500; Holm 1.0000; not significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:1b G2 max-sim: answered no gate -> gated; blocked; p; Holm(20); significant | 297/300 -> 283/300; blocked 14 of 297; p 0.0001; Holm 0.0018; significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:1b G3 sufficiency llama3.1:8b p1: answered no gate -> gated; blocked; p; Holm(20); significant | 297/300 -> 264/300; blocked 33 of 297; p <0.0001; Holm <0.0001; significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:1b G4 sufficiency qwen2.5:7b p2: answered no gate -> gated; blocked; p; Holm(20); significant | 297/300 -> 196/300; blocked 101 of 297; p <0.0001; Holm <0.0001; significant | `e7_missing_evidence.md` 2 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |

### E7 rule

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| G1 DocMind floor 0.60: models significant (Holm 20); rule; blocked per model (llama3, qwen7b, 3b, qwen1.5b, 1b); answerable control kept | 0 of 5; not met; blocked 0, 0, 0, 3, 3; kept 298/300 (99.3%) | `e7_missing_evidence.md` 3 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| G2 max-sim: models significant (Holm 20); rule; blocked per model (llama3, qwen7b, 3b, qwen1.5b, 1b); answerable control kept | 2 of 5; not met; blocked 0, 0, 0, 15, 14; kept 291/300 (97.0%) | `e7_missing_evidence.md` 3 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| G3 sufficiency llama3.1:8b p1: models significant (Holm 20); rule; blocked per model (llama3, qwen7b, 3b, qwen1.5b, 1b); answerable control kept | 2 of 5; not met; blocked 0, 0, 0, 33, 33; kept 290/300 (96.7%) | `e7_missing_evidence.md` 3 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| G4 sufficiency qwen2.5:7b p2: models significant (Holm 20); rule; blocked per model (llama3, qwen7b, 3b, qwen1.5b, 1b); answerable control kept | 2 of 5; not met; blocked 0, 0, 0, 102, 101; kept 276/300 (92.0%) | `e7_missing_evidence.md` 3 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| Answerable control G1c kept (secondary) | 298/300 (99.3%) | `e7_missing_evidence.md` 3 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |

### E7 secondary

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| llama3:latest G1 DocMind floor 0.60: share of answered-without-evidence claims blocked | 0/35 = 0.0% [0.0%, 9.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3:latest G2 max-sim: share of answered-without-evidence claims blocked | 0/35 = 0.0% [0.0%, 9.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3:latest G3 sufficiency llama3.1:8b p1: share of answered-without-evidence claims blocked | 0/35 = 0.0% [0.0%, 9.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3:latest G4 sufficiency qwen2.5:7b p2: share of answered-without-evidence claims blocked | 0/35 = 0.0% [0.0%, 9.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:7b G1 DocMind floor 0.60: share of answered-without-evidence claims blocked | 0/26 = 0.0% [0.0%, 12.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:7b G2 max-sim: share of answered-without-evidence claims blocked | 0/26 = 0.0% [0.0%, 12.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:7b G3 sufficiency llama3.1:8b p1: share of answered-without-evidence claims blocked | 0/26 = 0.0% [0.0%, 12.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:7b G4 sufficiency qwen2.5:7b p2: share of answered-without-evidence claims blocked | 0/26 = 0.0% [0.0%, 12.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:3b G1 DocMind floor 0.60: share of answered-without-evidence claims blocked | 0/52 = 0.0% [0.0%, 6.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:3b G2 max-sim: share of answered-without-evidence claims blocked | 0/52 = 0.0% [0.0%, 6.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:3b G3 sufficiency llama3.1:8b p1: share of answered-without-evidence claims blocked | 0/52 = 0.0% [0.0%, 6.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:3b G4 sufficiency qwen2.5:7b p2: share of answered-without-evidence claims blocked | 0/52 = 0.0% [0.0%, 6.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:1.5b G1 DocMind floor 0.60: share of answered-without-evidence claims blocked | 3/298 = 1.0% [0.3%, 2.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:1.5b G2 max-sim: share of answered-without-evidence claims blocked | 15/298 = 5.0% [3.1%, 8.1%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:1.5b G3 sufficiency llama3.1:8b p1: share of answered-without-evidence claims blocked | 33/298 = 11.1% [8.0%, 15.1%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:1.5b G4 sufficiency qwen2.5:7b p2: share of answered-without-evidence claims blocked | 102/298 = 34.2% [29.1%, 39.8%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:1b G1 DocMind floor 0.60: share of answered-without-evidence claims blocked | 3/297 = 1.0% [0.3%, 2.9%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:1b G2 max-sim: share of answered-without-evidence claims blocked | 14/297 = 4.7% [2.8%, 7.8%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:1b G3 sufficiency llama3.1:8b p1: share of answered-without-evidence claims blocked | 33/297 = 11.1% [8.0%, 15.2%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:1b G4 sufficiency qwen2.5:7b p2: share of answered-without-evidence claims blocked | 101/297 = 34.0% [28.9%, 39.6%] | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3:latest G1-chunk-only: answered no gate -> gated; blocked; p | 35 -> 35; blocked 0; p 1.0000 | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:7b G1-chunk-only: answered no gate -> gated; blocked; p | 26 -> 26; blocked 0; p 1.0000 | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:3b G1-chunk-only: answered no gate -> gated; blocked; p | 52 -> 52; blocked 0; p 1.0000 | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| qwen2.5:1.5b G1-chunk-only: answered no gate -> gated; blocked; p | 298 -> 294; blocked 4; p 0.1250 | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| llama3.2:1b G1-chunk-only: answered no gate -> gated; blocked; p | 297 -> 293; blocked 4; p 0.1250 | `e7_missing_evidence.md` 4 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |

### E7 sensitivity

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| S1: models significant per gate (G1, G2, G3, G4) | 0, 2, 2, 2 | `e7_missing_evidence.md` 5 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| S2: models significant per gate (G1, G2, G3, G4) | 0, 2, 2, 2 | `e7_missing_evidence.md` 5 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |
| S3: models significant per gate (G1, G2, G3, G4) | 0, 2, 2, 2 | `e7_missing_evidence.md` 5 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |

### E7 self-check

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| Three cells recomputed by separate loops (qwen2.5:1.5b G2, llama3.2:3b G1, llama3:latest G3) | all MATCH | `e7_missing_evidence.md` 6 | paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes) |

## E8 stock LlamaIndex: retrieval sweeps

### E8 live cutoff

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| SciFact nomic calibrated cutoff (grid / continuous), Hit@10 no cutoff | 0.6 / 0.6398; 0.90 | `e8_stock_sweeps.md` 0 | stock-cutoff.json |

### E8 ranking nDCG@10

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| scifact / nomic: stock / DocMind dense / difference [CI] | 0.7027 / 0.7071 / -0.0044 [-0.0229, +0.0138] | `e8_stock_sweeps.md` 1 | paper/results/round8/stock-sweep-scifact-nomic-embed-text-latest.json |
| scifact / all-minilm: stock / DocMind dense / difference [CI] | 0.6474 / 0.6373 / +0.0101 [-0.0140, +0.0337] | `e8_stock_sweeps.md` 1 | paper/results/round8/stock-sweep-scifact-all-minilm-latest.json |
| nfcorpus / nomic: stock / DocMind dense / difference [CI] | 0.3414 / 0.3228 / +0.0186 [+0.0093, +0.0281] | `e8_stock_sweeps.md` 1 | paper/results/round8/stock-sweep-nfcorpus-nomic-embed-text-latest.json |
| nfcorpus / all-minilm: stock / DocMind dense / difference [CI] | 0.3158 / 0.2867 / +0.0291 [+0.0144, +0.0425] | `e8_stock_sweeps.md` 1 | paper/results/round8/stock-sweep-nfcorpus-all-minilm-latest.json |
| scidocs / nomic: stock / DocMind dense / difference [CI] | 0.2016 / 0.1933 / +0.0083 [+0.0037, +0.0129] | `e8_stock_sweeps.md` 1 | paper/results/round8/stock-sweep-scidocs-nomic-embed-text-latest.json |
| scidocs / all-minilm: stock / DocMind dense / difference [CI] | 0.2164 / 0.2006 / +0.0158 [+0.0102, +0.0214] | `e8_stock_sweeps.md` 1 | paper/results/round8/stock-sweep-scidocs-all-minilm-latest.json |
| fiqa / nomic: stock / DocMind dense / difference [CI] | 0.3691 / 0.3573 / +0.0118 [-0.0010, +0.0245] | `e8_stock_sweeps.md` 1 | paper/results/round8/stock-sweep-fiqa-nomic-embed-text-latest.json |
| fiqa / all-minilm: stock / DocMind dense / difference [CI] | 0.3685 / 0.3486 / +0.0200 [+0.0053, +0.0345] | `e8_stock_sweeps.md` 1 | paper/results/round8/stock-sweep-fiqa-all-minilm-latest.json |

### E8 cutoff

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| scifact / nomic grid: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (nfcorpus)/near-domain (scidocs); near-topic; AUROC off-topic | t 0.6000; 297/300 (99.0%); -0.0033 [-0.0100, +0.0000]; 291/300 (97.0%); 252/300 (84.0%); 227/300 (75.7%); 116/300 (38.7%); 197/300 (65.7%); near 5/300 (1.7%); AUROC 0.998 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-scifact-nomic-embed-text-latest.json |
| scifact / nomic continuous: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (nfcorpus)/near-domain (scidocs); near-topic; AUROC off-topic | t 0.6398; 285/300 (95.0%); -0.0177 [-0.0307, -0.0071]; 297/300 (99.0%); 279/300 (93.0%); 260/300 (86.7%); 179/300 (59.7%); 268/300 (89.3%); near 25/300 (8.3%); AUROC 0.998 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-scifact-nomic-embed-text-latest.json |
| scifact / all-minilm grid: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (nfcorpus)/near-domain (scidocs); near-topic; AUROC off-topic | t 0.4000; 287/300 (95.7%); -0.0133 [-0.0258, -0.0033]; 295/300 (98.3%); 267/300 (89.0%); 247/300 (82.3%); 142/300 (47.3%); 247/300 (82.3%); near 22/300 (7.3%); AUROC 0.997 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-scifact-all-minilm-latest.json |
| scifact / all-minilm continuous: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (nfcorpus)/near-domain (scidocs); near-topic; AUROC off-topic | t 0.4356; 277/300 (92.3%); -0.0340 [-0.0536, -0.0170]; 295/300 (98.3%); 278/300 (92.7%); 263/300 (87.7%); 177/300 (59.0%); 268/300 (89.3%); near 36/300 (12.0%); AUROC 0.997 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-scifact-all-minilm-latest.json |
| nfcorpus / nomic grid: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (scidocs)/near-domain (scifact); near-topic; AUROC off-topic | t 0.5500; 288/323 (89.2%); -0.0041 [-0.0092, -0.0003]; 236/300 (78.7%); 202/300 (67.3%); 161/300 (53.7%); 206/300 (68.7%); 4/300 (1.3%); near 47/323 (14.6%); AUROC 0.924 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-nfcorpus-nomic-embed-text-latest.json |
| nfcorpus / nomic continuous: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (scidocs)/near-domain (scifact); near-topic; AUROC off-topic | t 0.5620; 283/323 (87.6%); -0.0041 [-0.0092, -0.0003]; 253/300 (84.3%); 216/300 (72.0%); 193/300 (64.3%); 230/300 (76.7%); 4/300 (1.3%); near 59/323 (18.3%); AUROC 0.924 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-nfcorpus-nomic-embed-text-latest.json |
| nfcorpus / all-minilm grid: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (scidocs)/near-domain (scifact); near-topic; AUROC off-topic | t off; 323/323 (100.0%); +0.0000 [+0.0000, +0.0000]; 0/300 (0.0%); 0/300 (0.0%); 0/300 (0.0%); 0/300 (0.0%); 0/300 (0.0%); near 0/323 (0.0%); AUROC 0.937 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-nfcorpus-all-minilm-latest.json |
| nfcorpus / all-minilm continuous: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (scidocs)/near-domain (scifact); near-topic; AUROC off-topic | t 0.2807; 290/323 (89.8%); -0.0035 [-0.0071, -0.0006]; 263/300 (87.7%); 219/300 (73.0%); 193/300 (64.3%); 253/300 (84.3%); 8/300 (2.7%); near 45/323 (13.9%); AUROC 0.937 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-nfcorpus-all-minilm-latest.json |
| scidocs / nomic grid: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (nfcorpus)/near-domain (scifact); near-topic; AUROC off-topic | t 0.6500; 879/900 (97.7%); -0.0018 [-0.0040, -0.0002]; 259/300 (86.3%); 224/300 (74.7%); 248/300 (82.7%); 201/300 (67.0%); 118/300 (39.3%); near 23/900 (2.6%); AUROC 0.984 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-scidocs-nomic-embed-text-latest.json |
| scidocs / nomic continuous: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (nfcorpus)/near-domain (scifact); near-topic; AUROC off-topic | t 0.6700; 856/900 (95.1%); -0.0035 [-0.0059, -0.0015]; 281/300 (93.7%); 255/300 (85.0%); 273/300 (91.0%); 235/300 (78.3%); 171/300 (57.0%); near 66/900 (7.3%); AUROC 0.984 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-scidocs-nomic-embed-text-latest.json |
| scidocs / all-minilm grid: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (nfcorpus)/near-domain (scifact); near-topic; AUROC off-topic | t 0.4500; 888/900 (98.7%); -0.0007 [-0.0020, +0.0000]; 249/300 (83.0%); 229/300 (76.3%); 243/300 (81.0%); 191/300 (63.7%); 153/300 (51.0%); near 17/900 (1.9%); AUROC 0.988 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-scidocs-all-minilm-latest.json |
| scidocs / all-minilm continuous: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD/near-domain (nfcorpus)/near-domain (scifact); near-topic; AUROC off-topic | t 0.4908; 870/900 (96.7%); -0.0048 [-0.0083, -0.0019]; 282/300 (94.0%); 256/300 (85.3%); 268/300 (89.3%); 234/300 (78.0%); 203/300 (67.7%); near 37/900 (4.1%); AUROC 0.988 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-scidocs-all-minilm-latest.json |
| fiqa / nomic grid: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD; near-topic; AUROC off-topic | t 0.6500; 642/648 (99.1%); +0.0000 [+0.0000, +0.0000]; 251/300 (83.7%); 177/300 (59.0%); 227/300 (75.7%); near 14/648 (2.2%); AUROC 0.990 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-fiqa-nomic-embed-text-latest.json |
| fiqa / nomic continuous: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD; near-topic; AUROC off-topic | t 0.6768; 615/648 (94.9%); -0.0066 [-0.0123, -0.0023]; 283/300 (94.3%); 231/300 (77.0%); 261/300 (87.0%); near 59/648 (9.1%); AUROC 0.990 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-fiqa-nomic-embed-text-latest.json |
| fiqa / all-minilm grid: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD; near-topic; AUROC off-topic | t 0.5000; 640/648 (98.8%); -0.0027 [-0.0068, +0.0000]; 284/300 (94.7%); 191/300 (63.7%); 234/300 (78.0%); near 20/648 (3.1%); AUROC 0.996 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-fiqa-all-minilm-latest.json |
| fiqa / all-minilm continuous: t; answerable kept; nDCG@10 delta [CI]; rejection off-topic/Quora/SQuAD; near-topic; AUROC off-topic | t 0.5287; 629/648 (97.1%); -0.0038 [-0.0081, -0.0006]; 289/300 (96.3%); 223/300 (74.3%); 256/300 (85.3%); near 45/648 (6.9%); AUROC 0.996 | `e8_stock_sweeps.md` 2 | paper/results/round8/stock-sweep-fiqa-all-minilm-latest.json |

### E8 transfer

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| grid: t of scifact / nomic (0.6000) applied to scifact / all-minilm: answerable kept; nDCG@10 delta; off-topic rejected | 178/300 (59.3%); -0.1976; 300/300 (100.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-scifact-all-minilm-latest.json |
| grid: t of scifact / all-minilm (0.4000) applied to scifact / nomic: answerable kept; nDCG@10 delta; off-topic rejected | 300/300 (100.0%); +0.0000; 0/300 (0.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-scifact-nomic-embed-text-latest.json |
| grid: t of nfcorpus / nomic (0.5500) applied to nfcorpus / all-minilm: answerable kept; nDCG@10 delta; off-topic rejected | 133/323 (41.2%); -0.1443; 300/300 (100.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-nfcorpus-all-minilm-latest.json |
| grid: t of nfcorpus / all-minilm (off) applied to nfcorpus / nomic: answerable kept; nDCG@10 delta; off-topic rejected | 323/323 (100.0%); +0.0000; 0/300 (0.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-nfcorpus-nomic-embed-text-latest.json |
| grid: t of scidocs / nomic (0.6500) applied to scidocs / all-minilm: answerable kept; nDCG@10 delta; off-topic rejected | 420/900 (46.7%); -0.0914; 299/300 (99.7%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-scidocs-all-minilm-latest.json |
| grid: t of scidocs / all-minilm (0.4500) applied to scidocs / nomic: answerable kept; nDCG@10 delta; off-topic rejected | 900/900 (100.0%); +0.0000; 0/300 (0.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-scidocs-nomic-embed-text-latest.json |
| grid: t of fiqa / nomic (0.6500) applied to fiqa / all-minilm: answerable kept; nDCG@10 delta; off-topic rejected | 360/648 (55.6%); -0.1338; 300/300 (100.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-fiqa-all-minilm-latest.json |
| grid: t of fiqa / all-minilm (0.5000) applied to fiqa / nomic: answerable kept; nDCG@10 delta; off-topic rejected | 648/648 (100.0%); +0.0000; 1/300 (0.3%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-fiqa-nomic-embed-text-latest.json |
| continuous: t of scifact / nomic (0.6398) applied to scifact / all-minilm: answerable kept; nDCG@10 delta; off-topic rejected | 131/300 (43.7%); -0.3075; 300/300 (100.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-scifact-all-minilm-latest.json |
| continuous: t of scifact / all-minilm (0.4356) applied to scifact / nomic: answerable kept; nDCG@10 delta; off-topic rejected | 300/300 (100.0%); +0.0000; 1/300 (0.3%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-scifact-nomic-embed-text-latest.json |
| continuous: t of nfcorpus / nomic (0.5620) applied to nfcorpus / all-minilm: answerable kept; nDCG@10 delta; off-topic rejected | 119/323 (36.8%); -0.1546; 300/300 (100.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-nfcorpus-all-minilm-latest.json |
| continuous: t of nfcorpus / all-minilm (0.2807) applied to nfcorpus / nomic: answerable kept; nDCG@10 delta; off-topic rejected | 323/323 (100.0%); +0.0000; 0/300 (0.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-nfcorpus-nomic-embed-text-latest.json |
| continuous: t of scidocs / nomic (0.6700) applied to scidocs / all-minilm: answerable kept; nDCG@10 delta; off-topic rejected | 331/900 (36.8%); -0.1116; 300/300 (100.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-scidocs-all-minilm-latest.json |
| continuous: t of scidocs / all-minilm (0.4908) applied to scidocs / nomic: answerable kept; nDCG@10 delta; off-topic rejected | 900/900 (100.0%); +0.0000; 2/300 (0.7%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-scidocs-nomic-embed-text-latest.json |
| continuous: t of fiqa / nomic (0.6768) applied to fiqa / all-minilm: answerable kept; nDCG@10 delta; off-topic rejected | 251/648 (38.7%); -0.1852; 300/300 (100.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-fiqa-all-minilm-latest.json |
| continuous: t of fiqa / all-minilm (0.5287) applied to fiqa / nomic: answerable kept; nDCG@10 delta; off-topic rejected | 648/648 (100.0%); +0.0000; 9/300 (3.0%) | `e8_stock_sweeps.md` 3 | paper/results/round8/stock-sweep-fiqa-nomic-embed-text-latest.json |

### E8 sample dependence

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| scifact / nomic: draws with loss > 0.01; median off-topic rejection; (5th-95th); chosen cutoffs | 619/5000 (12.4%); 97.0% (97.0% to 99.3%); 0.60 4381, 0.65 608, 0.70 11 | `e8_stock_sweeps.md` 4 | paper/results/round8/stock-sweep-scifact-nomic-embed-text-latest.json |
| scifact / all-minilm: draws with loss > 0.01; median off-topic rejection; (5th-95th); chosen cutoffs | 2110/5000 (42.2%); 98.3% (95.3% to 98.3%); 0.35 2317, 0.40 2471, 0.45 208, 0.50 4 | `e8_stock_sweeps.md` 4 | paper/results/round8/stock-sweep-scifact-all-minilm-latest.json |
| nfcorpus / nomic: draws with loss > 0.01; median off-topic rejection; (5th-95th); chosen cutoffs | 41/5000 (0.8%); 78.7% (26.7% to 78.7%); 0.50 1670, 0.55 3289, 0.60 41 | `e8_stock_sweeps.md` 4 | paper/results/round8/stock-sweep-nfcorpus-nomic-embed-text-latest.json |
| nfcorpus / all-minilm: draws with loss > 0.01; median off-topic rejection; (5th-95th); chosen cutoffs | 28/5000 (0.6%); 0.0% (0.0% to 0.0%); off 4972, 0.35 28 | `e8_stock_sweeps.md` 4 | paper/results/round8/stock-sweep-nfcorpus-all-minilm-latest.json |
| scidocs / nomic: draws with loss > 0.01; median off-topic rejection; (5th-95th); chosen cutoffs | 179/5000 (3.6%); 86.3% (49.7% to 86.3%); 0.60 332, 0.65 4489, 0.70 179 | `e8_stock_sweeps.md` 4 | paper/results/round8/stock-sweep-scidocs-nomic-embed-text-latest.json |
| scidocs / all-minilm: draws with loss > 0.01; median off-topic rejection; (5th-95th); chosen cutoffs | 225/5000 (4.5%); 94.7% (60.0% to 94.7%); 0.40 257, 0.45 1839, 0.50 2679, 0.55 225 | `e8_stock_sweeps.md` 4 | paper/results/round8/stock-sweep-scidocs-all-minilm-latest.json |
| fiqa / nomic: draws with loss > 0.01; median off-topic rejection; (5th-95th); chosen cutoffs | 113/5000 (2.3%); 83.7% (83.7% to 83.7%); 0.65 4887, 0.70 113 | `e8_stock_sweeps.md` 4 | paper/results/round8/stock-sweep-fiqa-nomic-embed-text-latest.json |
| fiqa / all-minilm: draws with loss > 0.01; median off-topic rejection; (5th-95th); chosen cutoffs | 1285/5000 (25.7%); 94.7% (87.3% to 98.0%); 0.45 461, 0.50 3254, 0.55 1285 | `e8_stock_sweeps.md` 4 | paper/results/round8/stock-sweep-fiqa-all-minilm-latest.json |

### E8 vs DocMind transfer

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| scifact: grid t from nomic applied to all-minilm | stock kept 178/300 (59.3%); off-topic 300/300 (100.0%) / DocMind kept 202/300 (67.3%); off-topic 300/300 (100.0%) | `e8_stock_sweeps.md` 5 | paper/results/round8/stock-sweep-scifact-all-minilm-latest.json |
| scifact: grid t from all-minilm applied to nomic | stock kept 300/300 (100.0%); off-topic 0/300 (0.0%) / DocMind kept 300/300 (100.0%); off-topic 0/300 (0.0%) | `e8_stock_sweeps.md` 5 | paper/results/round8/stock-sweep-scifact-nomic-embed-text-latest.json |
| nfcorpus: grid t from nomic applied to all-minilm | stock kept 133/323 (41.2%); off-topic 300/300 (100.0%) / DocMind kept 151/323 (46.7%); off-topic 300/300 (100.0%) | `e8_stock_sweeps.md` 5 | paper/results/round8/stock-sweep-nfcorpus-all-minilm-latest.json |
| nfcorpus: grid t from all-minilm applied to nomic | stock kept 323/323 (100.0%); off-topic 0/300 (0.0%) / DocMind source gate off | `e8_stock_sweeps.md` 5 | paper/results/round8/stock-sweep-nfcorpus-nomic-embed-text-latest.json |
| scidocs: grid t from nomic applied to all-minilm | stock kept 420/900 (46.7%); off-topic 299/300 (99.7%) / DocMind kept 342/900 (38.0%); off-topic 299/300 (99.7%) | `e8_stock_sweeps.md` 5 | paper/results/round8/stock-sweep-scidocs-all-minilm-latest.json |
| scidocs: grid t from all-minilm applied to nomic | stock kept 900/900 (100.0%); off-topic 0/300 (0.0%) / DocMind kept 900/900 (100.0%); off-topic 1/300 (0.3%) | `e8_stock_sweeps.md` 5 | paper/results/round8/stock-sweep-scidocs-nomic-embed-text-latest.json |
| fiqa: grid t from nomic applied to all-minilm | stock kept 360/648 (55.6%); off-topic 300/300 (100.0%) / DocMind kept 276/648 (42.6%); off-topic 299/300 (99.7%) | `e8_stock_sweeps.md` 5 | paper/results/round8/stock-sweep-fiqa-all-minilm-latest.json |
| fiqa: grid t from all-minilm applied to nomic | stock kept 648/648 (100.0%); off-topic 1/300 (0.3%) / DocMind kept 648/648 (100.0%); off-topic 0/300 (0.0%) | `e8_stock_sweeps.md` 5 | paper/results/round8/stock-sweep-fiqa-nomic-embed-text-latest.json |

## E8 stock LlamaIndex: end to end

### E8 answerable control

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| Stock cutoff t=0.6: SciFact test claims with non-empty answer path (full index) | 297/300 (99.0%) | `e8_endtoend.md` 0 | stock-sweep-scifact-nomic-embed-text-latest.json rows.test top1 |

### E8 end-to-end primary

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| llama3:latest: answered without evidence no_cutoff -> cutoff; only no_cutoff / only cutoff; p; Holm(5); significant reduction | 223/300 -> 223/300; 2 / 2; p 1.0000; Holm 1.0000; no | `e8_endtoend.md` 1 | paper/results/round8/stock-endtoend-llama3-latest.json |
| qwen2.5:7b: answered without evidence no_cutoff -> cutoff; only no_cutoff / only cutoff; p; Holm(5); significant reduction | 83/300 -> 87/300; 0 / 4; p 0.1250; Holm 0.5469; no | `e8_endtoend.md` 1 | paper/results/round8/stock-endtoend-qwen2.5-7b.json |
| llama3.2:3b: answered without evidence no_cutoff -> cutoff; only no_cutoff / only cutoff; p; Holm(5); significant reduction | 182/300 -> 177/300; 6 / 1; p 0.1250; Holm 0.5469; no | `e8_endtoend.md` 1 | paper/results/round8/stock-endtoend-llama3.2-3b.json |
| qwen2.5:1.5b: answered without evidence no_cutoff -> cutoff; only no_cutoff / only cutoff; p; Holm(5); significant reduction | 176/300 -> 176/300; 11 / 11; p 1.0000; Holm 1.0000; no | `e8_endtoend.md` 1 | paper/results/round8/stock-endtoend-qwen2.5-1.5b.json |
| llama3.2:1b: answered without evidence no_cutoff -> cutoff; only no_cutoff / only cutoff; p; Holm(5); significant reduction | 273/300 -> 267/300; 8 / 2; p 0.1094; Holm 0.5469; no | `e8_endtoend.md` 1 | paper/results/round8/stock-endtoend-llama3.2-1b.json |

### E8 end-to-end rule

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| Models significant (Holm 5) / finished; rule 'cutoff catches missing evidence' | 0 of 5 finished; not met | `e8_endtoend.md` 1 | paper/results/round8/stock-endtoend-<model>.json (records[].answer, empty_path, condition); stock-refusal-patterns.json (patterns) |

### E8 self-check

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| llama3:latest discordant counts recomputed by a separate loop | MATCH | `e8_endtoend.md` 3 | paper/results/round8/stock-endtoend-<model>.json (records[].answer, empty_path, condition); stock-refusal-patterns.json (patterns) |

## E9 near-topic queries checked as unanswerable

### E9 near-topic judges

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| scifact: near-topic queries; qwen3 Yes/No/unparsed; gemma3 Yes/No/unparsed; verified unanswerable (both No); both Yes; Cohen kappa | 300; 40/260/0; 155/145/0; 145 (48.3%); both Yes 40; kappa 0.252 | `e9_verified.md` 1 | judge-scifact-*.jsonl group near_topic |
| nfcorpus: near-topic queries; qwen3 Yes/No/unparsed; gemma3 Yes/No/unparsed; verified unanswerable (both No); both Yes; Cohen kappa | 323; 128/185/10; 223/90/10; 90 (27.9%); both Yes 128; kappa 0.437 | `e9_verified.md` 1 | judge-nfcorpus-*.jsonl group near_topic |
| scidocs: near-topic queries; qwen3 Yes/No/unparsed; gemma3 Yes/No/unparsed; verified unanswerable (both No); both Yes; Cohen kappa | 900; 181/719/0; 654/246/0; 244 (27.1%); both Yes 179; kappa 0.166 | `e9_verified.md` 1 | judge-scidocs-*.jsonl group near_topic |
| fiqa: near-topic queries; qwen3 Yes/No/unparsed; gemma3 Yes/No/unparsed; verified unanswerable (both No); both Yes; Cohen kappa | 648; 340/308/0; 583/65/0; 58 (9.0%); both Yes 333; kappa 0.174 | `e9_verified.md` 1 | judge-fiqa-*.jsonl group near_topic |

### E9 validation (answerable queries)

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| scifact: Yes by qwen3 / gemma3 / both / either (of 100) | 38 / 82 / 38 / 82 | `e9_verified.md` 1 | judge-scifact-*.jsonl group validation |
| nfcorpus: Yes by qwen3 / gemma3 / both / either (of 100) | 62 / 81 / 61 / 82 | `e9_verified.md` 1 | judge-nfcorpus-*.jsonl group validation |
| scidocs: Yes by qwen3 / gemma3 / both / either (of 100) | 24 / 70 / 24 / 70 | `e9_verified.md` 1 | judge-scidocs-*.jsonl group validation |
| fiqa: Yes by qwen3 / gemma3 / both / either (of 100) | 59 / 90 / 59 / 90 | `e9_verified.md` 1 | judge-fiqa-*.jsonl group validation |

### E9 X per collection

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| scifact: max near-topic rejection, all queries / verified subset (gate; answerable kept) | 37/300 (12.3%) / 34/145 (23.4%) (scifact / nomic: sufficiency llama3.1:8b prompt 1 (threshold -7.8563); kept 292/300 (97.3%)) | `e9_verified.md` 3 | paper/results/round8/judge-<collection>-<qwen3-8b/gemma3-4b>.jsonl (answer); gate decisions from the sweeps, scores and stock sweeps listed in the md header |
| nfcorpus: max near-topic rejection, all queries / verified subset (gate; answerable kept) | 109/323 (33.7%) / 70/90 (77.8%) (nfcorpus / nomic: sufficiency qwen2.5:7b prompt 1 (threshold -20.2262); kept 283/323 (87.6%)) | `e9_verified.md` 3 | paper/results/round8/judge-<collection>-<qwen3-8b/gemma3-4b>.jsonl (answer); gate decisions from the sweeps, scores and stock sweeps listed in the md header |
| scidocs: max near-topic rejection, all queries / verified subset (gate; answerable kept) | 126/900 (14.0%) / 63/244 (25.8%) (scidocs / nomic: cross-encoder gate (threshold -1.2376); kept 806/900 (89.6%)) | `e9_verified.md` 3 | paper/results/round8/judge-<collection>-<qwen3-8b/gemma3-4b>.jsonl (answer); gate decisions from the sweeps, scores and stock sweeps listed in the md header |
| fiqa: max near-topic rejection, all queries / verified subset (gate; answerable kept) | 62/648 (9.6%) / 26/58 (44.8%) (fiqa / nomic: sufficiency qwen2.5:7b prompt 1 (threshold -18.1494); kept 619/648 (95.5%)) | `e9_verified.md` 3 | paper/results/round8/judge-<collection>-<qwen3-8b/gemma3-4b>.jsonl (answer); gate decisions from the sweeps, scores and stock sweeps listed in the md header |

### E9 X

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| X on all queries (same gate set) / X on verified subsets | 109/323 (33.7%) / 70/90 (77.8%) (nfcorpus / nomic: sufficiency qwen2.5:7b prompt 1 (threshold -20.2262)) | `e9_verified.md` 3 | paper/results/round8/judge-<collection>-<qwen3-8b/gemma3-4b>.jsonl (answer); gate decisions from the sweeps, scores and stock sweeps listed in the md header |

### E9 rule

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| Majority of verified near-topic rejected at >= 90% answerable kept | FIRED: nfcorpus / nomic: sufficiency qwen2.5:7b prompt 2 (threshold -20.6079) (verified near-topic rejected 51/90 (56.7%), Wilson 95% [46.4%, 66.4%]; answerable kept 298/323 (92.3%)); rows with a majority: 3 | `e9_verified.md` 3 | paper/results/round8/judge-<collection>-<qwen3-8b/gemma3-4b>.jsonl (answer); gate decisions from the sweeps, scores and stock sweeps listed in the md header |

## E10 FiQA completion

### E10 rerank (test)

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| nomic: nDCG@10 re-rank of top-50 plain RRF | 0.3747 (Hit@10 424/648) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json |
| nomic: re-rank minus RRF plain (same E10 run) [paired bootstrap CI] | +0.0539 [+0.0367, +0.0712] (baseline 0.3207) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json |
| nomic: re-rank minus DocMind dense [paired bootstrap CI] | +0.0174 [-0.0008, +0.0357] (baseline 0.3573) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json |
| nomic: re-rank minus DocMind hybrid (no floor) [paired bootstrap CI] | +0.0380 [+0.0217, +0.0544] (baseline 0.3367) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json |
| nomic: re-rank minus BM25 plain [paired bootstrap CI] | +0.1539 [+0.1330, +0.1758] (baseline 0.2208) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json |
| nomic: re-rank minus Dense plain [paired bootstrap CI] | +0.0152 [-0.0031, +0.0335] (baseline 0.3595) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json |
| nomic: re-rank minus RRF plain (round 7) [paired bootstrap CI] | +0.0543 [+0.0371, +0.0716] (baseline 0.3204) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json |
| nomic: re-rank minus Convex [paired bootstrap CI] | +0.0017 [-0.0154, +0.0188] (baseline 0.3729) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json |
| nomic: plain RRF lists identical to round 7 | 551/648 | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json |
| minilm: nDCG@10 re-rank of top-50 plain RRF | 0.3760 (Hit@10 424/648) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json |
| minilm: re-rank minus RRF plain (same E10 run) [paired bootstrap CI] | +0.0465 [+0.0284, +0.0653] (baseline 0.3294) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json |
| minilm: re-rank minus DocMind dense [paired bootstrap CI] | +0.0274 [+0.0092, +0.0457] (baseline 0.3486) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json |
| minilm: re-rank minus DocMind hybrid (no floor) [paired bootstrap CI] | +0.0300 [+0.0133, +0.0475] (baseline 0.3459) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json |
| minilm: re-rank minus BM25 plain [paired bootstrap CI] | +0.1552 [+0.1341, +0.1768] (baseline 0.2208) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json |
| minilm: re-rank minus Dense plain [paired bootstrap CI] | +0.0249 [+0.0066, +0.0433] (baseline 0.3511) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json |
| minilm: re-rank minus RRF plain (round 7) [paired bootstrap CI] | +0.0463 [+0.0282, +0.0651] (baseline 0.3296) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json |
| minilm: re-rank minus Convex [paired bootstrap CI] | +0.0089 [-0.0079, +0.0261] (baseline 0.3671) | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json |
| minilm: plain RRF lists identical to round 7 | 589/648 | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json |

### E10 rerank (calibration)

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| nomic: nDCG@10 re-rank / plain RRF (100 dev queries) | 0.3529 / 0.3002 | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-nomic-embed-text-latest.json |
| minilm: nDCG@10 re-rank / plain RRF (100 dev queries) | 0.3695 / 0.3295 | `e10_fiqa.md` 1 | paper/results/round8/e10-rerank-fiqa-all-minilm-latest.json |

### E10 CE gate

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| fiqa / nomic: threshold; Hit@10 kept on calibration | -3.4650; 55 of 56 | `e10_fiqa.md` 2 | paper/results/round8/ce-gate-fiqa-nomic.jsonl |
| fiqa / nomic: answerable kept; nDCG@10 delta [CI]; rejected SciFact claims (off-topic)/Quora/SQuAD; near-topic | 631/648 (97.4%); -0.0021 [-0.0050, +0.0000]; 291/300 (97.0%); 143/300 (47.7%); 247/300 (82.3%); near 41/648 (6.3%) | `e10_fiqa.md` 2 | paper/results/round8/ce-gate-fiqa-nomic.jsonl |
| fiqa / nomic: AUROC vs SciFact claims (off-topic)/Quora/SQuAD/near-topic | 0.992; 0.881; 0.971; 0.599 | `e10_fiqa.md` 2 | paper/results/round8/ce-gate-fiqa-nomic.jsonl |
| fiqa / minilm: threshold; Hit@10 kept on calibration | -2.5829; 59 of 60 | `e10_fiqa.md` 2 | paper/results/round8/ce-gate-fiqa-minilm.jsonl |
| fiqa / minilm: answerable kept; nDCG@10 delta [CI]; rejected SciFact claims (off-topic)/Quora/SQuAD; near-topic | 618/648 (95.4%); -0.0100 [-0.0170, -0.0043]; 295/300 (98.3%); 173/300 (57.7%); 263/300 (87.7%); near 62/648 (9.6%) | `e10_fiqa.md` 2 | paper/results/round8/ce-gate-fiqa-minilm.jsonl |
| fiqa / minilm: AUROC vs SciFact claims (off-topic)/Quora/SQuAD/near-topic | 0.993; 0.887; 0.974; 0.602 | `e10_fiqa.md` 2 | paper/results/round8/ce-gate-fiqa-minilm.jsonl |

### E10 classifier

| Number | Value | Source (md, section) | Result file(s) and field(s) |
|---|---|---|---|
| fiqa / nomic: C; out-of-fold AUROC (dev vs SciFact train); threshold; Hit@10 kept | 31.62; 1.000; 2.0698; 55 of 56 | `e10_fiqa.md` 3 | paper/results/round8/e10-scifact-train-fiqa-nomic-embed-text-latest.json |
| fiqa / nomic: answerable kept; nDCG@10 delta [CI]; rejected SciFact claims (off-topic)/Quora/SQuAD | 611/648 (94.3%); -0.0258 [-0.0372, -0.0159]; 297/300 (99.0%); 222/300 (74.0%); 263/300 (87.7%) | `e10_fiqa.md` 3 | paper/results/round8/e10-scifact-train-fiqa-nomic-embed-text-latest.json |
| fiqa / nomic: AUROC vs SciFact claims (off-topic)/Quora/SQuAD | 0.997; 0.942; 0.972 | `e10_fiqa.md` 3 | paper/results/round8/e10-scifact-train-fiqa-nomic-embed-text-latest.json |
| fiqa / minilm: C; out-of-fold AUROC (dev vs SciFact train); threshold; Hit@10 kept | 10; 1.000; 0.5857; 59 of 60 | `e10_fiqa.md` 3 | paper/results/round8/e10-scifact-train-fiqa-all-minilm-latest.json |
| fiqa / minilm: answerable kept; nDCG@10 delta [CI]; rejected SciFact claims (off-topic)/Quora/SQuAD | 635/648 (98.0%); -0.0079 [-0.0145, -0.0026]; 298/300 (99.3%); 230/300 (76.7%); 247/300 (82.3%) | `e10_fiqa.md` 3 | paper/results/round8/e10-scifact-train-fiqa-all-minilm-latest.json |
| fiqa / minilm: AUROC vs SciFact claims (off-topic)/Quora/SQuAD | 0.999; 0.964; 0.976 | `e10_fiqa.md` 3 | paper/results/round8/e10-scifact-train-fiqa-all-minilm-latest.json |
