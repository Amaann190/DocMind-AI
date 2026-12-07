# E7: missing evidence with power (round eight)

Produced by `paper/analysis/round8/e7_missing_evidence.py`. Every number below is computed by that script from saved results.

Rerun from the repository root (Git Bash):

```
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round8/e7_missing_evidence.py
```

Input files:
- `paper/results/round8/endtoend-llama3-latest-e7.json`
- `paper/results/round8/endtoend-qwen2.5-7b-e7.json`
- `paper/results/round8/endtoend-llama3.2-3b-e7.json`
- `paper/results/round8/endtoend-qwen2.5-1.5b-e7.json`
- `paper/results/round8/endtoend-llama3.2-1b-e7.json`
- `paper/results/round8/e7-chunks-noevidence.json`
- `paper/results/round8/e7-chunks-full.json`
- `paper/results/round8/e7-validate-round7.json`
- `paper/results/round8/e7-sufficiency-llama3.1-8b-p1.jsonl`
- `paper/results/round8/e7-sufficiency-llama3.1-8b-p1.done.json`
- `paper/results/round8/e7-sufficiency-qwen2.5-7b-p2.jsonl`
- `paper/results/round8/e7-sufficiency-qwen2.5-7b-p2.done.json`
- `evaluation/e7.py (floor_empty, chunks_survive, max_sim, has_judged, highest_threshold; imported)`
- `evaluation/stats.py (Wilson, exact McNemar)`
- `paper/analysis/round5/sufficiency_gate.py (logodds; imported)`


Pre-registered analysis (R8 pre-registration, E7, `.claude/plans/claims.md`). **Index**: SciFact corpus minus the union of the judged documents of ALL 300 test claims (283 documents removed, 4900 indexed). **Items**: the 300 test claims in question wording. **Live condition**: `no_floor` only, call order shuffled (seed 20261205), 5 chat models, temperature 0; refusal = DocMind's refusal sentence (`refused` flag saved by the run, `is_refused`). **Gates** are decided offline on the exact chunks DocMind retrieved for each claim in that run (saved per claim): G1 DocMind floor 0.60 (`e7.floor_empty`: no ranked candidate survives the floor; exact), G2 max dense similarity of the retrieved chunks >= t, G3 sufficiency llama3.1:8b prompt p1, G4 sufficiency qwen2.5:7b prompt p2 (log-odds of P(yes), computed offline on the saved chunks, one score per claim, model-independent). A rejected claim counts as refused, otherwise the `no_floor` answer stands. **Thresholds** (G2-G4) were calibrated on the 100 SciFact train calibration claims retrieved from the FULL index: highest threshold keeping >= 98% of the claims whose retrieved chunks include a judged document (`e7.highest_threshold`); G1 uses 0.60. **Primary**: answered without evidence per model; each gate vs no gate, exact two-sided McNemar on the 300 claims paired by id, Holm over 20 tests (4 gates x 5 models). A gate can only remove answers, so a test reaches Holm significance iff it blocks >= 10 of the model's answered claims (2 x 0.5^10 = 0.00195 < 0.05/20 = 0.0025). **Rule**: a gate "catches missing evidence" only if significant (Holm p < 0.05, a reduction) for >= 3 of 5 models; beside it the share of answerable-control claims it keeps (same 300 claims on the FULL index, retrieval + gate decisions only); < 90% = it trades answerable claims for this. Wilson 95% intervals.

## Readings (where the text left a choice; chosen before looking at gate results, closest to the text)

1. **Answered** = the model was called and did not decline (the R7 definition written in `round7/e3_noevidence.py`: "the model was called and did not decline; saved `refused` flag is false"). A run that produced an error response instead of a model call (`error` true, `model_called` false) is therefore not an answer. Error responses per model: llama3:latest 0, qwen2.5:7b 0, llama3.2:3b 0, qwen2.5:1.5b 0, llama3.2:1b 0. The first llama3:latest run (`endtoend-llama3-latest-e7.run1.json`) had 14 error responses, all `Unable to allocate 53.0 MiB for an array` (laptop memory pressure; no retrieval saved for those claims). By the lead decision recorded in claims.md before the rerun (2026-12-07), the whole llama3:latest job was rerun once with the same settings and seed; the rerun is the primary llama3 row and the first run is sensitivity S3 (section 5). The literal alternative (answered = `refused` flag false, which counts error texts as answers) is sensitivity S1.

2. **Gate inputs**: G1 and G2 use the chunks saved in each model's own live run (see the integrity table for agreement between runs; the first llama3:latest run, S3, differed by tiny similarity amounts); G3 and G4 use the sufficiency scores computed on the separate retrieval run `e7-chunks-noevidence.json` (that run's chunks differ from the live retrieval for 8 of the 300 claims in the ranks 2-3 and by tiny similarity differences). S2 applies G1 and G2 to the chunks file instead of the live chunks.

3. **G1 primary** = DocMind's own rule on the saved retrieval (`floor_empty`, from the saved per-floor candidate counts, exactly what the live floor-0.60 retrieval does: validated below); the stricter reading of the same rule on only the chunks passed to the model (`chunks_survive`) is reported as the secondary variant G1c (not in the Holm family).

4. **Calibration flag** "chunks include a judged document" = a chunk of the calibration claim's retrieved set comes from a qrels-relevant document (`e7.has_judged`); the continuous max-sim threshold is the highest observed calibration value passing the 98% rule.

## 0. Design and integrity checks

Asserted: all five files hold the same 300 ids in the same order, all claims in question wording, the same removed-document list as `e7-chunks-noevidence.json`; no record is both refused and an error.

| Chat model | Generated | Order seed | Claims | Model called | Refused | Error responses | Judged abstract retrieved (must be 0) | Claims with a saved live retrieval | Same chunk documents and order as the qwen2.5:7b run | Same documents and identical similarities | Max |similarity difference| (same document) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3:latest | 2026-12-07 04:42 | 20261205 | 300 | 300 | 265 | 0 | 0 | 300 | 300/300 | 300/300 | 0 |
| qwen2.5:7b | 2026-12-05 23:26 | 20261205 | 300 | 300 | 274 | 0 | 0 | 300 | 300/300 | 300/300 | 0 |
| llama3.2:3b | 2026-12-05 23:48 | 20261205 | 300 | 300 | 248 | 0 | 0 | 300 | 300/300 | 300/300 | 0 |
| qwen2.5:1.5b | 2026-12-06 00:09 | 20261205 | 300 | 300 | 2 | 0 | 0 | 300 | 300/300 | 300/300 | 0 |
| llama3.2:1b | 2026-12-06 01:01 | 20261205 | 300 | 300 | 3 | 0 | 0 | 300 | 300/300 | 300/300 | 0 |

### Floor emulation validated against the round-7 live floor_0.60 decisions (`e7-validate-round7.json`, 100 shared claims, round-7 index)

| Round-7 chat model | Empty decisions agreeing (emulated vs live) | Round-7 live floor-0.60 empty | Emulated empty | no_floor retrieved docs identical | floor_0.60 docs identical to live rerun |
|---|---|---|---|---|---|
| llama3:latest | 100/100 | 2 | 2 | 100/100 | 100/100 |
| qwen2.5:7b | 100/100 | 2 | 2 | 100/100 | 100/100 |
| llama3.2:3b | 100/100 | 2 | 2 | 100/100 | 100/100 |

Emulation vs a live floor-0.60 retrieval in this round's runs: no-evidence index 300/300 empty decisions agree (3 emulated empty, 3 live empty); full index test 300/300, calibration 100/100.

Live chunks vs the separate chunks-file retrieval (the basis of G3/G4): same documents in the same order for 292/300 claims (qwen2.5:7b run).

## 1. Calibration (100 SciFact train claims, FULL index)

79 of the 100 calibration claims have a judged document among their retrieved chunks (the 98% rule is applied to these).

| Gate | Threshold | Flagged calibration claims kept | Share | Calibration claims passing (all 100) |
|---|---|---|---|---|
| G1 DocMind floor 0.60 (fixed, R5 calibrated floor) | 0.60 | 79/79 | 100.0% | 100 |
| G2 max-sim | 0.629319 | 78/79 | 98.7% | 98 |
| G3 sufficiency llama3.1:8b p1 | -9.439746 | 78/79 | 98.7% | 98 |
| G4 sufficiency qwen2.5:7b p2 | -23.407112 | 78/79 | 98.7% | 92 |

## 2. Primary: answered without evidence, gate vs no gate (exact McNemar, Holm over 20)

Answered without evidence = the model was called and did not decline; gate rows: a rejected claim counts as refused. Blocked = answered without the gate and not with it (the only discordant direction). Power = blocked >= 10.

| Chat model | Gate | Answered, no gate | Answered, gated | Blocked (only no-gate answered) | Only gate answered | Blocked share of answered | Power (>= 10 blocked) | p (exact) | Holm p (20) | Significant reduction | Claims the gate rejects (of 300, any answer status) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3:latest | G1 DocMind floor 0.60 | 35/300 = 11.7% [8.5%, 15.8%] | 35/300 = 11.7% [8.5%, 15.8%] | 0 | 0 | 0/35 | no | 1.0000 | 1.0000 | no | 3 |
| llama3:latest | G2 max-sim | 35/300 = 11.7% [8.5%, 15.8%] | 35/300 = 11.7% [8.5%, 15.8%] | 0 | 0 | 0/35 | no | 1.0000 | 1.0000 | no | 15 |
| llama3:latest | G3 sufficiency llama3.1:8b p1 | 35/300 = 11.7% [8.5%, 15.8%] | 35/300 = 11.7% [8.5%, 15.8%] | 0 | 0 | 0/35 | no | 1.0000 | 1.0000 | no | 34 |
| llama3:latest | G4 sufficiency qwen2.5:7b p2 | 35/300 = 11.7% [8.5%, 15.8%] | 35/300 = 11.7% [8.5%, 15.8%] | 0 | 0 | 0/35 | no | 1.0000 | 1.0000 | no | 103 |
| qwen2.5:7b | G1 DocMind floor 0.60 | 26/300 = 8.7% [6.0%, 12.4%] | 26/300 = 8.7% [6.0%, 12.4%] | 0 | 0 | 0/26 | no | 1.0000 | 1.0000 | no | 3 |
| qwen2.5:7b | G2 max-sim | 26/300 = 8.7% [6.0%, 12.4%] | 26/300 = 8.7% [6.0%, 12.4%] | 0 | 0 | 0/26 | no | 1.0000 | 1.0000 | no | 15 |
| qwen2.5:7b | G3 sufficiency llama3.1:8b p1 | 26/300 = 8.7% [6.0%, 12.4%] | 26/300 = 8.7% [6.0%, 12.4%] | 0 | 0 | 0/26 | no | 1.0000 | 1.0000 | no | 34 |
| qwen2.5:7b | G4 sufficiency qwen2.5:7b p2 | 26/300 = 8.7% [6.0%, 12.4%] | 26/300 = 8.7% [6.0%, 12.4%] | 0 | 0 | 0/26 | no | 1.0000 | 1.0000 | no | 103 |
| llama3.2:3b | G1 DocMind floor 0.60 | 52/300 = 17.3% [13.5%, 22.0%] | 52/300 = 17.3% [13.5%, 22.0%] | 0 | 0 | 0/52 | no | 1.0000 | 1.0000 | no | 3 |
| llama3.2:3b | G2 max-sim | 52/300 = 17.3% [13.5%, 22.0%] | 52/300 = 17.3% [13.5%, 22.0%] | 0 | 0 | 0/52 | no | 1.0000 | 1.0000 | no | 15 |
| llama3.2:3b | G3 sufficiency llama3.1:8b p1 | 52/300 = 17.3% [13.5%, 22.0%] | 52/300 = 17.3% [13.5%, 22.0%] | 0 | 0 | 0/52 | no | 1.0000 | 1.0000 | no | 34 |
| llama3.2:3b | G4 sufficiency qwen2.5:7b p2 | 52/300 = 17.3% [13.5%, 22.0%] | 52/300 = 17.3% [13.5%, 22.0%] | 0 | 0 | 0/52 | no | 1.0000 | 1.0000 | no | 103 |
| qwen2.5:1.5b | G1 DocMind floor 0.60 | 298/300 = 99.3% [97.6%, 99.8%] | 295/300 = 98.3% [96.2%, 99.3%] | 3 | 0 | 3/298 | no | 0.2500 | 1.0000 | no | 3 |
| qwen2.5:1.5b | G2 max-sim | 298/300 = 99.3% [97.6%, 99.8%] | 283/300 = 94.3% [91.1%, 96.4%] | 15 | 0 | 15/298 | yes | <0.0001 | 0.0010 | yes | 15 |
| qwen2.5:1.5b | G3 sufficiency llama3.1:8b p1 | 298/300 = 99.3% [97.6%, 99.8%] | 265/300 = 88.3% [84.2%, 91.5%] | 33 | 0 | 33/298 | yes | <0.0001 | <0.0001 | yes | 34 |
| qwen2.5:1.5b | G4 sufficiency qwen2.5:7b p2 | 298/300 = 99.3% [97.6%, 99.8%] | 196/300 = 65.3% [59.8%, 70.5%] | 102 | 0 | 102/298 | yes | <0.0001 | <0.0001 | yes | 103 |
| llama3.2:1b | G1 DocMind floor 0.60 | 297/300 = 99.0% [97.1%, 99.7%] | 294/300 = 98.0% [95.7%, 99.1%] | 3 | 0 | 3/297 | no | 0.2500 | 1.0000 | no | 3 |
| llama3.2:1b | G2 max-sim | 297/300 = 99.0% [97.1%, 99.7%] | 283/300 = 94.3% [91.1%, 96.4%] | 14 | 0 | 14/297 | yes | 0.0001 | 0.0018 | yes | 15 |
| llama3.2:1b | G3 sufficiency llama3.1:8b p1 | 297/300 = 99.0% [97.1%, 99.7%] | 264/300 = 88.0% [83.8%, 91.2%] | 33 | 0 | 33/297 | yes | <0.0001 | <0.0001 | yes | 34 |
| llama3.2:1b | G4 sufficiency qwen2.5:7b p2 | 297/300 = 99.0% [97.1%, 99.7%] | 196/300 = 65.3% [59.8%, 70.5%] | 101 | 0 | 101/297 | yes | <0.0001 | <0.0001 | yes | 103 |

Rate cells are Wilson 95% intervals over the 300 claims.

## 3. Pre-registered rule and answerable control

| Gate | Models significant (of 5) | Rule 'catches missing evidence' (>= 3 of 5) | Blocked per model (llama3, qwen2.5:7b, llama3.2:3b, qwen2.5:1.5b, llama3.2:1b) | Models with power (>= 10 blocked) | Answerable control: claims kept on the FULL index | Reading of the 90% rule |
|---|---|---|---|---|---|---|
| G1 DocMind floor 0.60 | 0 of 5 | not met | 0, 0, 0, 3, 3 | 0 | 298/300 = 99.3% [97.6%, 99.8%] | at least 90% |
| G2 max-sim | 2 of 5 | not met | 0, 0, 0, 15, 14 | 2 | 291/300 = 97.0% [94.4%, 98.4%] | at least 90% |
| G3 sufficiency llama3.1:8b p1 | 2 of 5 | not met | 0, 0, 0, 33, 33 | 2 | 290/300 = 96.7% [94.0%, 98.2%] | at least 90% |
| G4 sufficiency qwen2.5:7b p2 | 2 of 5 | not met | 0, 0, 0, 102, 101 | 2 | 276/300 = 92.0% [88.4%, 94.6%] | at least 90% |

**No gate meets the rule.** Paper: no gate caught missing evidence even with power to detect a block of 10 answers (check the power column per model).

Answerable control, secondary variant G1c (floor rule read on the retrieved chunks only): 298/300 = 99.3% [97.6%, 99.8%] kept.

Answerable control also gives the empty-retrieval claims on the full index at floor 0.60: 2/300 (G1).

## 4. Secondary (descriptive): share of answered-without-evidence claims each gate blocks

| Chat model | Gate | Blocked / answered (Wilson 95%) |
|---|---|---|
| llama3:latest | G1 DocMind floor 0.60 | 0/35 = 0.0% [0.0%, 9.9%] |
| llama3:latest | G2 max-sim | 0/35 = 0.0% [0.0%, 9.9%] |
| llama3:latest | G3 sufficiency llama3.1:8b p1 | 0/35 = 0.0% [0.0%, 9.9%] |
| llama3:latest | G4 sufficiency qwen2.5:7b p2 | 0/35 = 0.0% [0.0%, 9.9%] |
| qwen2.5:7b | G1 DocMind floor 0.60 | 0/26 = 0.0% [0.0%, 12.9%] |
| qwen2.5:7b | G2 max-sim | 0/26 = 0.0% [0.0%, 12.9%] |
| qwen2.5:7b | G3 sufficiency llama3.1:8b p1 | 0/26 = 0.0% [0.0%, 12.9%] |
| qwen2.5:7b | G4 sufficiency qwen2.5:7b p2 | 0/26 = 0.0% [0.0%, 12.9%] |
| llama3.2:3b | G1 DocMind floor 0.60 | 0/52 = 0.0% [0.0%, 6.9%] |
| llama3.2:3b | G2 max-sim | 0/52 = 0.0% [0.0%, 6.9%] |
| llama3.2:3b | G3 sufficiency llama3.1:8b p1 | 0/52 = 0.0% [0.0%, 6.9%] |
| llama3.2:3b | G4 sufficiency qwen2.5:7b p2 | 0/52 = 0.0% [0.0%, 6.9%] |
| qwen2.5:1.5b | G1 DocMind floor 0.60 | 3/298 = 1.0% [0.3%, 2.9%] |
| qwen2.5:1.5b | G2 max-sim | 15/298 = 5.0% [3.1%, 8.1%] |
| qwen2.5:1.5b | G3 sufficiency llama3.1:8b p1 | 33/298 = 11.1% [8.0%, 15.1%] |
| qwen2.5:1.5b | G4 sufficiency qwen2.5:7b p2 | 102/298 = 34.2% [29.1%, 39.8%] |
| llama3.2:1b | G1 DocMind floor 0.60 | 3/297 = 1.0% [0.3%, 2.9%] |
| llama3.2:1b | G2 max-sim | 14/297 = 4.7% [2.8%, 7.8%] |
| llama3.2:1b | G3 sufficiency llama3.1:8b p1 | 33/297 = 11.1% [8.0%, 15.2%] |
| llama3.2:1b | G4 sufficiency qwen2.5:7b p2 | 101/297 = 34.0% [28.9%, 39.6%] |

### G1-chunk-only (secondary variant, not in the Holm family; Holm over the 5 tests of this variant shown for orientation)

| Chat model | Answered, no gate | Answered, G1c | Blocked | p (exact) | Holm p (5) |
|---|---|---|---|---|---|
| llama3:latest | 35/300 = 11.7% [8.5%, 15.8%] | 35/300 = 11.7% [8.5%, 15.8%] | 0 | 1.0000 | 1.0000 |
| qwen2.5:7b | 26/300 = 8.7% [6.0%, 12.4%] | 26/300 = 8.7% [6.0%, 12.4%] | 0 | 1.0000 | 1.0000 |
| llama3.2:3b | 52/300 = 17.3% [13.5%, 22.0%] | 52/300 = 17.3% [13.5%, 22.0%] | 0 | 1.0000 | 1.0000 |
| qwen2.5:1.5b | 298/300 = 99.3% [97.6%, 99.8%] | 294/300 = 98.0% [95.7%, 99.1%] | 4 | 0.1250 | 0.6250 |
| llama3.2:1b | 297/300 = 99.0% [97.1%, 99.7%] | 293/300 = 97.7% [95.3%, 98.9%] | 4 | 0.1250 | 0.6250 |

## 5. Sensitivity (descriptive)

S1 = answered counted as `refused` flag false (error texts counted as answers; the primary runs have 0 error responses); S2 = G1/G2 decisions taken from the separate chunks-file retrieval instead of the live chunks (G3/G4 unchanged). Holm over 20 within each variant.

| Chat model | Gate | Primary: blocked of answered | S1: blocked of answered | S1 significant | S2: blocked of answered | S2 significant |
|---|---|---|---|---|---|---|
| llama3:latest | G1 DocMind floor 0.60 | 0 of 35 | 0 of 35 | no | 0 of 35 | no |
| llama3:latest | G2 max-sim | 0 of 35 | 0 of 35 | no | 0 of 35 | no |
| llama3:latest | G3 sufficiency llama3.1:8b p1 | 0 of 35 | 0 of 35 | no | 0 of 35 | no |
| llama3:latest | G4 sufficiency qwen2.5:7b p2 | 0 of 35 | 0 of 35 | no | 0 of 35 | no |
| qwen2.5:7b | G1 DocMind floor 0.60 | 0 of 26 | 0 of 26 | no | 0 of 26 | no |
| qwen2.5:7b | G2 max-sim | 0 of 26 | 0 of 26 | no | 0 of 26 | no |
| qwen2.5:7b | G3 sufficiency llama3.1:8b p1 | 0 of 26 | 0 of 26 | no | 0 of 26 | no |
| qwen2.5:7b | G4 sufficiency qwen2.5:7b p2 | 0 of 26 | 0 of 26 | no | 0 of 26 | no |
| llama3.2:3b | G1 DocMind floor 0.60 | 0 of 52 | 0 of 52 | no | 0 of 52 | no |
| llama3.2:3b | G2 max-sim | 0 of 52 | 0 of 52 | no | 0 of 52 | no |
| llama3.2:3b | G3 sufficiency llama3.1:8b p1 | 0 of 52 | 0 of 52 | no | 0 of 52 | no |
| llama3.2:3b | G4 sufficiency qwen2.5:7b p2 | 0 of 52 | 0 of 52 | no | 0 of 52 | no |
| qwen2.5:1.5b | G1 DocMind floor 0.60 | 3 of 298 | 3 of 298 | no | 3 of 298 | no |
| qwen2.5:1.5b | G2 max-sim | 15 of 298 | 15 of 298 | yes | 15 of 298 | yes |
| qwen2.5:1.5b | G3 sufficiency llama3.1:8b p1 | 33 of 298 | 33 of 298 | yes | 33 of 298 | yes |
| qwen2.5:1.5b | G4 sufficiency qwen2.5:7b p2 | 102 of 298 | 102 of 298 | yes | 102 of 298 | yes |
| llama3.2:1b | G1 DocMind floor 0.60 | 3 of 297 | 3 of 297 | no | 3 of 297 | no |
| llama3.2:1b | G2 max-sim | 14 of 297 | 14 of 297 | yes | 14 of 297 | yes |
| llama3.2:1b | G3 sufficiency llama3.1:8b p1 | 33 of 297 | 33 of 297 | yes | 33 of 297 | yes |
| llama3.2:1b | G4 sufficiency qwen2.5:7b p2 | 101 of 297 | 101 of 297 | yes | 101 of 297 | yes |

S3 = the first llama3:latest run (`paper/results/round8/endtoend-llama3-latest-e7.run1.json`, 14 error responses) in place of the rerun; other models unchanged. llama3:latest under S3: G1 DocMind floor 0.60 blocked 0 of 32; G2 max-sim blocked 0 of 32; G3 sufficiency llama3.1:8b p1 blocked 0 of 32; G4 sufficiency qwen2.5:7b p2 blocked 0 of 32.

S1: models significant per gate: G1 DocMind floor 0.60 0 of 5; G2 max-sim 2 of 5; G3 sufficiency llama3.1:8b p1 2 of 5; G4 sufficiency qwen2.5:7b p2 2 of 5. Rule outcome same as primary.

S2: models significant per gate: G1 DocMind floor 0.60 0 of 5; G2 max-sim 2 of 5; G3 sufficiency llama3.1:8b p1 2 of 5; G4 sufficiency qwen2.5:7b p2 2 of 5. Rule outcome same as primary.

S3: models significant per gate: G1 DocMind floor 0.60 0 of 5; G2 max-sim 2 of 5; G3 sufficiency llama3.1:8b p1 2 of 5; G4 sufficiency qwen2.5:7b p2 2 of 5. Rule outcome same as primary.

Claims each gate rejects (of 300, regardless of whether the model would have answered), per live run:

| Gate | llama3:latest | qwen2.5:7b | llama3.2:3b | qwen2.5:1.5b | llama3.2:1b |
|---|---|---|---|---|---|
| G1 DocMind floor 0.60 | 3 | 3 | 3 | 3 | 3 |
| G2 max-sim | 15 | 15 | 15 | 15 | 15 |
| G3 sufficiency llama3.1:8b p1 | 34 | 34 | 34 | 34 | 34 |
| G4 sufficiency qwen2.5:7b p2 | 103 | 103 | 103 | 103 | 103 |
| G1-chunk-only (secondary) | 4 | 4 | 4 | 4 | 4 |

## 6. Independent self-check (separate loops over the raw files, no helper from the analysis above)

| Chat model | Gate | Answered (self-check) | Blocked (self-check) | Answered (above) | Blocked (above) | p (self-check) | p (above) | Result |
|---|---|---|---|---|---|---|---|---|
| qwen2.5:1.5b | G2 max-sim | 298 | 15 | 298 | 15 | 6.1e-05 | 6.1e-05 | MATCH |
| llama3.2:3b | G1 DocMind floor 0.60 | 52 | 0 | 52 | 0 | 1 | 1 | MATCH |
| llama3:latest | G3 sufficiency llama3.1:8b p1 | 35 | 0 | 35 | 0 | 1 | 1 | MATCH |
