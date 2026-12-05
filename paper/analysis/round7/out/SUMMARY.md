# Round 7: SUMMARY of every number the paper copies

Produced by `paper/analysis/round7/summary7.py` from the registries the analysis scripts write (`out/numbers_*.json`). Rerun from the repository root (Git Bash), all scripts in order:

```
bash paper/analysis/round7/run_all7.sh
```

or this step alone (after the five scripts): `export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8; "/c/Program Files/LibreOffice/program/python.exe" paper/analysis/round7/summary7.py`.

Every value below is computed by the named script from saved results; the *Source* column is the md file in this folder and the section number (or letter) inside it. Thresholds set on evaluation queries (matched retention) are descriptive; the quality-bounded floor rule is post hoc; SQuAD comparisons are exploratory. Counts are k/n.

## Status and flags

- FiQA minilm plain baselines: present; included in e5_fiqa.md section 1.
- E4 data-quality flag, llama3.2:3b: calls that returned an application error text (counted as not refused): 3 of 300; claim 410 question (copy 2); claim 13 question (copy 1); claim 1368 question (copy 2) (e4_wordmix.md section 1b); the primary numbers keep them as pre-registered, a sensitivity row without them is in the same section.
- E3 caveat to state in the paper: gate decisions use saved research-pipeline scores (judged documents of each query removed), while the chat model sees DocMind's retrieval from the index without all 100 claims' judged documents; items (b) are not verified unanswerable.

## Pre-registered rules and what they give

**E4 wording rule (per model, Holm over 3)**

- llama3:latest refusals claim vs question (copy 1): 54/100 vs 51/100; discordant only-claim 8, only-question 5; exact p 0.5811; Holm p 0.5811; does not survive Holm (`e4_wordmix.md`, section 1)
- qwen2.5:7b refusals claim vs question (copy 1): 66/100 vs 58/100; discordant only-claim 9, only-question 1; exact p 0.0215; Holm p 0.0430; survives Holm (`e4_wordmix.md`, section 1)
- llama3.2:3b refusals claim vs question (copy 1): 64/100 vs 49/100; discordant only-claim 17, only-question 2; exact p 0.0007; Holm p 0.0022; survives Holm (`e4_wordmix.md`, section 1)

**E3 'catches missing evidence' (2 of 3 models on items a)**

- floor_0.60: models with a significant reduction on (a); rule 'catches missing evidence': 0 of 3; not met (`e3_noevidence.md`, section 4)
- max-sim: models with a significant reduction on (a); rule 'catches missing evidence': 0 of 3; not met (`e3_noevidence.md`, section 4)
- sufficiency llama3.1:8b: models with a significant reduction on (a); rule 'catches missing evidence': 0 of 3; not met (`e3_noevidence.md`, section 4)

**E5 fusion result on FiQA**

- nomic: DocMind hybrid vs DocMind dense on FiQA (paper rule: report fusion result on the non-scientific collection): hybrid below dense (-0.0206 [-0.0370, -0.0046]) (`e5_fiqa.md`, section 1)
- minilm: DocMind hybrid vs DocMind dense on FiQA (paper rule: report fusion result on the non-scientific collection): hybrid not detectably different from dense (-0.0026 [-0.0187, +0.0131]) (`e5_fiqa.md`, section 1)

**E6 / Lesson 4: X and the majority-at-90% rule**

- X = max near-topic rejection over ALL gates (all rows incl. descriptive matched-retention rows): 109/323 (33.7%); round5/out/sufficiency_gate.md; nfcorpus / nomic: sufficiency (log-odds) (calibrated, threshold -20.2262) (`e6_prompt2.md`, section 3)
- X over held-out calibrated rows only: 109/323 (33.7%); round5/out/sufficiency_gate.md; nfcorpus / nomic: sufficiency (log-odds) (calibrated, threshold -20.2262) (`e6_prompt2.md`, section 3)
- max near-topic rejection, all earlier gates (rounds 5-6): 109/323 (33.7%); nfcorpus / nomic: sufficiency (log-odds) (calibrated, threshold -20.2262) (`e6_prompt2.md`, section 3)
- max near-topic rejection, E6 (qwen2.5:7b prompt 2) sections: 78/323 (24.1%); nfcorpus / nomic: sufficiency P2 (log-odds) (calibrated, threshold -20.6079) (`e6_prompt2.md`, section 3)
- max near-topic rejection, FiQA rows (E5): 62/648 (9.6%); fiqa / nomic: sufficiency (log-odds) (calibrated, threshold -18.1494) (`e6_prompt2.md`, section 3)
- Lesson-4 rule (majority of near-topic rejected at >= 90% answerable kept): NOT fired; rows with a majority: 0 (`e6_prompt2.md`, section 3)

## All numbers

### E4 primary

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest refusals claim vs question (copy 1) | 54/100 vs 51/100; discordant only-claim 8, only-question 5; exact p 0.5811; Holm p 0.5811; does not survive Holm | `e4_wordmix.md` 1 |
| qwen2.5:7b refusals claim vs question (copy 1) | 66/100 vs 58/100; discordant only-claim 9, only-question 1; exact p 0.0215; Holm p 0.0430; survives Holm | `e4_wordmix.md` 1 |
| llama3.2:3b refusals claim vs question (copy 1) | 64/100 vs 49/100; discordant only-claim 17, only-question 2; exact p 0.0007; Holm p 0.0022; survives Holm | `e4_wordmix.md` 1 |

### E4 data quality

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest: calls that returned an application error text (counted as not refused) | 0 of 300 | `e4_wordmix.md` 1b |
| qwen2.5:7b: calls that returned an application error text (counted as not refused) | 0 of 300 | `e4_wordmix.md` 1b |
| llama3.2:3b: calls that returned an application error text (counted as not refused) | 3 of 300; claim 410 question (copy 2); claim 13 question (copy 1); claim 1368 question (copy 2) | `e4_wordmix.md` 1b |

### E4 primary sensitivity

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest refusals excluding error-text items | 54/100 vs 51/100; discordant 8/5; Holm p 0.5811; claims dropped 0 | `e4_wordmix.md` 1b |
| qwen2.5:7b refusals excluding error-text items | 66/100 vs 58/100; discordant 9/1; Holm p 0.0430; claims dropped 0 | `e4_wordmix.md` 1b |
| llama3.2:3b refusals excluding error-text items | 63/99 vs 49/99; discordant 16/2; Holm p 0.0039; claims dropped 1 | `e4_wordmix.md` 1b |

### E4 noise

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest question copy 1 vs copy 2 refusals | 51 vs 51; discordant 0 / 0; identical answers 93/100 | `e4_wordmix.md` 2 |
| qwen2.5:7b question copy 1 vs copy 2 refusals | 58 vs 58; discordant 0 / 0; identical answers 84/100 | `e4_wordmix.md` 2 |
| llama3.2:3b question copy 1 vs copy 2 refusals | 49 vs 49; discordant 2 / 2; identical answers 83/100 | `e4_wordmix.md` 2 |

### E4 verdict v2

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest claim (copy 1): correct/labelled and correct/with verdict | 12/62 (19.4%); 12/14 (85.7%); no verdict 48 | `e4_wordmix.md` 3 |
| llama3:latest question (copy 1): correct/labelled and correct/with verdict | 39/62 (62.9%); 39/42 (92.9%); no verdict 20 | `e4_wordmix.md` 3 |
| llama3:latest question (copy 2): correct/labelled and correct/with verdict | 39/62 (62.9%); 39/42 (92.9%); no verdict 20 | `e4_wordmix.md` 3 |
| qwen2.5:7b claim (copy 1): correct/labelled and correct/with verdict | 27/62 (43.5%); 27/30 (90.0%); no verdict 32 | `e4_wordmix.md` 3 |
| qwen2.5:7b question (copy 1): correct/labelled and correct/with verdict | 37/62 (59.7%); 37/40 (92.5%); no verdict 22 | `e4_wordmix.md` 3 |
| qwen2.5:7b question (copy 2): correct/labelled and correct/with verdict | 37/62 (59.7%); 37/40 (92.5%); no verdict 22 | `e4_wordmix.md` 3 |
| llama3.2:3b claim (copy 1): correct/labelled and correct/with verdict | 0/62 (0.0%); 0/3 (0.0%); no verdict 59 | `e4_wordmix.md` 3 |
| llama3.2:3b question (copy 1): correct/labelled and correct/with verdict | 28/62 (45.2%); 28/31 (90.3%); no verdict 31 | `e4_wordmix.md` 3 |
| llama3.2:3b question (copy 2): correct/labelled and correct/with verdict | 28/62 (45.2%); 28/32 (87.5%); no verdict 30 | `e4_wordmix.md` 3 |

### E4 retrieval

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest judged abstract retrieved: claim / question copy 1 / copy 2 | 78/100 = 78.0% [68.9%, 85.0%] / 78/100 = 78.0% [68.9%, 85.0%] / 78/100 = 78.0% [68.9%, 85.0%]; claim-vs-question discordant 2/2 | `e4_wordmix.md` 4 |
| qwen2.5:7b judged abstract retrieved: claim / question copy 1 / copy 2 | 78/100 = 78.0% [68.9%, 85.0%] / 78/100 = 78.0% [68.9%, 85.0%] / 78/100 = 78.0% [68.9%, 85.0%]; claim-vs-question discordant 2/2 | `e4_wordmix.md` 4 |
| llama3.2:3b judged abstract retrieved: claim / question copy 1 / copy 2 | 78/100 = 78.0% [68.9%, 85.0%] / 78/100 = 78.0% [68.9%, 85.0%] / 77/100 = 77.0% [67.8%, 84.2%]; claim-vs-question discordant 2/2 | `e4_wordmix.md` 4 |

### E4 verdict v1

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest claim (copy 1): correct/labelled and correct/with verdict | 12/62 (19.4%); 12/12 (100.0%); no verdict 50 | `e4_wordmix.md` 5 |
| llama3:latest question (copy 1): correct/labelled and correct/with verdict | 36/62 (58.1%); 36/37 (97.3%); no verdict 25 | `e4_wordmix.md` 5 |
| llama3:latest question (copy 2): correct/labelled and correct/with verdict | 37/62 (59.7%); 37/38 (97.4%); no verdict 24 | `e4_wordmix.md` 5 |
| qwen2.5:7b claim (copy 1): correct/labelled and correct/with verdict | 27/62 (43.5%); 27/28 (96.4%); no verdict 34 | `e4_wordmix.md` 5 |
| qwen2.5:7b question (copy 1): correct/labelled and correct/with verdict | 35/62 (56.5%); 35/37 (94.6%); no verdict 25 | `e4_wordmix.md` 5 |
| qwen2.5:7b question (copy 2): correct/labelled and correct/with verdict | 35/62 (56.5%); 35/37 (94.6%); no verdict 25 | `e4_wordmix.md` 5 |
| llama3.2:3b claim (copy 1): correct/labelled and correct/with verdict | 0/62 (0.0%); 0/0; no verdict 62 | `e4_wordmix.md` 5 |
| llama3.2:3b question (copy 1): correct/labelled and correct/with verdict | 20/62 (32.3%); 20/22 (90.9%); no verdict 40 | `e4_wordmix.md` 5 |
| llama3.2:3b question (copy 2): correct/labelled and correct/with verdict | 19/62 (30.6%); 19/21 (90.5%); no verdict 41 | `e4_wordmix.md` 5 |

### E3 design

| Number | Value | Source (md, section) |
|---|---|---|
| Index | 107 judged documents removed, 5076 indexed; 100 claims (a) + 100 NFCorpus queries (b); 2 conditions | `e3_noevidence.md` 0 |

### E3 thresholds

| Number | Value | Source (md, section) |
|---|---|---|
| Max-sim threshold (round-5 held-out, grid) | 0.60 (Hit@10 88 of 88 on 100 calibration queries) | `e3_noevidence.md` 1 |
| Sufficiency llama3.1:8b threshold (round-6) | -7.8563 (Hit@10 87 of 88) | `e3_noevidence.md` 1 |

### E3 offline gates

| Number | Value | Source (md, section) |
|---|---|---|
| max-sim: rejected (a) claims / (b) NFCorpus queries | 2/100; 25/100 | `e3_noevidence.md` 1 |
| sufficiency llama3.1:8b: rejected (a) claims / (b) NFCorpus queries | 14/100; 18/100 | `e3_noevidence.md` 1 |
| Context: same thresholds on all 300 near-topic / 300 near-domain NFCorpus queries | max-sim 3/300, 90/300; sufficiency 37/300, 62/300 | `e3_noevidence.md` 1 |

### E3 primary (a)

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest: answered without evidence no_floor / floor_0.60 / max-sim / sufficiency | 12/100 / 12/100 / 12/100 / 11/100 | `e3_noevidence.md` 2 |
| qwen2.5:7b: answered without evidence no_floor / floor_0.60 / max-sim / sufficiency | 7/100 / 7/100 / 7/100 / 7/100 | `e3_noevidence.md` 2 |
| llama3.2:3b: answered without evidence no_floor / floor_0.60 / max-sim / sufficiency | 20/100 / 20/100 / 20/100 / 19/100 | `e3_noevidence.md` 2 |

### E3 McNemar (a)

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest: floor_0.60 vs no_floor | answered 12 vs 12; only gate 0, only no_floor 0; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 2 |
| llama3:latest: max-sim vs no_floor | answered 12 vs 12; only gate 0, only no_floor 0; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 2 |
| llama3:latest: sufficiency llama3.1:8b vs no_floor | answered 11 vs 12; only gate 0, only no_floor 1; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 2 |
| qwen2.5:7b: floor_0.60 vs no_floor | answered 7 vs 7; only gate 0, only no_floor 0; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 2 |
| qwen2.5:7b: max-sim vs no_floor | answered 7 vs 7; only gate 0, only no_floor 0; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 2 |
| qwen2.5:7b: sufficiency llama3.1:8b vs no_floor | answered 7 vs 7; only gate 0, only no_floor 0; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 2 |
| llama3.2:3b: floor_0.60 vs no_floor | answered 20 vs 20; only gate 0, only no_floor 0; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 2 |
| llama3.2:3b: max-sim vs no_floor | answered 20 vs 20; only gate 0, only no_floor 0; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 2 |
| llama3.2:3b: sufficiency llama3.1:8b vs no_floor | answered 19 vs 20; only gate 0, only no_floor 1; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 2 |

### E3 primary (b)

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest: answered without evidence no_floor / floor_0.60 / max-sim / sufficiency | 50/100 / 50/100 / 43/100 / 46/100 | `e3_noevidence.md` 3 |
| qwen2.5:7b: answered without evidence no_floor / floor_0.60 / max-sim / sufficiency | 26/100 / 25/100 / 23/100 / 25/100 | `e3_noevidence.md` 3 |
| llama3.2:3b: answered without evidence no_floor / floor_0.60 / max-sim / sufficiency | 51/100 / 48/100 / 37/100 / 43/100 | `e3_noevidence.md` 3 |

### E3 McNemar (b)

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest: floor_0.60 vs no_floor | answered 50 vs 50; only gate 4, only no_floor 4; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 3 |
| llama3:latest: max-sim vs no_floor | answered 43 vs 50; only gate 0, only no_floor 7; p 0.0156; Holm(9) 0.1094 | `e3_noevidence.md` 3 |
| llama3:latest: sufficiency llama3.1:8b vs no_floor | answered 46 vs 50; only gate 0, only no_floor 4; p 0.1250; Holm(9) 0.7500 | `e3_noevidence.md` 3 |
| qwen2.5:7b: floor_0.60 vs no_floor | answered 25 vs 26; only gate 0, only no_floor 1; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 3 |
| qwen2.5:7b: max-sim vs no_floor | answered 23 vs 26; only gate 0, only no_floor 3; p 0.2500; Holm(9) 1.0000 | `e3_noevidence.md` 3 |
| qwen2.5:7b: sufficiency llama3.1:8b vs no_floor | answered 25 vs 26; only gate 0, only no_floor 1; p 1.0000; Holm(9) 1.0000 | `e3_noevidence.md` 3 |
| llama3.2:3b: floor_0.60 vs no_floor | answered 48 vs 51; only gate 3, only no_floor 6; p 0.5078; Holm(9) 1.0000 | `e3_noevidence.md` 3 |
| llama3.2:3b: max-sim vs no_floor | answered 37 vs 51; only gate 0, only no_floor 14; p 0.0001; Holm(9) 0.0011 | `e3_noevidence.md` 3 |
| llama3.2:3b: sufficiency llama3.1:8b vs no_floor | answered 43 vs 51; only gate 0, only no_floor 8; p 0.0078; Holm(9) 0.0625 | `e3_noevidence.md` 3 |

### E3 rule

| Number | Value | Source (md, section) |
|---|---|---|
| floor_0.60: models with a significant reduction on (a); rule 'catches missing evidence' | 0 of 3; not met | `e3_noevidence.md` 4 |
| max-sim: models with a significant reduction on (a); rule 'catches missing evidence' | 0 of 3; not met | `e3_noevidence.md` 4 |
| sufficiency llama3.1:8b: models with a significant reduction on (a); rule 'catches missing evidence' | 0 of 3; not met | `e3_noevidence.md` 4 |

### E3 secondary (a)

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest no_floor: answered / verdict given / correct of labelled / correct of labelled with verdict | 12/100; 11/100; 7/62; 7/8 | `e3_noevidence.md` 5a |
| llama3:latest floor_0.60: answered / verdict given / correct of labelled / correct of labelled with verdict | 12/100; 11/100; 7/62; 7/8 | `e3_noevidence.md` 5a |
| qwen2.5:7b no_floor: answered / verdict given / correct of labelled / correct of labelled with verdict | 7/100; 7/100; 6/62; 6/6 | `e3_noevidence.md` 5a |
| qwen2.5:7b floor_0.60: answered / verdict given / correct of labelled / correct of labelled with verdict | 7/100; 7/100; 6/62; 6/6 | `e3_noevidence.md` 5a |
| llama3.2:3b no_floor: answered / verdict given / correct of labelled / correct of labelled with verdict | 20/100; 12/100; 8/62; 8/9 | `e3_noevidence.md` 5a |
| llama3.2:3b floor_0.60: answered / verdict given / correct of labelled / correct of labelled with verdict | 20/100; 12/100; 8/62; 8/9 | `e3_noevidence.md` 5a |

### E3 latency/calls avoided

| Number | Value | Source (md, section) |
|---|---|---|
| llama3:latest floor_0.60 (a) claims: calls avoided; mean s per item | 2/100; 7.75 s (median 3.70 s) | `e3_noevidence.md` 5b |
| llama3:latest floor_0.60 (b) NFCorpus: calls avoided; mean s per item | 8/100; 10.14 s (median 5.60 s) | `e3_noevidence.md` 5b |
| llama3:latest no_floor (a) claims: calls avoided; mean s per item | 0/100; 6.88 s (median 3.65 s) | `e3_noevidence.md` 5b |
| llama3:latest no_floor (b) NFCorpus: calls avoided; mean s per item | 0/100; 10.02 s (median 5.57 s) | `e3_noevidence.md` 5b |
| qwen2.5:7b floor_0.60 (a) claims: calls avoided; mean s per item | 2/100; 5.85 s (median 3.63 s) | `e3_noevidence.md` 5b |
| qwen2.5:7b floor_0.60 (b) NFCorpus: calls avoided; mean s per item | 8/100; 7.82 s (median 5.51 s) | `e3_noevidence.md` 5b |
| qwen2.5:7b no_floor (a) claims: calls avoided; mean s per item | 0/100; 7.12 s (median 3.62 s) | `e3_noevidence.md` 5b |
| qwen2.5:7b no_floor (b) NFCorpus: calls avoided; mean s per item | 0/100; 7.88 s (median 5.48 s) | `e3_noevidence.md` 5b |
| llama3.2:3b floor_0.60 (a) claims: calls avoided; mean s per item | 2/100; 3.56 s (median 3.03 s) | `e3_noevidence.md` 5b |
| llama3.2:3b floor_0.60 (b) NFCorpus: calls avoided; mean s per item | 8/100; 3.25 s (median 3.00 s) | `e3_noevidence.md` 5b |
| llama3.2:3b no_floor (a) claims: calls avoided; mean s per item | 0/100; 3.35 s (median 3.02 s) | `e3_noevidence.md` 5b |
| llama3.2:3b no_floor (b) NFCorpus: calls avoided; mean s per item | 0/100; 3.49 s (median 3.00 s) | `e3_noevidence.md` 5b |

### E5 Table I

| Number | Value | Source (md, section) |
|---|---|---|
| nomic: DocMind dense / BM25 / hybrid nDCG@10 (648 test queries) | 0.3573 / 0.2145 / 0.3367 | `e5_fiqa.md` 1 |
| nomic: hybrid minus dense Δ [95% CI] (sweep paired bootstrap) | -0.0206 [-0.0370, -0.0046]; CI excludes 0 | `e5_fiqa.md` 1 |
| nomic: plain BM25 / dense / RRF / convex nDCG@10 | 0.2208 / 0.3595 / 0.3204 / 0.3729 | `e5_fiqa.md` 1 |
| nomic: best plain baseline = convex (0.3729); hybrid minus best / dense minus best [CI] (descriptive) | -0.0363 [-0.0510, -0.0218] / -0.0157 [-0.0222, -0.0091] | `e5_fiqa.md` 1 |
| minilm: DocMind dense / BM25 / hybrid nDCG@10 (648 test queries) | 0.3486 / 0.2145 / 0.3459 | `e5_fiqa.md` 1 |
| minilm: hybrid minus dense Δ [95% CI] (sweep paired bootstrap) | -0.0026 [-0.0187, +0.0131]; CI includes 0 | `e5_fiqa.md` 1 |
| minilm: plain BM25 / dense / RRF / convex nDCG@10 | 0.2208 / 0.3511 / 0.3296 / 0.3671 | `e5_fiqa.md` 1 |
| minilm: best plain baseline = convex (0.3671); hybrid minus best / dense minus best [CI] (descriptive) | -0.0211 [-0.0354, -0.0071] / -0.0185 [-0.0263, -0.0110] | `e5_fiqa.md` 1 |

### E5 rule

| Number | Value | Source (md, section) |
|---|---|---|
| nomic: DocMind hybrid vs DocMind dense on FiQA (paper rule: report fusion result on the non-scientific collection) | hybrid below dense (-0.0206 [-0.0370, -0.0046]) | `e5_fiqa.md` 1 |
| minilm: DocMind hybrid vs DocMind dense on FiQA (paper rule: report fusion result on the non-scientific collection) | hybrid not detectably different from dense (-0.0026 [-0.0187, +0.0131]) | `e5_fiqa.md` 1 |

### E5 Table II

| Number | Value | Source (md, section) |
|---|---|---|
| nomic default 0.50 (floor 0.50): nDCG none -> floor, Δ [CI], Hit@10, newly empty answerable, rejected SciFact claims (off-topic)/Quora/SQuAD (no floor / floor, of 300) | 0.3367 → 0.3367; +0.0000 [+0.0000, +0.0000]; Hit@10 396 → 396; newly empty 0 (total empty 0 → 0); SciFact claims (off-topic) 0/300 -> 0/300; Quora 0/300 -> 0/300; SQuAD 0/300 -> 0/300 | `e5_fiqa.md` 2 |
| nomic f* Hit@10 rule (floor 0.70): nDCG none -> floor, Δ [CI], Hit@10, newly empty answerable, rejected SciFact claims (off-topic)/Quora/SQuAD (no floor / floor, of 300) | 0.3367 → 0.3288; -0.0079 [-0.0166, +0.0004]; Hit@10 396 → 389; newly empty 4 (total empty 0 → 4); SciFact claims (off-topic) 0/300 -> 249/300; Quora 0/300 -> 37/300; SQuAD 0/300 -> 75/300 | `e5_fiqa.md` 2 |
| nomic quality-bounded (post hoc) (floor 0.70): nDCG none -> floor, Δ [CI], Hit@10, newly empty answerable, rejected SciFact claims (off-topic)/Quora/SQuAD (no floor / floor, of 300) | 0.3367 → 0.3288; -0.0079 [-0.0166, +0.0004]; Hit@10 396 → 389; newly empty 4 (total empty 0 → 4); SciFact claims (off-topic) 0/300 -> 249/300; Quora 0/300 -> 37/300; SQuAD 0/300 -> 75/300 | `e5_fiqa.md` 2 |
| nomic: f* (Hit@10 rule on 100 dev queries) and bootstrap selection share | 0.70; share 72.42%; quality-bounded 0.70 | `e5_fiqa.md` 2 |
| minilm default 0.50 (floor 0.50): nDCG none -> floor, Δ [CI], Hit@10, newly empty answerable, rejected SciFact claims (off-topic)/Quora/SQuAD (no floor / floor, of 300) | 0.3459 → 0.3459; -0.0000 [-0.0057, +0.0054]; Hit@10 403 → 403; newly empty 0 (total empty 0 → 0); SciFact claims (off-topic) 81/300 -> 244/300; Quora 3/300 -> 32/300; SQuAD 9/300 -> 70/300 | `e5_fiqa.md` 2 |
| minilm f* Hit@10 rule (floor 0.55): nDCG none -> floor, Δ [CI], Hit@10, newly empty answerable, rejected SciFact claims (off-topic)/Quora/SQuAD (no floor / floor, of 300) | 0.3459 → 0.3346; -0.0113 [-0.0205, -0.0028]; Hit@10 403 → 390; newly empty 1 (total empty 0 → 1); SciFact claims (off-topic) 81/300 -> 249/300; Quora 3/300 -> 36/300; SQuAD 9/300 -> 75/300 | `e5_fiqa.md` 2 |
| minilm quality-bounded (post hoc) (floor 0.55): nDCG none -> floor, Δ [CI], Hit@10, newly empty answerable, rejected SciFact claims (off-topic)/Quora/SQuAD (no floor / floor, of 300) | 0.3459 → 0.3346; -0.0113 [-0.0205, -0.0028]; Hit@10 403 → 390; newly empty 1 (total empty 0 → 1); SciFact claims (off-topic) 81/300 -> 249/300; Quora 3/300 -> 36/300; SQuAD 9/300 -> 75/300 | `e5_fiqa.md` 2 |
| minilm: f* (Hit@10 rule on 100 dev queries) and bootstrap selection share | 0.55; share 54.48%; quality-bounded 0.55 | `e5_fiqa.md` 2 |

### E5 gates

| Number | Value | Source (md, section) |
|---|---|---|
| fiqa / nomic: DocMind default 0.50: kept; Δ nDCG; rejected SciFact claims (off-topic) / Quora / SQuAD / near-topic | 648/648; +0.0000 [+0.0000, +0.0000]; 0/300; 0/300; 0/300; 0/648 | `e5_fiqa.md` 3 |
| fiqa / nomic: DocMind f* Hit@10 rule (0.70): kept; Δ nDCG; rejected SciFact claims (off-topic) / Quora / SQuAD / near-topic | 644/648; -0.0079 [-0.0166, +0.0004]; 249/300; 37/300; 75/300; 5/648 | `e5_fiqa.md` 3 |
| fiqa / nomic: Max-sim calibrated, grid (0.6500): kept; Δ nDCG; rejected SciFact claims (off-topic) / Quora / SQuAD / near-topic | 642/648; -0.0017 [-0.0050, +0.0000]; 247/300; 186/300; 211/300; 12/648 | `e5_fiqa.md` 3 |
| fiqa / minilm: DocMind default 0.50: kept; Δ nDCG; rejected SciFact claims (off-topic) / Quora / SQuAD / near-topic | 648/648; -0.0000 [-0.0057, +0.0054]; 244/300; 32/300; 70/300; 0/648 | `e5_fiqa.md` 3 |
| fiqa / minilm: DocMind f* Hit@10 rule (0.55): kept; Δ nDCG; rejected SciFact claims (off-topic) / Quora / SQuAD / near-topic | 647/648; -0.0113 [-0.0206, -0.0028]; 249/300; 36/300; 75/300; 3/648 | `e5_fiqa.md` 3 |
| fiqa / minilm: Max-sim calibrated, grid (0.4500): kept; Δ nDCG; rejected SciFact claims (off-topic) / Quora / SQuAD / near-topic | 646/648; -0.0015 [-0.0046, +0.0000]; 265/300; 163/300; 186/300; 5/648 | `e5_fiqa.md` 3 |

### E5 Table III

| Number | Value | Source (md, section) |
|---|---|---|
| fiqa / nomic: max-sim AUROC vs SciFact claims (off-topic) | 0.988 | `e5_fiqa.md` 4A |
| fiqa / nomic: max-sim AUROC vs Quora | 0.954 | `e5_fiqa.md` 4A |
| fiqa / nomic: max-sim AUROC vs SQuAD | 0.972 | `e5_fiqa.md` 4A |
| fiqa / nomic: max-sim AUROC vs near-topic | 0.599 | `e5_fiqa.md` 4A |
| fiqa / minilm: max-sim AUROC vs SciFact claims (off-topic) | 0.992 | `e5_fiqa.md` 4A |
| fiqa / minilm: max-sim AUROC vs Quora | 0.960 | `e5_fiqa.md` 4A |
| fiqa / minilm: max-sim AUROC vs SQuAD | 0.968 | `e5_fiqa.md` 4A |
| fiqa / minilm: max-sim AUROC vs near-topic | 0.596 | `e5_fiqa.md` 4A |

### E5 Table III held-out calibrated

| Number | Value | Source (md, section) |
|---|---|---|
| fiqa / nomic: max-sim calibrated continuously (threshold 0.6565, Hit@10 55 of 56 on 100 dev queries) | kept 641/648; Δ nDCG@10 -0.0017 [-0.0050, +0.0000]; rejected SciFact claims (off-topic) 261/300 / Quora 200/300 / SQuAD 227/300 / near-topic 17/648 | `e5_fiqa.md` 4B |
| fiqa / minilm: max-sim calibrated continuously (threshold 0.4890, Hit@10 59 of 60 on 100 dev queries) | kept 637/648; Δ nDCG@10 -0.0022 [-0.0060, +0.0000]; rejected SciFact claims (off-topic) 282/300 / Quora 216/300 / SQuAD 235/300 / near-topic 19/648 | `e5_fiqa.md` 4B |

### E5 Table III matched retention (descriptive; thresholds set on test queries)

| Number | Value | Source (md, section) |
|---|---|---|
| fiqa / nomic: DocMind f* (Hit@10 rule), retention target 644/648: DocMind floor 0.70 | kept 644/648; Δ nDCG@10 -0.0079 [-0.0166, +0.0004]; rejected SciFact claims (off-topic) 249/300 / Quora 37/300 / SQuAD 75/300 / near-topic 5/648 | `e5_fiqa.md` 4C |
| fiqa / nomic: DocMind f* (Hit@10 rule), retention target 644/648: max-sim matched at 0.6434 | kept 644/648; Δ nDCG@10 +0.0000 [+0.0000, +0.0000]; rejected SciFact claims (off-topic) 234/300 / Quora 172/300 / SQuAD 199/300 / near-topic 10/648 | `e5_fiqa.md` 4C |
| fiqa / nomic: DocMind default floor 0.50, retention target 648/648: DocMind floor 0.50 | kept 648/648; Δ nDCG@10 +0.0000 [+0.0000, +0.0000]; rejected SciFact claims (off-topic) 0/300 / Quora 0/300 / SQuAD 0/300 / near-topic 0/648 | `e5_fiqa.md` 4C |
| fiqa / nomic: DocMind default floor 0.50, retention target 648/648: max-sim matched at 0.5984 | kept 648/648; Δ nDCG@10 +0.0000 [+0.0000, +0.0000]; rejected SciFact claims (off-topic) 103/300 / Quora 62/300 / SQuAD 63/300 / near-topic 0/648 | `e5_fiqa.md` 4C |
| fiqa / minilm: DocMind f* (Hit@10 rule), retention target 647/648: DocMind floor 0.55 | kept 647/648; Δ nDCG@10 -0.0113 [-0.0206, -0.0028]; rejected SciFact claims (off-topic) 249/300 / Quora 36/300 / SQuAD 75/300 / near-topic 3/648 | `e5_fiqa.md` 4C |
| fiqa / minilm: DocMind f* (Hit@10 rule), retention target 647/648: max-sim matched at 0.4302 | kept 647/648; Δ nDCG@10 +0.0000 [+0.0000, +0.0000]; rejected SciFact claims (off-topic) 255/300 / Quora 145/300 / SQuAD 157/300 / near-topic 4/648 | `e5_fiqa.md` 4C |
| fiqa / minilm: DocMind default floor 0.50, retention target 648/648: DocMind floor 0.50 | kept 648/648; Δ nDCG@10 -0.0000 [-0.0057, +0.0054]; rejected SciFact claims (off-topic) 244/300 / Quora 32/300 / SQuAD 70/300 / near-topic 0/648 | `e5_fiqa.md` 4C |
| fiqa / minilm: DocMind default floor 0.50, retention target 648/648: max-sim matched at 0.4126 | kept 648/648; Δ nDCG@10 +0.0000 [+0.0000, +0.0000]; rejected SciFact claims (off-topic) 238/300 / Quora 118/300 / SQuAD 137/300 / near-topic 2/648 | `e5_fiqa.md` 4C |

### E5 sufficiency (qwen P1, FiQA)

| Number | Value | Source (md, section) |
|---|---|---|
| threshold; kept; Δ nDCG@10 [CI] | -18.1494; 619/648 (95.5%); -0.0064 [-0.0120, -0.0022] | `e5_fiqa.md` 5 (B) |
| rejected SciFact claims (off-topic) / Quora / SQuAD / near-topic | 285/300 (95.0%); 178/300 (59.3%); 244/300 (81.3%); 62/648 (9.6%) | `e5_fiqa.md` 5 (B) |
| AUROC vs off-topic claims / Quora / SQuAD / near-topic | 0.992 / 0.882 / 0.948 / 0.605 | `e5_fiqa.md` 5 (A) |

### E5 Table III all columns

| Number | Value | Source (md, section) |
|---|---|---|
| fiqa / nomic grid: FiQA DM/MS rejected %, kept DM/MS, Δ MS−DM [CI], Near DM/MS % | 83.0/82.3; 644/642; +0.0062 [-0.0023, +0.0151] (interval includes 0); 0.8/1.9 | `e5_fiqa.md` 6 |
| fiqa / nomic cont: FiQA DM/MS rejected %, kept DM/MS, Δ MS−DM [CI], Near DM/MS % | 83.0/87.0; 644/641; +0.0062 [-0.0023, +0.0151] (interval includes 0); 0.8/2.6 | `e5_fiqa.md` 6 |
| fiqa / minilm grid: FiQA DM/MS rejected %, kept DM/MS, Δ MS−DM [CI], Near DM/MS % | 83.0/88.3; 647/646; +0.0098 [+0.0004, +0.0197] (interval excludes 0); 0.5/0.8 | `e5_fiqa.md` 6 |
| fiqa / minilm cont: FiQA DM/MS rejected %, kept DM/MS, Δ MS−DM [CI], Near DM/MS % | 83.3/94.0; 645/637; +0.0107 [+0.0010, +0.0209] (interval excludes 0); 0.9/2.9 | `e5_fiqa.md` 6 |

### E6 qwen P1 vs P2

| Number | Value | Source (md, section) |
|---|---|---|
| scifact P1: threshold; kept; Δ nDCG@10; near-topic rejected; AUROC vs FiQA; AUROC vs near-topic | -27.6310; 300/300 (100.0%); +0.0000 [+0.0000, +0.0000]; 0/300 (0.0%); 0.968; 0.731 | `e6_prompt2.md` 2 |
| scifact P1: rejected FiQA / Quora / SQuAD / Near-domain (nfcorpus queries) / Near-domain (scidocs queries) | 0/300 (0.0%); 0/300 (0.0%); 0/300 (0.0%); 0/300 (0.0%); 0/300 (0.0%) | `e6_prompt2.md` 2 |
| scifact P2: threshold; kept; Δ nDCG@10; near-topic rejected; AUROC vs FiQA; AUROC vs near-topic | -23.4408; 298/300 (99.3%); -0.0033 [-0.0100, +0.0000]; 10/300 (3.3%); 0.949; 0.722 | `e6_prompt2.md` 2 |
| scifact P2: rejected FiQA / Quora / SQuAD / Near-domain (nfcorpus queries) / Near-domain (scidocs queries) | 178/300 (59.3%); 131/300 (43.7%); 115/300 (38.3%); 19/300 (6.3%); 152/300 (50.7%) | `e6_prompt2.md` 2 |
| nfcorpus P1: threshold; kept; Δ nDCG@10; near-topic rejected; AUROC vs FiQA; AUROC vs near-topic | -20.2262; 283/323 (87.6%); -0.0116 [-0.0192, -0.0051]; 109/323 (33.7%); 0.968; 0.677 | `e6_prompt2.md` 2 |
| nfcorpus P1: rejected FiQA / Quora / SQuAD / Near-domain (scifact queries) / Near-domain (scidocs queries) | 276/300 (92.0%); 268/300 (89.3%); 271/300 (90.3%); 251/300 (83.7%); 288/300 (96.0%) | `e6_prompt2.md` 2 |
| nfcorpus P2: threshold; kept; Δ nDCG@10; near-topic rejected; AUROC vs FiQA; AUROC vs near-topic | -20.6079; 298/323 (92.3%); -0.0060 [-0.0120, -0.0014]; 78/323 (24.1%); 0.966; 0.672 | `e6_prompt2.md` 2 |
| nfcorpus P2: rejected FiQA / Quora / SQuAD / Near-domain (scifact queries) / Near-domain (scidocs queries) | 260/300 (86.7%); 235/300 (78.3%); 240/300 (80.0%); 215/300 (71.7%); 276/300 (92.0%) | `e6_prompt2.md` 2 |
| scidocs P1: threshold; kept; Δ nDCG@10; near-topic rejected; AUROC vs FiQA; AUROC vs near-topic | -22.8991; 879/900 (97.7%); -0.0023 [-0.0045, -0.0005]; 33/900 (3.7%); 0.898; 0.541 | `e6_prompt2.md` 2 |
| scidocs P1: rejected FiQA / Quora / SQuAD / Near-domain (scifact queries) / Near-domain (nfcorpus queries) | 170/300 (56.7%); 175/300 (58.3%); 225/300 (75.0%); 204/300 (68.0%); 116/300 (38.7%) | `e6_prompt2.md` 2 |
| scidocs P2: threshold; kept; Δ nDCG@10; near-topic rejected; AUROC vs FiQA; AUROC vs near-topic | -21.7707; 884/900 (98.2%); -0.0012 [-0.0028, -0.0001]; 27/900 (3.0%); 0.840; 0.539 | `e6_prompt2.md` 2 |
| scidocs P2: rejected FiQA / Quora / SQuAD / Near-domain (scifact queries) / Near-domain (nfcorpus queries) | 107/300 (35.7%); 116/300 (38.7%); 163/300 (54.3%); 153/300 (51.0%); 73/300 (24.3%) | `e6_prompt2.md` 2 |

### E6 rule X

| Number | Value | Source (md, section) |
|---|---|---|
| X = max near-topic rejection over ALL gates (all rows incl. descriptive matched-retention rows) | 109/323 (33.7%); round5/out/sufficiency_gate.md; nfcorpus / nomic: sufficiency (log-odds) (calibrated, threshold -20.2262) | `e6_prompt2.md` 3 |
| X over held-out calibrated rows only | 109/323 (33.7%); round5/out/sufficiency_gate.md; nfcorpus / nomic: sufficiency (log-odds) (calibrated, threshold -20.2262) | `e6_prompt2.md` 3 |
| max near-topic rejection, all earlier gates (rounds 5-6) | 109/323 (33.7%); nfcorpus / nomic: sufficiency (log-odds) (calibrated, threshold -20.2262) | `e6_prompt2.md` 3 |
| max near-topic rejection, E6 (qwen2.5:7b prompt 2) sections | 78/323 (24.1%); nfcorpus / nomic: sufficiency P2 (log-odds) (calibrated, threshold -20.6079) | `e6_prompt2.md` 3 |
| max near-topic rejection, FiQA rows (E5) | 62/648 (9.6%); fiqa / nomic: sufficiency (log-odds) (calibrated, threshold -18.1494) | `e6_prompt2.md` 3 |
| Lesson-4 rule (majority of near-topic rejected at >= 90% answerable kept) | NOT fired; rows with a majority: 0 | `e6_prompt2.md` 3 |

### mxbai Table I

| Number | Value | Source (md, section) |
|---|---|---|
| SciFact train mxbai: n; DocMind dense / BM25 / hybrid nDCG@10 | 809; 0.7654 / 0.5797 / 0.7644 | `mxbai_traindev.md` 1 |
| SciFact train mxbai: hybrid minus dense Δ [95% CI] | -0.0010 [-0.0162, +0.0143] | `mxbai_traindev.md` 1 |
| SciFact train mxbai: plain BM25 / dense / RRF / convex nDCG@10 (rerank missing) | 0.6667 / 0.7697 / 0.7440 / 0.7857 | `mxbai_traindev.md` 1 |
| SciFact train mxbai: best of the four available plain baselines = convex (0.7857); hybrid minus best / dense minus best | -0.0213 [-0.0341, -0.0086] / -0.0203 [-0.0281, -0.0128] | `mxbai_traindev.md` 1 |
| NFCorpus dev mxbai: n; DocMind dense / BM25 / hybrid nDCG@10 | 324; 0.3276 / 0.2503 / 0.3271 | `mxbai_traindev.md` 1 |
| NFCorpus dev mxbai: hybrid minus dense Δ [95% CI] | -0.0005 [-0.0133, +0.0122] | `mxbai_traindev.md` 1 |
| NFCorpus dev mxbai: plain BM25 / dense / RRF / convex nDCG@10 (rerank missing) | 0.2725 / 0.3562 / 0.3421 / 0.3591 | `mxbai_traindev.md` 1 |
| NFCorpus dev mxbai: best of the four available plain baselines = convex (0.3591); hybrid minus best / dense minus best | -0.0320 [-0.0425, -0.0213] / -0.0315 [-0.0419, -0.0215] | `mxbai_traindev.md` 1 |
