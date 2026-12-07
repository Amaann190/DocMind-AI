# Round-8 timing samples (Builder A jobs: E7, E9, E10)

Measured 2026-12-05 on the RTX 4050 / CPU laptop. Builder B ran GPU samples at the same time for part of the session, so the first, contaminated
chat sample (`e7-chat-sample-*.json`, 20-40 s per claim for the 7B models) is superseded by `e7-chat-sample2-*.json` and by the round-7
per-claim means (`paper/results/round7/endtoend-*-noevidence.json`, no_floor SciFact claims in question form). "Cool minutes" = steady-state
per-call time from the samples (first call, which loads the model, excluded; model load added once) times the call count. Heat pauses are extra.

| Job | Line | Calls / work | Measured per unit | Est. cool minutes |
|---|---|---|---|---|
| e7-chunks-noevidence | GPU | index 4,900 docs + 300 queries x 3 retrievals (no floor, live 0.60, live 0.50) | index 173-316 s (nomic, GPU); 1.4 s per query (30-query sample on the full index) | 11 |
| e7-chunks-full | GPU | index 5,183 docs + 400 queries (300 test + 100 calibration) | index 213 s; 1.4 s per query | 13 |
| e7-validate-round7 | GPU | index 5,076 docs + 100 claims (already run in full: 289 s) | 289 s measured | 5 (result exists, job is skipped) |
| endtoend-llama3-latest-e7 | GPU | 300 claims, no floor | 6.9 s per claim (round 7, same wording and path); sample 2: 4.8 s after first call; index 4 min | 38 |
| endtoend-qwen2.5-7b-e7 | GPU | 300 claims | 7.1 s (round 7); sample 2: 7.5 s | 40 |
| endtoend-llama3.2-3b-e7 | GPU | 300 claims | 3.35 s (round 7); sample 1: 4.1 s | 21 |
| endtoend-qwen2.5-1.5b-e7 | GPU | 300 claims | 4.2 s (sample 1, 5 claims, answers all five) | 25 |
| endtoend-llama3.2-1b-e7 | GPU | 300 claims | 4.0 s (sample 1) | 24 |
| e7-sufficiency-llama3.1-8b-p1 | GPU | 700 calls (300 + 300 + 100; some chunk sets empty = no call) | 2.7 s per call (8-call sample, ~650 prompt tokens), 11.8 s first call | 33 |
| e7-sufficiency-qwen2.5-7b-p2 | GPU | 700 calls | 2.7 s per call (8-call sample), 13.3 s first call | 33 |
| judge-scifact-qwen3-8b | GPU | 300 near-topic + 100 validation = 400 calls | about 2.3 s per call (prompts 1.0-2.6k tokens, reply one word, `think: false`, no truncation) | 16 |
| judge-scifact-gemma3-4b | GPU | 400 calls | about 0.85 s per call when the GPU is not shared (spikes to 28 s while Builder B used it) | 7 |
| judge-nfcorpus-qwen3-8b / gemma3-4b | GPU | 323 + 100 = 423 calls | 2.3 s / 0.85 s | 17 / 7 |
| judge-scidocs-qwen3-8b / gemma3-4b | GPU | 900 + 100 = 1,000 calls | 2.3 s / 0.85 s | 39 / 15 |
| judge-fiqa-qwen3-8b / gemma3-4b | GPU | 648 + 100 = 748 calls | 2.3 s / 0.85 s (FiQA documents are shorter, so probably less) | 29 / 11 |
| e10-fiqa-nomic-embed-text-latest | GPU (embeddings) + CPU (cross-encoder) | FiQA index 57,638 docs; 300 SciFact-train claims through round4 retrieval; plain candidates for 748 queries; 37,400 cross-encoder pairs | index 1,496-1,574 s and 3.0 s per plain-candidate query (round-7 logs, same functions); 4 min for 300 queries (round-7 off-topic group); cross-encoder 16.9 pairs/s (1,000 pairs in 59 s, 6,000-doc smoke run) | 105 |
| e10-ce-gate-fiqa-nomic | CPU | 1,648 queries, 16,480 pairs | 9.8-16.9 pairs/s (first measured under load, later clean) | 18 |
| e10-ce-gate-fiqa-all-minilm-latest | CPU | 1,648 queries, 14,079 pairs | same rate | 16 |
| e10-fiqa-all-minilm-latest | CPU, after the GPU line | FiQA index on the CPU server (960 s in round 7); same steps as nomic | 2.2 s per plain-candidate query (round 7) | 85 |

Totals (Builder A jobs only, cool): GPU line about 243 min for E7 + 183 min for the E9 judges (qwen3 about 99 min, gemma3 about 40 min plus model loads
and the qwen3/gemma3 swaps) + 105 min for E10 = about 530 min (8.8 h); CPU line about 34 min; CPU-after line about 85 min.
Builder B's jobs (E8) come on top.

Sample files in this folder: `e7-chunks-noevidence-sample.json`, `e7-chunks-full-sample.json`, `e7-chat-sample*.json`, `e7-sufficiency-sample-*.jsonl`,
`judge-*.jsonl`, `judge-sample.log`, `e10-ce-gate-sample.log`, `ce-gate-fiqa-nomic.jsonl`, `e10-rerank-fiqa-all-minilm-latest.json` (6,000-document smoke run:
nDCG values meaningless), `e10-scifact-train-fiqa-all-minilm-latest.json`, `e7-validate-round7-sample.json`, `*.log`.

## Checks made during the samples
* Chat runs retrieve the same chunks as the chunk job: 5/5 claims identical (documents and text) for all five chat models against `e7-chunks-noevidence-sample.json`.
* Floor emulation vs DocMind's real floor retrieval (re-run on the same index): empty decision 8/8 (0.60 and 0.50), documents 8/8; full index 60/60; round-7 setting 100/100 (documents 97/98 at 0.60, one budget-ordering difference).
* qwen3:8b with `think: false`: all 16 replies were the single word Yes or No, no thinking text; 0 of 16 prompts truncated at num_ctx 4096 (longest 2.6k tokens). gemma3:4b replies "Yes\n"/"No\n" (parsed).
* Round-7 validation (`paper/results/round8/e7-validate-round7.json`, run in full): emulated floor-0.60 retrieval-empty decisions equal the live round-7 decisions for 100/100 claims in each of the three round-7 files (2 empty each), and the round-7 no_floor retrieved documents equal the rebuilt ones for 100/100.
