# Number audit

Scope is the two paragraphs under Ranking on Public Benchmarks and the abstract. The quoted sentences display the source TeX as prose. Point estimates use the saved rankings and unrounded graded nDCG@10, displayed to 12 decimal places. Recomputed intervals use 10,000 paired query bootstrap resamples with seed 20261125, so interval endpoints and p-values may differ from the paper. The six-row depth comparison fixes the best plain baseline before truncating its list.

### Fusion sentence 1

> DocMind's hybrid beats its own dense channel in every row with all-minilm (+0.035 to +0.054; Holm-adjusted p=0.002 over the ten rows of Table [ranking]), but not with nomic-embed-text (+0.010 to +0.018; smallest adjusted p=0.055) or mxbai-embed-large (+0.005 and -0.000).

- **Paper numbers** — MiniLM +0.035 to +0.054, adjusted p=0.002 across ten rows. Nomic +0.010 to +0.018, minimum adjusted p=0.055. Mxbai +0.005 and −0.000.
- **Recomputed** — MiniLM +0.035308380299 to +0.053993507181, Holm p 0.002000. Nomic +0.010474583895 to +0.018438453995, minimum Holm p=0.077992201. Mxbai +0.005405258256 and -0.000308684140.
- **Corrected wording** — Hybrid improved on DocMind dense with MiniLM by +0.035 to +0.054 nDCG@10 (Holm-adjusted p=0.002 for all four rows). The Nomic gains were +0.010 to +0.018 (minimum adjusted p=0.078). With Mxbai, the differences were +0.0054 on SciFact and -0.0003 on NFCorpus.

### Fusion sentence 2

> The difference in gains is itself significant: all-minilm's gain exceeds nomic-embed-text's by 0.043 [0.019, 0.066] on SciFact and 0.028 [0.015, 0.043] on NFCorpus, while mxbai-embed-large's and nomic-embed-text's do not differ.

- **Paper numbers** — MiniLM minus Nomic gain +0.043 [0.019, 0.066] on SciFact and +0.028 [0.015, 0.043] on NFCorpus. No detected Mxbai–Nomic difference.
- **Recomputed** — SciFact minilm minus Nomic +0.042763900567 [+0.019150657, +0.066169728]. SciFact mxbai minus Nomic -0.005824348358 [-0.029368142, +0.017208190]. NFCorpus minilm minus Nomic +0.028491011440 [+0.015396452, +0.042447233]. NFCorpus mxbai minus Nomic -0.011065760788 [-0.022605394, +0.000370729].
- **Corrected wording** — On test queries, the hybrid gain with MiniLM exceeded the Nomic gain by 0.043 [0.019, 0.066] on SciFact and 0.028 [0.015, 0.042] on NFCorpus. The Mxbai–Nomic intervals included zero on both datasets.

### Fusion sentence 6

> Their absolute scores are not comparable with the test rows because the queries differ, and removing the two SciFact claims that occur in both splits changes them by at most 0.001.

- **Paper numbers** — Two repeated claims, maximum change 0.001.
- **Recomputed** — 2 train queries have text present in test. Maximum absolute change across the eight ranking configurations was 0.001152919013 (nomic, rerank).
- **Corrected wording** — Removing the 2 SciFact train claims that also occur in test changes held-out ranking scores by up to 0.0012 nDCG@10.

### Baselines sentence 1

> The hybrid trails the best plain baseline on the test splits by 0.012 to 0.029 nDCG@10 and on NFCorpus dev by 0.023 and 0.028; on SciFact train it has the highest score with nomic-embed-text and trails re-ranking by 0.018 with all-minilm.

- **Paper numbers** — Test deficits 0.012 to 0.029. NFCorpus dev 0.023 and 0.028. SciFact train Nomic highest, MiniLM 0.018 behind re-ranking.
- **Recomputed** — Test deficits 0.012206199867 to 0.029085080233. NFCorpus dev Nomic 0.023343310139, MiniLM 0.027752885884. On SciFact train, Nomic hybrid led its best plain baseline by 0.005332790845. MiniLM trailed re-ranking by 0.017883547838. See the row-level table below.
- **Corrected wording** — The hybrid trailed the best plain baseline by 0.012 to 0.029 nDCG@10 on the test splits. On NFCorpus dev, the deficits were 0.023 with Nomic and 0.028 with MiniLM. On SciFact train, the hybrid led the best baseline by 0.005 with Nomic and trailed re-ranking by 0.018 with MiniLM.

### Baselines sentence 5

> DocMind BM25 scores 0.125 [0.089, 0.162] below whole-document BM25 on SciFact: half of that deficit comes from the 35 claims (11.7%) for which the keyword-evidence rule returns nothing, and half from the rest, which differ in document unit, BM25 variant, tokenization and depth.

- **Paper numbers** — Deficit 0.125 [0.089, 0.162]. Empty results 35 claims (11.7%), accounting for half the deficit.
- **Recomputed** — Deficit 0.124582065470 [0.087487098, 0.161408240]. 35/300 empty (11.666666667%). Empty lists account for 50.056798247% of the aggregate deficit, and the rest account for 49.943201753%.
- **Corrected wording** — On SciFact test, DocMind BM25 trailed whole-document BM25 by 0.125 nDCG@10 [0.087, 0.161]. The 35 empty lists (11.7%) accounted for 50.1% of the deficit.

### Baselines sentence 6

> On NFCorpus the deficit is 0.022, 15% of it from empty lists.

- **Paper numbers** — Deficit 0.022, with 15% from empty lists.
- **Recomputed** — Deficit 0.021635819403. The 27 empty lists account for 15.062412366% of the deficit.
- **Corrected wording** — On NFCorpus test, the deficit was 0.022 nDCG@10, with 15% from empty lists.

### Baselines sentence 7

> Part comes from depth: DocMind returns fewer than ten documents for 78–87% of queries (mean 8.0–8.4 with nomic-embed-text and mxbai-embed-large) because chunks are collapsed to documents without refilling, while the plain dense, RRF, convex and re-ranking baselines always return ten (plain BM25 returns fewer for 80 of 323 NFCorpus queries and nothing for 25).

- **Paper numbers** — Hybrid has fewer than ten documents for 78–87% of queries. Mean depth 8.0–8.4 with Nomic and Mxbai. Plain BM25 short for 80/323 and empty for 25 on NFCorpus.
- **Recomputed** — Across the six test rows, hybrid short-list rates range from 78.018575851% to 86.666666667% and mean Nomic/Mxbai depth ranges from 7.976666666667 to 8.402476780186. Plain dense, RRF, convex and reranking always return ten. Plain BM25 short/empty: 80/25 of 323.
- **Corrected wording** — On the test splits, the hybrid returned fewer than ten documents for 78% to 87% of queries after collapsing chunks without refilling (mean 8.0 to 8.4 documents with Nomic and Mxbai). Plain dense, RRF, convex and re-ranking returned ten on every query. On NFCorpus, plain BM25 returned fewer than ten for 80 of 323 queries, including 25 empty lists.

### Baselines sentence 8

> Truncating each row's best baseline to the hybrid's per-query depth shrinks the NFCorpus gaps from 0.022–0.029 to 0.004–0.006, but the SciFact gaps only from 0.012–0.020 to 0.009–0.015.

- **Paper numbers** — NFCorpus 0.022–0.029 to 0.004–0.006, SciFact 0.012–0.020 to 0.009–0.015.
- **Recomputed** — NFCorpus 0.021809949330 to 0.029085080233 before and 0.003451621393 to 0.005538470990 after. SciFact 0.012206199867 to 0.019701324902 before and 0.008798488844 to 0.014881590131 after.
- **Corrected wording** — Truncating each test row's best plain baseline to the hybrid's per-query depth reduced the NFCorpus deficits from 0.022–0.029 to 0.003–0.006 and the SciFact deficits from 0.012–0.020 to 0.009–0.015.

### Baselines sentence 9

> Depth thus explains most of the NFCorpus shortfall and little of SciFact's; whether refilling DocMind's own lists would recover it is untested.

- **Paper numbers** — The paper describes the share removed as most of the NFCorpus gap and little of the SciFact gap.
- **Recomputed** — Depth matching closes 80.957690520% to 84.174097146% of the NFCorpus test gap and 20.368831742% to 27.917870100% of the SciFact test gap.
- **Corrected wording** — Matching result depth removed 81% to 84% of the NFCorpus test deficit and 20% to 28% of the SciFact test deficit.

### Abstract sentence 3

> On BEIR SciFact and NFCorpus with three embedding models, the fused ranking trails the best of five textbook baselines by 0.01–0.03 nDCG@10, on NFCorpus mostly through shorter result lists, and beats dense retrieval only with the weakest embedder.

- **Paper numbers** — Hybrid trails the best of five baselines by 0.01–0.03. NFCorpus shortfall is mostly due to depth. Hybrid beats dense only with MiniLM.
- **Recomputed** — Hybrid trailed in 9/10 rows by 0.012206199867 to 0.029085080233 and led by 0.005332790845 on SciFact train with Nomic. Depth matching closes 80.957690520% to 84.174097146% of the NFCorpus test gap and 20.368831742% to 27.917870100% of the SciFact test gap. Only MiniLM rows showed a statistically detectable gain over DocMind dense after Holm adjustment.
- **Corrected wording** — Across SciFact and NFCorpus, the hybrid trailed the best of five textbook baselines in nine of ten rows by 0.012 to 0.029 nDCG@10 and led by 0.005 on SciFact train with Nomic. Matching result depth accounted for most of the NFCorpus test gap. Gains over DocMind dense survived Holm correction only with MiniLM.

### Abstract sentence 4

> With nomic-embed-text, the default floor, set on in-house questions, returned empty results for only 4% and 11% of 300 off-topic FiQA questions.

- **Paper numbers** — Default floor rejects 4% and 11% of 300 FiQA queries.
- **Recomputed** — SciFact 13/300 (4.333333333%). NFCorpus 32/300 (10.666666667%).
- **Corrected wording** — With Nomic, the default floor set on in-house questions emptied 4.3% of 300 off-topic FiQA result lists on SciFact and 10.7% on NFCorpus.

### Abstract sentence 5

> Floors calibrated on 100 labelled queries raised this to 60% and 51% with test nDCG@10 changes within 0.005, but on NFCorpus train queries the same rule chose a floor that already hurt ranking on its own sample and cost 0.04 nDCG@10 on dev queries; the choice also shifted with the sample and with task prefixes.

- **Paper numbers** — 100 calibration queries, 60% and 51% rejection, test changes within 0.005, and a 0.04 loss on NFCorpus dev.
- **Recomputed** — SciFact 180/300 (60.000000000%), test Δ -0.004821315435. NFCorpus 153/300 (51.000000000%), test Δ +0.000840207473. NFCorpus train calibration sample Δ -0.014446748510 (Nomic) and -0.010734302944 (MiniLM), dev Δ -0.037946646301 and -0.041591005871, respectively. Nomic task prefixes changed f* from 0.60 to 0.70 on SciFact and from 0.55 to 0.60 on NFCorpus.
- **Corrected wording** — Floors calibrated on 100 queries raised Nomic's FiQA empty-list rates to 60% and 51%, with test nDCG@10 changes of -0.0048 on SciFact and +0.0008 on NFCorpus. Calibrating on NFCorpus train instead lowered Nomic's nDCG@10 by 0.014 on that sample and by 0.038 on dev. Floor selection also varied by sample and by task prefixes.

### Abstract sentence 6

> End to end, a calibrated floor avoided 59 of 200 model calls, all for off-topic questions that two 7–8B models declined in every condition.

- **Paper numbers** — 59 of 200 calls avoided, all off-topic, two 7–8B models declined every condition.
- **Recomputed** — Calls avoided out of 200 by gate (none/0.50/0.60): 0/3/59 for Llama 3 8B and 0/3/59 for Qwen 7B. Prescribed FiQA refusal counts were 94/93/98 and 100/100/100. The remaining Llama responses explicitly declined in other wording.
- **Corrected wording** — For each of two 7–8B models, the calibrated floor skipped 59 of 200 calls. Every FiQA query received a decline in all three conditions, either from the gate or from the model.

### Abstract sentence 7

> On 200 SQuAD 2.0 questions with corrected labels, eight local chat models used DocMind's refusal for 0–68% of unanswerable questions; at 7–8B, llama3.1:8b answered more answerable questions and qwen2.5:7b abstained more.

- **Paper numbers** — 200 questions, eight models, refusal rate 0–68%, Llama 3.1 8B better on answerable and Qwen 7B better on abstention.
- **Recomputed** — Eight original runs cover 109 answerable and 91 unanswerable questions each. Strict abstention 0/91 to 62/91 (68.131868132% maximum). Llama 3.1 8B vs Qwen 7B: 98/109 vs 86/109 correct answers (+11.009174312 points), 50/91 vs 62/91 correct abstentions (-13.186813187 points).
- **Corrected wording** — On 200 SQuAD 2.0 questions with corrected labels, eight models used DocMind's refusal for 0–62 of 91 unanswerable questions (0–68%). Llama 3.1 8B answered 98/109 answerable questions correctly to Qwen 7B's 86/109, and Qwen 7B abstained on 62/91 unanswerable questions to Llama 3.1 8B's 50/91.

## Ranking figures by row

Gap is best plain baseline minus hybrid. The last column is the share of hybrid lists shorter than ten.

| Queries | Embedder | Hybrid | Best plain | Best plain nDCG | Gap | Depth-matched gap | Hybrid − DocMind dense | Holm p | Mean depth | Below 10 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact test | nomic | 0.718346264080 | convex | 0.735489218338 | +0.017142954258 | +0.013651134749 | +0.011229606614 | 1.000000000 | 8.173333333 | 81.333333333% |
| SciFact test | minilm | 0.691256803004 | convex | 0.703463002871 | +0.012206199867 | +0.008798488844 | +0.053993507181 | 0.001999800 | 8.120000000 | 84.000000000% |
| SciFact test | mxbai | 0.733598550181 | convex | 0.753299875083 | +0.019701324902 | +0.014881590131 | +0.005405258256 | 1.000000000 | 7.976666667 | 86.666666667% |
| SciFact train | nomic | 0.728357657393 | rrf_plain | 0.723024866548 | -0.005332790845 | -0.007871315377 | +0.018438453995 | 0.077992201 | 8.194066749 | 83.065512979% |
| SciFact train | minilm | 0.697247638038 | rerank | 0.715131185876 | +0.017883547838 | +0.010834594119 | +0.035308380299 | 0.001999800 | 8.081582200 | 84.796044499% |
| NFCorpus test | nomic | 0.333526881303 | rerank | 0.355336830633 | +0.021809949330 | +0.003451621393 | +0.010757076648 | 0.306969303 | 8.402476780 | 78.018575851% |
| NFCorpus test | minilm | 0.326099689505 | rerank | 0.355184769737 | +0.029085080233 | +0.005538470990 | +0.039248088088 | 0.001999800 | 7.349845201 | 86.068111455% |
| NFCorpus test | mxbai | 0.353184305376 | convex | 0.380974213130 | +0.027789907754 | +0.004620414233 | -0.000308684140 | 1.000000000 | 8.321981424 | 79.876160991% |
| NFCorpus dev | nomic | 0.312927424350 | convex | 0.336270734489 | +0.023343310139 | +0.000593194101 | +0.010474583895 | 0.306969303 | 8.293209877 | 81.172839506% |
| NFCorpus dev | minilm | 0.302508716966 | rerank | 0.330261602850 | +0.027752885884 | +0.007410186390 | +0.035517094595 | 0.001999800 | 7.595679012 | 86.111111111% |
