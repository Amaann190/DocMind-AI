# SciDocs round-four results

The SciDocs test split supplied 100 calibration queries sampled with seed 20261125 and 900 held-out evaluation queries. Both runs used raw text and the paper's same 300 FiQA questions. The report uses empty retrieval lists as the rejection criterion. Intervals are 95% paired percentile bootstrap intervals from 10,000 query resamples with thresholds fixed. [Analysis data and full operating points](scidocs_analysis.json)

| Embedding | Index (s) | Sweep (s) | Calibrated convex alpha |
| --- | --- | --- | --- |
| MiniLM | 2455.9 | 19400.2 | 0.8 |
| nomic | 1391.4 | 20295.2 | 0.7 |

## (a) Retrieval nDCG@10

Convex fusion tunes alpha on the 100 calibration queries. The `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-encoder reranks the top 50 plain RRF candidates.

| DocMind retrieval | MiniLM | nomic | MiniLM refilled | nomic refilled |
| --- | --- | --- | --- | --- |
| Dense | 0.2006 | 0.1933 | 0.2045 | 0.1969 |
| BM25 | 0.1213 | 0.1213 | 0.1225 | 0.1225 |
| Hybrid, no floor | 0.1972 | 0.1902 | 0.2019 | 0.1935 |
| Full, floor 0.35 | 0.1970 | 0.1902 | 0.2017 | 0.1935 |
| Full, floor 0.40 | 0.1965 | 0.1902 | 0.2011 | 0.1935 |
| Full, floor 0.45 | 0.1943 | 0.1902 | 0.1989 | 0.1935 |
| Full, floor 0.50 | 0.1901 | 0.1902 | 0.1937 | 0.1935 |
| Full, floor 0.55 | 0.1785 | 0.1902 | 0.1810 | 0.1935 |
| Full, floor 0.60 | 0.1637 | 0.1902 | 0.1658 | 0.1934 |
| Full, floor 0.65 | 0.1484 | 0.1869 | 0.1495 | 0.1904 |
| Full, floor 0.70 | 0.1417 | 0.1745 | 0.1426 | 0.1771 |
| Hybrid − dense (95% CI) | -0.0034 [-0.0108, +0.0040] | -0.0031 [-0.0099, +0.0036] | -0.0025 [-0.0099, +0.0049] | -0.0034 [-0.0102, +0.0033] |

| Plain baseline | MiniLM | nomic |
| --- | --- | --- |
| BM25 | 0.1537 | 0.1537 |
| Dense | 0.2045 | 0.1969 |
| RRF | 0.1944 | 0.1903 |
| Convex | 0.2081 | 0.2014 |
| Rerank | 0.1740 | 0.1734 |

## (b) Calibration on 100 queries and transfer to the 900-query evaluation set

Both rules select the highest floor retaining at least 98% of the no-floor hybrid's calibration Hit@10. The quality-bounded rule also allows a calibration nDCG@10 loss of at most 0.01 and at most two newly empty answerable lists. If no floor qualifies, the rule uses the no-floor hybrid. nDCG changes are relative to that hybrid. Empty counts show the total followed by the number newly empty in parentheses.

| Embedding | Rule | f* | Calib hits | Calib nDCG Δ | Calib empty (new) | Eval hits | Eval nDCG | Eval nDCG Δ [95% CI] | Eval empty (new) | FiQA rejection |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM | 98% Hit@10 | 0.40 | 59 → 59 | +0.0013 | 0 (0) | 533 → 527 | 0.1965 | -0.0007 [-0.0022, +0.0006] | 2 (2) | 85/300 (28.33%) |
| MiniLM | Quality-bounded | 0.40 | 59 → 59 | +0.0013 | 0 (0) | 533 → 527 | 0.1965 | -0.0007 [-0.0022, +0.0006] | 2 (2) | 85/300 (28.33%) |
| nomic | 98% Hit@10 | 0.65 | 56 → 57 | +0.0049 | 0 (0) | 520 → 512 | 0.1869 | -0.0033 [-0.0057, -0.0012] | 4 (4) | 106/300 (35.33%) |
| nomic | Quality-bounded | 0.65 | 56 → 57 | +0.0049 | 0 (0) | 520 → 512 | 0.1869 | -0.0033 [-0.0057, -0.0012] | 4 (4) | 106/300 (35.33%) |

## (c) FiQA rejection at the default floor

| Embedding | Floor | FiQA rejection |
| --- | --- | --- |
| MiniLM | 0.50 | 111/300 (37.00%) |
| nomic | 0.50 | 1/300 (0.33%) |

## (d) Max-sim versus DocMind at matched evaluation retention

Max-sim returns the ungated chunk RRF ranking when the highest dense cosine reaches the threshold. The threshold is the highest one retaining at least as many of the 900 evaluation queries as the corresponding DocMind floor. Ties are retained. Differences are max-sim minus DocMind.

| Embedding | Operating point | DocMind floor | Max-sim threshold | Eval kept (DocMind / max-sim) | FiQA DocMind % | FiQA max-sim % | FiQA Δ pp | nDCG DocMind | nDCG max-sim | nDCG Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM | 98% Hit@10 | 0.40 | 0.38296584 | 898 / 898 | 28.33 [23.33, 33.67] | 59.33 [53.67, 65.00] | +31.00 [+25.33, +36.67] | 0.1965 [0.1823, 0.2110] | 0.1967 [0.1826, 0.2111] | +0.0002 [-0.0013, +0.0017] |
| MiniLM | Quality-bounded | 0.40 | 0.38296584 | 898 / 898 | 28.33 [23.33, 33.67] | 59.33 [53.67, 65.00] | +31.00 [+25.33, +36.67] | 0.1965 [0.1823, 0.2110] | 0.1967 [0.1826, 0.2111] | +0.0002 [-0.0013, +0.0017] |
| MiniLM | Default | 0.50 | 0.43373108 | 891 / 891 | 37.00 [31.67, 42.33] | 80.00 [75.33, 84.33] | +43.00 [+36.33, +49.67] | 0.1901 [0.1761, 0.2042] | 0.1964 [0.1822, 0.2108] | +0.0062 [+0.0028, +0.0098] |
| nomic | 98% Hit@10 | 0.65 | 0.61401161 | 896 / 896 | 35.33 [30.00, 40.67] | 61.67 [56.33, 67.33] | +26.33 [+19.33, +33.33] | 0.1869 [0.1729, 0.2012] | 0.1897 [0.1757, 0.2041] | +0.0028 [+0.0004, +0.0053] |
| nomic | Quality-bounded | 0.65 | 0.61401161 | 896 / 896 | 35.33 [30.00, 40.67] | 61.67 [56.33, 67.33] | +26.33 [+19.33, +33.33] | 0.1869 [0.1729, 0.2012] | 0.1897 [0.1757, 0.2041] | +0.0028 [+0.0004, +0.0053] |
| nomic | Default | 0.50 | 0.56115474 | 900 / 900 | 0.33 [0.00, 1.00] | 15.00 [11.00, 19.00] | +14.67 [+10.67, +18.67] | 0.1902 [0.1762, 0.2046] | 0.1902 [0.1762, 0.2046] | -0.0000 [-0.0000, +0.0000] |

## (e) Near-topic rejection at the same operating points

For each of the 900 evaluation queries, remove chunks from positively judged documents from the top 200 dense candidates and all BM25 candidates. The remaining documents may still be relevant.

| Embedding | Operating point | DocMind floor | Max-sim threshold | Eval kept (DocMind / max-sim) | DocMind rejection | Max-sim rejection | Δ pp [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM | 98% Hit@10 | 0.40 | 0.38296584 | 898 / 898 | 2/900 (0.22%) | 3/900 (0.33%) | +0.11 [-0.33, +0.56] |
| MiniLM | Quality-bounded | 0.40 | 0.38296584 | 898 / 898 | 2/900 (0.22%) | 3/900 (0.33%) | +0.11 [-0.33, +0.56] |
| MiniLM | Default | 0.50 | 0.43373108 | 891 / 891 | 13/900 (1.44%) | 13/900 (1.44%) | +0.00 [-1.00, +0.89] |
| nomic | 98% Hit@10 | 0.65 | 0.61401161 | 896 / 896 | 5/900 (0.56%) | 4/900 (0.44%) | -0.11 [-0.78, +0.56] |
| nomic | Quality-bounded | 0.65 | 0.61401161 | 896 / 896 | 5/900 (0.56%) | 4/900 (0.44%) | -0.11 [-0.78, +0.56] |
| nomic | Default | 0.50 | 0.56115474 | 900 / 900 | 0/900 (0.00%) | 0/900 (0.00%) | +0.00 [+0.00, +0.00] |

## Query performance predictors

AUROC compares evaluation queries with FiQA. Thresholds match evaluation retention at each selected DocMind operating point. Bigger predictor values indicate greater predicted answerability.

| Embedding | Channel | Predictor | AUROC | Operating point | Threshold | Eval kept (target / actual) | FiQA rejection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MiniLM | dense | max | 0.9856 | 98% Hit@10 / Quality-bounded | 0.38296584 | 898 / 898 | 178/300 (59.33%) |
| MiniLM | dense | max | 0.9856 | Default | 0.43373108 | 891 / 891 | 240/300 (80.00%) |
| MiniLM | dense | gap | 0.5519 | 98% Hit@10 / Quality-bounded | 0.00020978 | 898 / 898 | 1/300 (0.33%) |
| MiniLM | dense | gap | 0.5519 | Default | 0.00058516 | 891 / 891 | 5/300 (1.67%) |
| MiniLM | dense | nqc | 0.3100 | 98% Hit@10 / Quality-bounded | 0.01575936 | 898 / 898 | 0/300 (0.00%) |
| MiniLM | dense | nqc | 0.3100 | Default | 0.01879516 | 891 / 891 | 1/300 (0.33%) |
| MiniLM | dense | wig | 0.9783 | 98% Hit@10 / Quality-bounded | 0.32977313 | 898 / 898 | 169/300 (56.33%) |
| MiniLM | dense | wig | 0.9783 | Default | 0.33752426 | 891 / 891 | 186/300 (62.00%) |
| MiniLM | bm25 | max | 0.5984 | 98% Hit@10 / Quality-bounded | 20.47931128 | 898 / 898 | 6/300 (2.00%) |
| MiniLM | bm25 | max | 0.5984 | Default | 23.94984514 | 891 / 891 | 13/300 (4.33%) |
| MiniLM | bm25 | gap | 0.5861 | 98% Hit@10 / Quality-bounded | 0.00458372 | 898 / 898 | 2/300 (0.67%) |
| MiniLM | bm25 | gap | 0.5861 | Default | 0.01387594 | 891 / 891 | 3/300 (1.00%) |
| MiniLM | bm25 | nqc | 0.5502 | 98% Hit@10 / Quality-bounded | 0.00742429 | 898 / 898 | 0/300 (0.00%) |
| MiniLM | bm25 | nqc | 0.5502 | Default | 0.01431904 | 891 / 891 | 10/300 (3.33%) |
| MiniLM | bm25 | wig | 0.8117 | 98% Hit@10 / Quality-bounded | 9.64487634 | 898 / 898 | 10/300 (3.33%) |
| MiniLM | bm25 | wig | 0.8117 | Default | 10.52388462 | 891 / 891 | 20/300 (6.67%) |
| nomic | dense | max | 0.9882 | 98% Hit@10 / Quality-bounded | 0.61401161 | 896 / 896 | 185/300 (61.67%) |
| nomic | dense | max | 0.9882 | Default | 0.56115474 | 900 / 900 | 45/300 (15.00%) |
| nomic | dense | gap | 0.5817 | 98% Hit@10 / Quality-bounded | 0.00003130 | 896 / 896 | 0/300 (0.00%) |
| nomic | dense | gap | 0.5817 | Default | 0.00000997 | 900 / 900 | 0/300 (0.00%) |
| nomic | dense | nqc | 0.5803 | 98% Hit@10 / Quality-bounded | 0.00736363 | 896 / 896 | 6/300 (2.00%) |
| nomic | dense | nqc | 0.5803 | Default | 0.00597800 | 900 / 900 | 3/300 (1.00%) |
| nomic | dense | wig | 0.8962 | 98% Hit@10 / Quality-bounded | 0.15376499 | 896 / 896 | 27/300 (9.00%) |
| nomic | dense | wig | 0.8962 | Default | 0.13790861 | 900 / 900 | 7/300 (2.33%) |
| nomic | bm25 | max | 0.5984 | 98% Hit@10 / Quality-bounded | 21.47991306 | 896 / 896 | 8/300 (2.67%) |
| nomic | bm25 | max | 0.5984 | Default | 12.98605865 | 900 / 900 | 0/300 (0.00%) |
| nomic | bm25 | gap | 0.5861 | 98% Hit@10 / Quality-bounded | 0.00706595 | 896 / 896 | 3/300 (1.00%) |
| nomic | bm25 | gap | 0.5861 | Default | 0.00000000 | 900 / 900 | 0/300 (0.00%) |
| nomic | bm25 | nqc | 0.5502 | 98% Hit@10 / Quality-bounded | 0.01296782 | 896 / 896 | 7/300 (2.33%) |
| nomic | bm25 | nqc | 0.5502 | Default | 0.00537164 | 900 / 900 | 0/300 (0.00%) |
| nomic | bm25 | wig | 0.8117 | 98% Hit@10 / Quality-bounded | 10.36216580 | 896 / 896 | 19/300 (6.33%) |
| nomic | bm25 | wig | 0.8117 | Default | 7.58704422 | 900 / 900 | 1/300 (0.33%) |

## Supplement: Hit@10, depth, FiQA ceiling, calibrated max-sim, selection shares, runtimes

### MiniLM

| List | nDCG@10 | Hit@10 | Mean depth |
| --- | --- | --- | --- |
| vector_only | 0.2006 | 534/900 (59.3%) | 9.34 |
| bm25_only | 0.1213 | 344/900 (38.2%) | 8.11 |
| hybrid_no_floor | 0.1972 | 533/900 (59.2%) | 9.41 |
| floor_0.40 | 0.1965 | 527/900 (58.6%) | 9.35 |
| bm25_plain | 0.1537 | 434/900 (48.2%) | 9.99 |
| dense_plain | 0.2045 | 541/900 (60.1%) | 10.00 |
| rrf_plain | 0.1944 | 533/900 (59.2%) | 10.00 |
| convex | 0.2081 | 550/900 (61.1%) | 10.00 |
| rerank | 0.1740 | 480/900 (53.3%) | 10.00 |
| refill_vector_only | 0.2045 | 541/900 (60.1%) | 10.00 |
| refill_hybrid_no_floor | 0.2019 | 549/900 (61.0%) | 10.00 |
| refill_floor_0.40 | 0.2011 | 542/900 (60.2%) | 9.92 |

Hybrid minus best plain baseline (convex, 0.2081): -0.0109; refilled hybrid 0.2019, gap -0.0061. Hybrid minus dense: -0.0034 [-0.0108, +0.0040].

FiQA rejection: no floor 14/300, floor_0.50 111/300, floor_0.40 85/300, ceiling 112/300 at floor_0.55, DocMind BM25 alone 112/300.

Eval Hit@10 at floor_0.40 (DocMind, ungated RRF kept by max-sim at matched threshold): [527, 532].

Selection shares over floors none, 0.35 ... 0.70: old ['0.00%', '0.00%', '76.48%', '23.40%', '0.02%', '0.10%', '0.00%', '0.00%', '0.00%']; bounded ['0.00%', '0.00%', '76.48%', '23.44%', '0.02%', '0.06%', '0.00%', '0.00%', '0.00%'].

Calibrated max-sim threshold 0.513063, calib hits 58; eval Hit@10 of ungated RRF / kept by gate: [533, 505].

Calibrated max-sim gate: kept DocMind/max-sim [898, 841], FiQA rejection DocMind 28.33 [23.33, 33.67] vs max-sim 95.33 [92.67, 97.67], nDCG DocMind 0.1965 [0.1823, 0.2110] vs max-sim 0.1878 [0.1736, 0.2022] (delta -0.0086 [-0.0130, -0.0047]); near-topic rejection DocMind 2/900 vs max-sim 74/900.

Seconds: {'index': 2456.0, 'test_queries': 370.8, 'fiqa_queries': 168.5, 'calib_queries': 101.5, 'plain_candidates': 1863.3, 'plain_rerank': 14050.2}. Calib/eval disjoint: True.

### nomic

| List | nDCG@10 | Hit@10 | Mean depth |
| --- | --- | --- | --- |
| vector_only | 0.1933 | 521/900 (57.9%) | 9.37 |
| bm25_only | 0.1213 | 344/900 (38.2%) | 8.11 |
| hybrid_no_floor | 0.1902 | 520/900 (57.8%) | 9.44 |
| floor_0.65 | 0.1869 | 512/900 (56.9%) | 9.31 |
| bm25_plain | 0.1537 | 434/900 (48.2%) | 9.99 |
| dense_plain | 0.1969 | 531/900 (59.0%) | 10.00 |
| rrf_plain | 0.1903 | 508/900 (56.4%) | 10.00 |
| convex | 0.2014 | 544/900 (60.4%) | 10.00 |
| rerank | 0.1734 | 483/900 (53.7%) | 10.00 |
| refill_vector_only | 0.1969 | 531/900 (59.0%) | 10.00 |
| refill_hybrid_no_floor | 0.1935 | 528/900 (58.7%) | 10.00 |
| refill_floor_0.65 | 0.1904 | 521/900 (57.9%) | 9.84 |

Hybrid minus best plain baseline (convex, 0.2014): -0.0111; refilled hybrid 0.1935, gap -0.0078. Hybrid minus dense: -0.0031 [-0.0099, +0.0036].

FiQA rejection: no floor 0/300, floor_0.50 1/300, floor_0.65 106/300, ceiling 112/300 at floor_0.70, DocMind BM25 alone 112/300.

Eval Hit@10 at floor_0.65 (DocMind, ungated RRF kept by max-sim at matched threshold): [512, 519].

Selection shares over floors none, 0.35 ... 0.70: old ['0.00%', '0.00%', '0.00%', '0.00%', '0.00%', '0.00%', '7.66%', '91.24%', '1.10%']; bounded ['0.00%', '0.00%', '0.00%', '0.00%', '0.00%', '0.00%', '7.68%', '91.68%', '0.64%'].

Calibrated max-sim threshold 0.690228, calib hits 55; eval Hit@10 of ungated RRF / kept by gate: [520, 487].

Calibrated max-sim gate: kept DocMind/max-sim [896, 817], FiQA rejection DocMind 35.33 [30.00, 40.67] vs max-sim 98.00 [96.33, 99.33], nDCG DocMind 0.1869 [0.1729, 0.2012] vs max-sim 0.1806 [0.1663, 0.1953] (delta -0.0064 [-0.0099, -0.0030]); near-topic rejection DocMind 5/900 vs max-sim 110/900.

Seconds: {'index': 1391.0, 'test_queries': 579.5, 'fiqa_queries': 128.5, 'calib_queries': 44.6, 'plain_candidates': 2992.7, 'plain_rerank': 14901.5}. Calib/eval disjoint: True.
