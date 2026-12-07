# Round 8 E8 (stock LlamaIndex) timing samples, 2026-12-05

NOT a cool-machine measurement. During every sample the GPU read 80-89 C and another process (Builder A) was using the GPU
server (33-100 % utilisation, qwen2.5:1.5b loaded). Treat the numbers as upper-middle estimates. Raw outputs sit next to this file.

## Measured

| Sample | Result |
|---|---|
| SciFact, nomic (GPU 11435), full index: 5,183 docs -> 5,196 chunks | chunking 25 s, embedding 225 s (43 ms/chunk, batches of 10), 5.2k-chunk cache written; 160 distinct queries embedded in 4.9 s (31 ms each); 180 retrievals 0.8 s (4.4 ms/query, brute force over 5.2k chunks); stock-retriever agreement check: same chunk ids, max similarity diff 7e-16. Whole run 268 s. |
| FiQA slice, all-minilm (CPU 11434), 2,000 docs -> 2,008 chunks (3 empty chunks dropped) | embedding 33 s (16.5 ms/chunk); an earlier run of the same slice, before the empty-chunk fix, took 69 s (34 ms/chunk, CPU also busy). Chunking 4-18 s per 2,000 docs depending on load. |
| SciDocs slice, all-minilm (CPU), 1,000 docs -> 1,006 chunks | embedding 16.5 s (16.4 ms/chunk) |
| NFCorpus chunking only | 3,633 docs -> 3,643 chunks in 11 s (3 ms/doc) |
| End to end, 5 calls each (cutoff 0.0 so every call reaches the model; index = SciFact minus 283 judged docs, 4,911 chunks) | llama3:latest 26.5-30.3 s/call (GPU 100 % busy with another job; an earlier 5-call run on a less busy GPU gave 4.9-12.0 s, one 27 s with load); qwen2.5:7b 31.9 s first call (model load), then 9.9-12.3 s; llama3.2:1b 7.0 s first call (load), then 0.7-1.7 s. Query embedding for all claims in one batch: 38 s cold (nomic load) / 3-4 s warm; per-call retrieval 0.2-0.3 s. |

Per-call numbers are recorded in `stock-endtoend-*.json` (`ms` = engine time, `retrieve_ms` = retriever only). `old-per-call-embedding/` holds
the first runs, where the retriever embedded each question itself: nomic and the 7B chat model then swapped in and out of the 6 GB GPU
on every call (retrieval 2-12 s, qwen2.5:7b 24-40 s/call). The final code embeds all questions in one batch first.

## Collection sizes

| Collection | Docs | Chunks (measured or x1.005) | Queries in a sweep (all groups) |
|---|---|---|---|
| SciFact | 5,183 | 5,196 | about 2,500 |
| NFCorpus | 3,633 | 3,643 | about 2,500 |
| SciDocs | 25,657 | about 25,800 | about 2,500 |
| FiQA | 57,638 | about 57,900 | about 2,300 |

## Extrapolated job times (minutes; machine as above, so a cooler machine may be faster)

nomic on GPU at 43 ms/chunk; all-minilm on CPU at 16-34 ms/chunk (range of the two FiQA-slice runs; the SciDocs slice agrees with 16 ms);
queries at 31 ms (nomic) / 10 ms (minilm) each; chunking at 3-9 ms/doc.

| Job | Minutes |
|---|---|
| stock-sweep-scifact-nomic | 6 (4.3 measured for index + 1.4 queries) |
| stock-sweep-nfcorpus-nomic | 5 |
| stock-sweep-scidocs-nomic | 23 |
| stock-sweep-fiqa-nomic | 50 (41 embedding + 3-9 chunking + 3 queries/retrieval) |
| stock-pilot (100 calls, 5 models, plus model loads) | 12-25 |
| stock-endtoend llama3:latest (600 calls upper bound) | 90-270 (9-27 s/call) |
| stock-endtoend qwen2.5:7b | about 105 (10.5 s/call) |
| stock-endtoend llama3.2:3b | about 30 (2-3 s/call, scaled by size, not measured) |
| stock-endtoend qwen2.5:1.5b | about 15 (1-1.5 s/call, scaled, not measured) |
| stock-endtoend llama3.2:1b | about 11 (1.1 s/call) |
| stock-sweep-scifact-all-minilm | 3-4 |
| stock-sweep-nfcorpus-all-minilm | 2-3 |
| stock-sweep-scidocs-all-minilm | 10-17 |
| stock-sweep-fiqa-all-minilm | 20-42 |

The end-to-end figures are upper bounds: the cutoff condition makes no model call for claims whose top-1 similarity is below t, so the
real number of model calls is 300 plus 300 x (share of claims kept at t).
