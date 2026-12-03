"""Opt-in retrieval traces for the round-four abstention and refill experiments."""

import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from evaluation.benchmark import ranked_files
from evaluation.research import CUTOFF, FLOORS
from utils.llama_index.query import _rewrite_query
from utils.llama_index.retrieval import HybridRetriever
from utils.llama_index.settings import MIN_VECTOR_CANDIDATES, VECTOR_CANDIDATE_MULTIPLIER

NEAR_DEPTH = 200


def limit_embedding_threads(model):
    client = model._client_inst()
    embed = client.embed
    completed = 0

    def limited_embed(*, model, input):
        nonlocal completed
        result = embed(model=model, input=input, options={"num_thread": 4})
        previous = completed
        completed += len(input)
        if completed // 1000 > previous // 1000:
            print(f"  computed {completed} embeddings", flush=True)
        return result

    client.embed = limited_embed


def score_trace(scores, k):
    """Capture corpus-wide raw scores, including BM25+'s nonmatch constant."""
    scores = np.asarray(scores)
    top = np.sort(np.partition(scores, max(len(scores) - k, 0))[-k:])[::-1]
    return {"top_scores": top.tolist(), "corpus_mean": float(scores.mean())}


def refill_files(primary_ids, more_ids, files, k):
    """Exhaust the original ranking before admitting any deeper candidates."""
    selected = {}
    for pool in (primary_ids, more_ids):
        for node_id in pool:
            selected[files[node_id]] = None
            if len(selected) == k:
                return list(selected)
    return list(selected)


def near_signals(dense, sparse, keyword_hits, files, relevant):
    remaining_dense = [(node_id, score) for node_id, score in dense if files[node_id] not in relevant]
    keyword_candidates = {node_id for node_id, _ in remaining_dense}
    keyword_candidates.update(node_id for node_id in sparse if files[node_id] not in relevant)
    return {
        "max_dense_similarity": max((score for _, score in remaining_dense), default=None),
        "keyword_evidence": bool(keyword_candidates & keyword_hits),
    }


def run_queries(index, query_sets, qrels, k, refill):
    vector = index.as_retriever(similarity_top_k=k)
    nodes = index.docstore.docs
    docstore = SimpleNamespace(get_node=nodes.__getitem__)
    hybrid = HybridRetriever(vector, docstore, list(nodes), k, similarity_cutoff=CUTOFF)
    files = {node_id: node.metadata["file_name"].removesuffix(".txt") for node_id, node in nodes.items()}
    embeddings = index.vector_store.data.embedding_dict
    node_ids = list(embeddings)
    matrix = np.asarray(list(embeddings.values()), dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1)
    shallow_depth = max(k * VECTOR_CANDIDATE_MULTIPLIER, MIN_VECTOR_CANDIDATES)
    bm25_configs = [("hybrid_no_floor", None), *((f"floor_{floor:.2f}", floor) for floor in FLOORS)]
    rows = {}
    with patch("utils.llama_index.retrieval._context_char_budget", return_value=10**9):
        for kind, queries in query_sets.items():
            started = time.perf_counter()
            rows[kind] = {}
            for qid, query in queries.items():
                rewritten = _rewrite_query(query)
                query_vector = np.asarray(index._embed_model.get_query_embedding(query))
                cosine = (matrix @ query_vector) / (norms * np.linalg.norm(query_vector))
                order = np.argsort(-cosine, kind="stable")
                dense = [(node_ids[i], float(cosine[i])) for i in order[:NEAR_DEPTH]]
                shallow = dense[:shallow_depth]
                dense_top = shallow[:k]
                # On ties, use the vector store's heap order for each legacy depth.
                ordered_scores = cosine[order[:shallow_depth + 1]]
                if np.any(np.isclose(ordered_scores[1:], ordered_scores[:-1], rtol=0, atol=1e-14)):
                    vector._similarity_top_k = k
                    dense_top = [(hit.node.node_id, hit.score) for hit in vector.retrieve(query)]
                    vector._similarity_top_k = shallow_depth
                    shallow = [(hit.node.node_id, hit.score) for hit in vector.retrieve(query)]

                sparse, keyword_hits, bm25_scores = hybrid._lexical_candidates(query, rewritten)
                dense_trace = score_trace(cosine, k)
                row = {
                    "query": query,
                    "scores": {
                        "max_dense_similarity": dense_trace["top_scores"][0],
                        "dense": dense_trace,
                        "bm25": score_trace(np.zeros(len(files)) if bm25_scores is None else bm25_scores, k),
                        # Same keyword rule as the gate, over the dense (top 200) and BM25 candidates, nothing left out.
                        "keyword_evidence": near_signals(dense, sparse, keyword_hits, files, frozenset())["keyword_evidence"],
                    },
                    "vector_only": refill_files((node for node, score in dense_top if score >= CUTOFF),
                                                (), files, k),
                }
                if refill:
                    row["refill_vector_only"] = refill_files(
                        (node for node, score in dense_top if score >= CUTOFF),
                        (node_ids[i] for i in order if cosine[i] >= CUTOFF), files, k)

                def as_documents(ranked, similarities):
                    return [name.removesuffix(".txt")
                            for name in ranked_files(hybrid._select_chunks(ranked, similarities))]

                sparse_rrf, sparse_sim = hybrid._fuse_candidates([], sparse)
                hybrid.evidence_floor = None
                sparse_rank = hybrid._rank_candidates(query, rewritten, sparse_rrf, sparse_sim, keyword_hits)
                row["bm25_only"] = as_documents(sparse_rank, sparse_sim)
                rrf, similarities = hybrid._fuse_candidates(shallow, sparse)
                ungated = hybrid._rank_candidates(query, rewritten, rrf, similarities, keyword_hits, apply_gate=False)
                row["rrf_ungated"] = as_documents(ungated, similarities)
                if refill:
                    row["refill_bm25_only"] = refill_files((node for node, _ in sparse_rank), (), files, k)
                deep_fused = None
                for name, floor in bm25_configs:
                    hybrid.evidence_floor = floor
                    ranked = hybrid._rank_candidates(query, rewritten, rrf, similarities, keyword_hits)
                    row[name] = as_documents(ranked, similarities)
                    if refill:
                        documents = refill_files((node for node, _ in ranked), (), files, k)
                        if len(documents) < k and (len(shallow) < len(order)):
                            if deep_fused is None:
                                seen = {node for node, _ in shallow}
                                tail = ((node_ids[i], float(cosine[i])) for i in order if node_ids[i] not in seen)
                                deep_fused = hybrid._fuse_candidates([*shallow, *tail], sparse)
                            deeper = hybrid._rank_candidates(query, rewritten, *deep_fused, keyword_hits)
                            documents = refill_files((node for node, _ in ranked),
                                                     (node for node, _ in deeper), files, k)
                        row[f"refill_{name}"] = documents
                if kind == "test":
                    row["near_topic"] = near_signals(dense, sparse, keyword_hits, files, qrels[qid])
                rows[kind][qid] = row
            print(f"  {kind}: {len(queries)} queries in {time.perf_counter() - started:.1f}s", flush=True)
    return rows
