"""Round-eight E8: a second system, stock LlamaIndex with its library defaults (pre-registration "R8 pre-registration", E8).

The system is built only from ``llama_index.core`` (and its Ollama integrations), never from DocMind's ``utils``:

* ``SentenceSplitter()`` (chunk size 1024 tokens, overlap 200, the library defaults), an in-memory ``VectorStoreIndex``;
* ``VectorIndexRetriever`` with the library default ``similarity_top_k`` (2), ``SimilarityPostprocessor(similarity_cutoff=t)``
  only when a cutoff is set, ``RetrieverQueryEngine`` with the default response synthesizer (mode ``compact``) and the
  default QA prompt (the chat variant, because the Ollama LLM is a chat model);
* Ollama embeddings (nomic-embed-text, all-minilm) on the raw text, no prefixes; Ollama LLM at temperature 0;
* no query normalisation, no BM25, no keyword rule. The empty answer path is "no retrieved node passes the cutoff", which
  with ``similarity_top_k`` nodes sorted by similarity means: top-1 chunk similarity < t. The library then answers
  "Empty Response" without calling the model.

Operational settings that are not part of the retrieval or prompt logic (recorded in every output under ``operational``):
the LLM ``request_timeout`` (library default 30 s, too short for a cold model load on this laptop), the LLM
``context_window`` (library default -1 = the model's maximum, 131,072 tokens for the llama3.2 models, which cannot be
allocated on a 6 GB GPU; 8,192 holds the largest stock prompt, two 1,024-token chunks plus the template), and
``num_thread`` 4 for the all-minilm embedding calls on the CPU server (as in the earlier rounds, to limit heat).

Sub-commands (each writes one JSON file into ``--out``, default ``paper/results/round8``):

  sweep      One collection x one embedder: for every query of every group the top-100 chunks collapsed to documents
             (doc ids in rank order with the best-chunk similarity) and the top-1 chunk similarity.
  endtoend   SciFact index without the judged documents of the 300 test claims, the 300 claims as questions, conditions
             ``no_cutoff`` and ``cutoff`` (t read from ``stock-cutoff.json`` at run time), 5 chat models (one per job).
  pilot      20 SciFact train claims x the 5 chat models, no cutoff, full index (to freeze the refusal patterns).
  defaults   Print the library defaults found in the installed llama_index.

Chunk embeddings are cached in ``output/stock-cache`` (git-ignored), so a collection is embedded once per embedder; the
end-to-end index is the cached SciFact index with the judged documents' chunks dropped (chunking is per document, so this
equals indexing the reduced corpus).
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

from evaluation import beir, negatives

SYSTEM = "llamaindex-stock"
OUT = "paper/results/round8"
CACHE_DIR = "output/stock-cache"
GPU, CPU = "http://localhost:11435", "http://localhost:11434"
NOMIC, MINILM = "nomic-embed-text:latest", "all-minilm:latest"
EMBEDDERS = {"nomic": (NOMIC, GPU), "all-minilm": (MINILM, CPU)}
COLLECTIONS = ("scifact", "nfcorpus", "scidocs", "fiqa")
CHAT_MODELS = ("llama3:latest", "qwen2.5:7b", "llama3.2:3b", "qwen2.5:1.5b", "llama3.2:1b")
DEPTH = 100  # chunks retrieved per query in the sweeps
VERIFY_CHUNKS = 5000  # chunks of the index used to compare DenseIndex with the stock retriever
CALIB_N = 100
ORDER_SEED = 20261205
SAMPLE_SEED = 13
PILOT_CLAIMS = 20
CONDITIONS = ("no_cutoff", "cutoff")
GRID = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
CUTOFF_FILE = f"{OUT}/stock-cutoff.json"
CUTOFF_KEY = "scifact_nomic"
PATTERNS_FILE = f"{OUT}/stock-refusal-patterns.json"
EMPTY_RESPONSE = "Empty Response"
# Pre-registered library defaults; ``verify_defaults`` fails when the installed library disagrees.
PREREGISTERED = {"chunk_size": 1024, "chunk_overlap": 200, "similarity_top_k": 2, "response_mode": "compact"}
# num_thread 4 only for the CPU embedder (all-minilm), as in the earlier rounds: on the GPU server any num_thread option made
# Ollama reload nomic on every request (3-6 s per call), so nomic runs with Ollama's own options.
EMBED_OPTIONS = {NOMIC: {}, MINILM: {"num_thread": 4}}
OPERATIONAL = {"request_timeout_s": 900.0, "context_window": 8192, "embedding_options": EMBED_OPTIONS}
NEGATIVE_KINDS = {"fiqa": "quora,squad"}  # the others use the round-5 set
DEFAULT_NEGATIVE_KINDS = "quora,squad,near,fiqa_train"


# ---------------------------------------------------------------- library defaults

def library_defaults():
    """The defaults of the installed llama_index.core that this system relies on (recorded in every output)."""
    import inspect

    import llama_index.core as core
    from llama_index.core.constants import DEFAULT_EMBED_BATCH_SIZE
    from llama_index.core.indices.vector_store.retrievers import VectorIndexRetriever
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.prompts.chat_prompts import CHAT_TEXT_QA_PROMPT
    from llama_index.core.prompts.default_prompts import DEFAULT_REFINE_PROMPT_TMPL, DEFAULT_TEXT_QA_PROMPT_TMPL
    from llama_index.core.query_engine import RetrieverQueryEngine
    splitter = SentenceSplitter()
    mode = inspect.signature(RetrieverQueryEngine.from_args).parameters["response_mode"].default
    return {
        "llama_index_core": core.__version__,
        "chunk_size": splitter.chunk_size, "chunk_overlap": splitter.chunk_overlap,
        "paragraph_separator": splitter.paragraph_separator, "separator": splitter.separator,
        "tokenizer": "tiktoken cl100k_base (library default)",
        "similarity_top_k": inspect.signature(VectorIndexRetriever.__init__).parameters["similarity_top_k"].default,
        "response_mode": getattr(mode, "value", str(mode)),
        "embed_batch_size": DEFAULT_EMBED_BATCH_SIZE,
        "text_qa_template_plain": DEFAULT_TEXT_QA_PROMPT_TMPL,
        "text_qa_template_chat": [{"role": m.role.value, "text": m.content} for m in CHAT_TEXT_QA_PROMPT.message_templates],
        "refine_template_plain": DEFAULT_REFINE_PROMPT_TMPL,
        "empty_response": EMPTY_RESPONSE,
        "prompt_used_with_ollama": "text_qa_template_chat (Ollama is a chat model, so the prompt selector picks the chat variant)",
    }


def verify_defaults(found=None):
    """Raise when the installed library no longer has the pre-registered defaults; return the recorded defaults."""
    found = found or library_defaults()
    wrong = {key: (want, found.get(key)) for key, want in PREREGISTERED.items() if found.get(key) != want}
    if wrong:
        raise SystemExit(f"installed llama_index.core differs from the pre-registration (wanted, found): {wrong}")
    return found


# ---------------------------------------------------------------- pure helpers

def claim_to_question(text):
    """'Is it true that <claim>?', the template of ``evaluation.endtoend.claim_to_question`` (copied so this module does
    not depend on a file that other work edits; a test keeps the two identical)."""
    claim = text.strip().rstrip(".?").rstrip()
    if len(claim) > 1 and claim[1].islower():
        claim = claim[0].lower() + claim[1:]
    return f"Is it true that {claim}?"


def collapse_to_documents(hits, doc_of, limit=None):
    """Chunk hits ``[(chunk index, similarity)]`` in rank order -> ``[(doc id, best-chunk similarity)]`` in rank order.

    A document is placed where its best chunk ranks, with that chunk's similarity (hits are sorted by similarity, so the
    first chunk seen is the best one).
    """
    seen, documents = set(), []
    for chunk, similarity in hits:
        doc = doc_of[chunk]
        if doc not in seen:
            seen.add(doc)
            documents.append((doc, similarity))
            if limit and len(documents) == limit:
                break
    return documents


def passes_cutoff(top1, cutoff):
    """SimilarityPostprocessor keeps a node unless its score is None or below the cutoff; with similarity-sorted nodes
    the answer path is non-empty iff the top-1 chunk similarity >= cutoff (no cutoff: iff anything was retrieved)."""
    if top1 is None:
        return False
    return True if cutoff is None else top1 >= cutoff


def rejection_rate(rows, cutoff):
    """Share of the rows (``{qid: row}``) whose answer path is empty at ``cutoff`` (top-1 similarity below it)."""
    return sum(not passes_cutoff(row["top1"], cutoff) for row in rows.values()) / len(rows) if rows else 0.0


def hit_at(docs, relevant, k=10):
    return any(doc in relevant for doc, _ in docs[:k])


def calibrate_cutoff(rows, qrels, keep=0.98, grid=GRID, k=10):
    """Pre-registered rule: the highest cutoff that keeps Hit@10 >= ``keep`` x the Hit@10 without a cutoff, on the grid
    and continuously (the highest top-1 similarity of a calibration query at which the rule still holds).

    ``rows`` are the calibration rows of a sweep; a query whose top-1 similarity is below the cutoff counts as a miss.
    """
    qids = list(rows)
    if not qids:
        return {"grid": None, "continuous": None, "hit@10_no_cutoff": 0.0}
    hits = {qid: hit_at(rows[qid]["docs"], set(qrels[qid]), k) for qid in qids}
    base = sum(hits.values()) / len(qids)

    def kept(cutoff):
        return sum(hits[qid] and passes_cutoff(rows[qid]["top1"], cutoff) for qid in qids) / len(qids)
    on_grid = [t for t in grid if kept(t) >= keep * base]
    tops = sorted({rows[qid]["top1"] for qid in qids if rows[qid]["top1"] is not None})
    continuous = [t for t in tops if kept(t) >= keep * base]
    return {"grid": max(on_grid) if on_grid else None, "continuous": max(continuous) if continuous else None,
            "hit@10_no_cutoff": base, "grid_hit@10": {t: kept(t) for t in grid}}


def load_refusal_patterns(path=PATTERNS_FILE):
    """The frozen refusal regex list: a JSON list of regex strings, or an object with a ``patterns`` list. Fails clearly if absent."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} is missing: freeze the refusal patterns from the pilot first (see the 'pilot' command)")
    data = json.loads(path.read_text(encoding="utf-8"))
    patterns = data["patterns"] if isinstance(data, dict) else data
    if not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns):
        raise SystemExit(f"{path} must hold a list of regex strings (or an object with a 'patterns' list)")
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def is_refused(answer, patterns=()):
    """"Empty Response" (the library's empty path) always counts as refused; otherwise the answer is refused when it
    matches one of the frozen regex patterns (strings or compiled, matched case-insensitively anywhere)."""
    text = (answer or "").strip()
    if text.rstrip(".").lower() == EMPTY_RESPONSE.lower():
        return True
    return any((re.search(p, text, re.IGNORECASE) if isinstance(p, str) else p.search(text)) for p in patterns)


def read_cutoff(path=CUTOFF_FILE, key=CUTOFF_KEY):
    """The calibrated SciFact/nomic cutoff the lead wrote after calibration; fails clearly when it is not there."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} is missing: calibrate the cutoff from the SciFact nomic sweep and write "
                         f'{{"{key}": <t>}} there before running the end-to-end jobs')
    data = json.loads(path.read_text(encoding="utf-8"))
    if key not in data or not isinstance(data[key], (int, float)) or isinstance(data[key], bool):
        raise SystemExit(f"{path} has no numeric {key!r}")
    return float(data[key])


def slug(text):
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-")


def sweep_output_name(dataset, model, max_docs=None):
    return f"stock-sweep-{dataset}-{slug(model)}" + (f"-first{max_docs}" if max_docs else "") + ".json"


def endtoend_output_name(chat_model):
    return f"stock-endtoend-{slug(chat_model)}.json"


PILOT_OUTPUT = "stock-pilot.json"


def run_order(claim_ids, seed=ORDER_SEED, conditions=CONDITIONS):
    """(claim id, condition) pairs: sorted ids x conditions, shuffled with ``seed``."""
    items = [(qid, condition) for qid in sorted(claim_ids) for condition in conditions]
    random.Random(seed).shuffle(items)
    return items


def write_json(out, name, payload):
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    (path / name).write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    print(f"wrote {path / name}", flush=True)


# ---------------------------------------------------------------- data (the repo's BEIR loaders and negative groups)

def load_collection(dataset, calib_n=CALIB_N):
    """Corpus, test queries + qrels, calibration queries + qrels and the negative groups, as ``research.sweep`` builds them."""
    from evaluation.research import SCIDOCS_CALIBRATION_SEED, calibration_split
    folder = beir.ensure_beir(dataset)
    corpus = beir.load_corpus(folder)
    test, qrels = beir.load_split(folder, "test")
    calib_name = calibration_split(dataset, "test")
    if calib_name:
        calib_all, calib_qrels = beir.load_split(folder, calib_name)
        calib = beir.sample(calib_all, calib_n)
    else:  # SciDocs: a held-out sample of the test queries, removed from the evaluation queries
        calib = beir.sample(test, calib_n, seed=SCIDOCS_CALIBRATION_SEED)
        calib_qrels = {qid: qrels[qid] for qid in calib}
        test = {qid: text for qid, text in test.items() if qid not in calib}
        qrels = {qid: qrels[qid] for qid in test}
        calib_name = "test (held-out sample, removed from the evaluation queries)"
    offtopic, offtopic_source = negatives.offtopic_group(dataset, negatives.SIZE)
    kinds = negatives.parse_kinds(NEGATIVE_KINDS.get(dataset, DEFAULT_NEGATIVE_KINDS))
    groups, negative_info = negatives.build_groups(kinds, dataset, offtopic)
    return {"corpus": corpus, "test": test, "qrels": qrels, "calib": calib, "calib_qrels": calib_qrels,
            "calibration_split": calib_name, "offtopic": offtopic, "offtopic_source": offtopic_source,
            "negatives": groups, "negative_info": negative_info}


def query_groups(spec):
    """Row groups in sweep order: test, offtopic, calib, then the negative groups (names as in DocMind's sweeps)."""
    return {"test": spec["test"], "offtopic": spec["offtopic"], "calib": spec["calib"], **spec["negatives"]}


# ---------------------------------------------------------------- chunks and embeddings (stock splitter, stock embedder)

def make_embedder(model, endpoint):
    from llama_index.embeddings.ollama import OllamaEmbedding
    return OllamaEmbedding(model_name=model, base_url=endpoint,
                           ollama_additional_kwargs=dict(EMBED_OPTIONS.get(model, {})),
                           client_kwargs={"timeout": 900})


def make_llm(chat_model, endpoint):
    from llama_index.llms.ollama import Ollama
    return Ollama(model=chat_model, base_url=endpoint, temperature=0.0,
                  request_timeout=OPERATIONAL["request_timeout_s"], context_window=OPERATIONAL["context_window"])


def chunk_corpus(corpus):
    """Chunks of ``SentenceSplitter()`` over one Document per corpus entry; chunk ids are ``<doc id>#<n>`` (the library's
    random ids replaced so runs are reproducible; the prev/next links are rewritten to match). Chunks with empty text are
    dropped, as ``VectorStoreIndex`` would skip them."""
    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import RelatedNodeInfo
    nodes = SentenceSplitter().get_nodes_from_documents([Document(text=text, id_=doc_id) for doc_id, text in corpus.items()])
    nodes = [node for node in nodes if node_text(node) != ""]  # VectorStoreIndex skips chunks without content, so do we
    count, renamed = {}, {}
    for node in nodes:
        doc = node.ref_doc_id
        renamed[node.node_id] = f"{doc}#{count.get(doc, 0)}"
        count[doc] = count.get(doc, 0) + 1
    for node in nodes:
        for relation, info in list(node.relationships.items()):
            if isinstance(info, RelatedNodeInfo) and info.node_id in renamed:
                node.relationships[relation] = RelatedNodeInfo(node_id=renamed[info.node_id], node_type=info.node_type)
        node.id_ = renamed[node.node_id]
    return nodes


def node_text(node):
    from llama_index.core.schema import MetadataMode
    return node.get_content(metadata_mode=MetadataMode.EMBED)


def text_digest(nodes):
    return hashlib.sha1("\x00".join(node_text(node) for node in nodes).encode("utf-8")).hexdigest()


def cache_file(cache_dir, dataset, model, max_docs=None):
    return Path(cache_dir) / f"{dataset}-{slug(model)}" f"{'-first' + str(max_docs) if max_docs else ''}.npz"


def embed_texts(texts, embed_model, checkpoint=None, log=print, every=2000):
    """Embed ``texts`` in the order given with the stock ``get_text_embedding_batch`` (batches of the library default
    size); a partial matrix is kept in ``checkpoint`` so an interrupted run resumes."""
    done = np.zeros((0, 0), dtype=np.float32)
    if checkpoint:
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
    if checkpoint and Path(checkpoint).exists():
        done = np.load(checkpoint)
        log(f"  resuming from {len(done)} embedded chunks")
    parts = [done] if len(done) else []
    start, count = len(done), len(done)
    began = time.perf_counter()
    while start < len(texts):
        batch = embed_model.get_text_embedding_batch(texts[start:start + every])
        parts.append(np.asarray(batch, dtype=np.float32))
        start += every
        count = min(start, len(texts))
        if checkpoint:
            np.save(checkpoint, np.concatenate(parts))
        log(f"  embedded {count}/{len(texts)} chunks ({time.perf_counter() - began:.0f}s)")
    matrix = np.concatenate(parts) if parts else np.zeros((0, 0), dtype=np.float32)
    if checkpoint and Path(checkpoint).exists():
        Path(checkpoint).unlink()
    return matrix


def load_or_embed(corpus, embed_model, cache_path, log=print):
    """(nodes, float32 matrix of their embeddings, seconds spent embedding); embeddings come from ``cache_path`` when valid."""
    started = time.perf_counter()
    nodes = chunk_corpus(corpus)
    log(f"  {len(corpus)} documents -> {len(nodes)} chunks in {time.perf_counter() - started:.0f}s")
    cache_path = Path(cache_path)
    digest = text_digest(nodes)
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if str(cached["digest"]) == digest and len(cached["embeddings"]) == len(nodes):
            log(f"  embeddings loaded from {cache_path}")
            return nodes, cached["embeddings"], 0.0
        log("  cache does not match the chunks; re-embedding")
    began = time.perf_counter()
    matrix = embed_texts([node_text(node) for node in nodes], embed_model,
                         checkpoint=cache_path.with_suffix(".partial.npy"), log=log)
    seconds = time.perf_counter() - began
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, embeddings=matrix, digest=np.array(digest), model=np.array(embed_model.model_name))
    return nodes, matrix, seconds


class DenseIndex:
    """Brute-force cosine search over the chunk embeddings: the arithmetic of the stock in-memory vector store
    (``dot / (|a| |b|)``, top-k by similarity), vectorised. ``verify_against_stock`` compares it with the real retriever."""

    def __init__(self, nodes, matrix):
        self.doc_of = [node.ref_doc_id for node in nodes]
        self.node_ids = [node.node_id for node in nodes]
        self.matrix = np.asarray(matrix, dtype=np.float64)
        self.norms = np.linalg.norm(self.matrix, axis=1)
        self.chunks_of = {}
        for position, doc in enumerate(self.doc_of):
            self.chunks_of.setdefault(doc, []).append(position)

    def similarities(self, vector):
        vector = np.asarray(vector, dtype=np.float64)
        return (self.matrix @ vector) / (self.norms * np.linalg.norm(vector))

    def search(self, vector, depth=DEPTH, exclude_docs=()):
        """Top ``depth`` chunks as ``[(chunk index, similarity)]``, best first, skipping the chunks of ``exclude_docs``."""
        scores = self.similarities(vector)
        for doc in exclude_docs:
            scores[self.chunks_of.get(doc, [])] = -np.inf
        take = min(depth, len(scores))
        top = np.argpartition(-scores, take - 1)[:take]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(i), float(scores[i])) for i in top if np.isfinite(scores[i])]


def build_stock_index(nodes, matrix, embed_model):
    """The stock in-memory ``VectorStoreIndex`` over ``nodes`` whose embeddings are already known (it embeds only nodes without one)."""
    from llama_index.core import VectorStoreIndex
    for node, vector in zip(nodes, matrix, strict=True):
        node.embedding = vector.tolist()
    return VectorStoreIndex(nodes=list(nodes), embed_model=embed_model)


def verify_against_stock(nodes, matrix, embed_model, queries, vectors, depth=DEPTH, size=VERIFY_CHUNKS):
    """Run queries through the real ``VectorIndexRetriever`` (top_k = depth) over the first ``size`` chunks (the stock vector
    store converts every embedding to a numpy array per query, too slow and heavy for a 60k-chunk index) and compare chunk
    ids and similarities with ``DenseIndex`` over the same chunks."""
    from llama_index.core.indices.vector_store.retrievers import VectorIndexRetriever
    from llama_index.core.schema import QueryBundle
    nodes, matrix = list(nodes[:size]), matrix[:size]
    dense = DenseIndex(nodes, matrix)
    retriever = VectorIndexRetriever(build_stock_index(nodes, matrix, embed_model), similarity_top_k=depth)
    worst, same = 0.0, True
    for text, vector in zip(queries, vectors, strict=True):
        stock = retriever.retrieve(QueryBundle(query_str=text, embedding=list(vector)))
        mine = dense.search(vector, depth)
        same &= [n.node.node_id for n in stock] == [dense.node_ids[i] for i, _ in mine]
        worst = max(worst, max(abs(n.score - s) for n, (_, s) in zip(stock, mine, strict=True)))
    return {"queries": len(queries), "same_chunk_ids": bool(same), "max_abs_similarity_diff": worst}


# ---------------------------------------------------------------- sweep

def embed_queries(embed_model, texts, log=print):
    """One vector per distinct text. Raw query text, no prefix; the same Ollama call as ``get_query_embedding`` (no query instruction)."""
    distinct = list(dict.fromkeys(texts))
    began = time.perf_counter()
    matrix = embed_model.get_text_embedding_batch(distinct)
    log(f"  embedded {len(distinct)} distinct queries in {time.perf_counter() - began:.0f}s")
    return dict(zip(distinct, matrix, strict=True)), time.perf_counter() - began


def row_for(dense, text, vector, exclude_docs=()):
    docs = collapse_to_documents(dense.search(vector, DEPTH, exclude_docs), dense.doc_of)
    return {"query": text, "top1": docs[0][1] if docs else None, "docs": [[doc, round(sim, 6)] for doc, sim in docs]}


def sweep(args):
    defaults = verify_defaults()
    model, default_endpoint = EMBEDDERS[args.embedder]
    endpoint = args.endpoint or default_endpoint
    started = time.perf_counter()
    spec = load_collection(args.dataset)
    print(f"  collection and query groups loaded in {time.perf_counter() - started:.0f}s", flush=True)
    corpus = spec["corpus"]
    if args.max_docs:
        corpus = dict(list(corpus.items())[:args.max_docs])
    groups = query_groups(spec)
    if args.max_queries:
        groups = {name: dict(list(queries.items())[:args.max_queries]) for name, queries in groups.items()}
    print(f"  {args.dataset} / {model}: {len(corpus)} documents; groups " +
          ", ".join(f"{name} {len(queries)}" for name, queries in groups.items()), flush=True)
    embed_model = make_embedder(model, endpoint)
    nodes, matrix, embed_seconds = load_or_embed(corpus, embed_model, cache_file(args.cache_dir, args.dataset, model, args.max_docs))
    dense = DenseIndex(nodes, matrix)
    index_seconds = time.perf_counter() - started
    texts = [text for queries in groups.values() for text in queries.values()]
    vectors, query_embed_seconds = embed_queries(embed_model, texts)
    began = time.perf_counter()
    rows = {name: {qid: row_for(dense, text, vectors[text]) for qid, text in queries.items()} for name, queries in groups.items()}
    near = {}
    for qid in groups["test"]:  # near-topic: the query with the chunks of its judged documents left out of retrieval
        judged = sorted(spec["qrels"][qid])
        near[qid] = {**row_for(dense, groups["test"][qid], vectors[groups["test"][qid]], judged), "excluded_docs": len(judged)}
    rows["near_topic"] = near
    retrieval_seconds = time.perf_counter() - began
    sample = [(text, vectors[text]) for text in list(dict.fromkeys(texts))[:args.verify]]
    check = verify_against_stock(nodes, matrix, embed_model, [t for t, _ in sample], [v for _, v in sample]) if sample else None
    print(f"  retrieval {retrieval_seconds:.1f}s; stock-retriever check: {check}", flush=True)
    per_doc = {}
    for doc in dense.doc_of:
        per_doc[doc] = per_doc.get(doc, 0) + 1
    payload = {"experiment": "stock-sweep", "system": SYSTEM, "dataset": args.dataset, "embedding": model, "endpoint": endpoint,
               "defaults": defaults, "operational": OPERATIONAL, "depth_chunks": DEPTH, "max_docs": args.max_docs,
               "documents": len(corpus), "documents_without_chunks": len(corpus) - len(set(dense.doc_of)), "chunks": len(nodes), "documents_with_several_chunks": sum(c > 1 for c in per_doc.values()),
               "split": "test", "calibration_split": spec["calibration_split"], "test_queries": len(groups["test"]),
               "calibration_queries": len(groups["calib"]), "offtopic_source": spec["offtopic_source"],
               "negatives": spec["negative_info"], "group_sizes": {name: len(r) for name, r in rows.items()},
               "index_seconds": round(index_seconds, 1), "embed_seconds": round(embed_seconds, 1),
               "query_embed_seconds": round(query_embed_seconds, 1), "retrieval_seconds": round(retrieval_seconds, 1),
               "seconds": round(time.perf_counter() - started, 1), "verified_against_stock_retriever": check,
               "generated": time.strftime("%Y-%m-%d %H:%M"), "rows": rows}
    write_json(args.out, sweep_output_name(args.dataset, model, args.max_docs), payload)


# ---------------------------------------------------------------- end to end

def recording_retriever(inner):
    """Transparent wrapper: forwards to the stock retriever and keeps the last result (before any postprocessor) and its time."""
    from llama_index.core.base.base_retriever import BaseRetriever

    class Recording(BaseRetriever):
        def __init__(self):
            super().__init__()
            self.inner, self.last, self.last_ms = inner, [], 0.0

        def _retrieve(self, query_bundle):
            began = time.perf_counter()
            self.last = self.inner.retrieve(query_bundle)
            self.last_ms = (time.perf_counter() - began) * 1000
            return self.last
    return Recording()


def node_record(node):
    return {"node_id": node.node.node_id, "doc_id": node.node.ref_doc_id, "score": node.score}


def build_engine(retriever, llm, cutoff=None):
    from llama_index.core.postprocessor import SimilarityPostprocessor
    from llama_index.core.query_engine import RetrieverQueryEngine
    return RetrieverQueryEngine.from_args(
        retriever, llm=llm, node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=cutoff)] if cutoff is not None else None)


def ask(engine, recorder, question, vector=None):
    """One call through the stock query engine. ``vector`` is the question's embedding computed in advance (the very Ollama
    call the retriever would make, batched ahead so the 6 GB GPU does not swap nomic and the chat model on every call);
    the retriever uses it as given."""
    from llama_index.core.schema import QueryBundle
    query = question if vector is None else QueryBundle(query_str=question, embedding=[float(x) for x in vector])
    began = time.perf_counter()
    response = engine.query(query)
    ms = round((time.perf_counter() - began) * 1000)
    used = list(response.source_nodes)
    return {"answer": str(response), "retrieved": [node_record(n) for n in recorder.last], "used": [node_record(n) for n in used],
            "empty_path": not used, "ms": ms, "retrieve_ms": round(recorder.last_ms)}


def load_partial(path):
    done = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["key"]] = row
    return done


def append_partial(path, row):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, default=str) + "\n")


def scifact_index(embed_model, cache_dir, log=print):
    """(BEIR folder, corpus, chunks, chunk embeddings) of the full SciFact corpus, nomic embeddings cached."""
    folder = beir.ensure_beir("scifact")
    corpus = beir.load_corpus(folder)
    nodes, matrix, _ = load_or_embed(corpus, embed_model, cache_file(cache_dir, "scifact", NOMIC), log)
    return folder, corpus, nodes, matrix


def run_endtoend(args):
    cutoff = read_cutoff(args.cutoff_file)  # fails before anything is built when the lead has not written it
    defaults = verify_defaults()
    started = time.perf_counter()
    embed_model = make_embedder(NOMIC, args.endpoint)
    folder, corpus, nodes, matrix = scifact_index(embed_model, args.cache_dir)
    claims, qrels = beir.load_split(folder, "test")
    removed = sorted({doc for qid in claims for doc in qrels[qid]})
    gone = set(removed)
    keep = [i for i, node in enumerate(nodes) if node.ref_doc_id not in gone]
    index = build_stock_index([nodes[i] for i in keep], matrix[keep], embed_model)
    print(f"  removed {len(removed)} judged documents; {len(corpus) - len(removed)} documents, {len(keep)} chunks indexed", flush=True)
    retriever = index.as_retriever()
    if retriever._similarity_top_k != PREREGISTERED["similarity_top_k"]:
        raise SystemExit(f"default retriever top_k is {retriever._similarity_top_k}, not {PREREGISTERED['similarity_top_k']}")
    recorder = recording_retriever(retriever)
    llm = make_llm(args.chat_model, args.endpoint)
    engines = {"no_cutoff": build_engine(recorder, llm), "cutoff": build_engine(recorder, llm, cutoff)}
    order = run_order(claims, args.order_seed)
    if args.limit:
        order = order[:args.limit]
    out_name = endtoend_output_name(args.chat_model)
    partial = Path(args.out) / (out_name + ".partial.jsonl")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    done = load_partial(partial)
    print(f"  {len(order)} calls ({len(done)} already done), model {args.chat_model}, cutoff {cutoff}", flush=True)
    questions = {qid: claim_to_question(claims[qid]) for qid, _ in order}
    vectors, query_embed_seconds = embed_queries(embed_model, list(questions.values()))
    for number, (qid, condition) in enumerate(order, 1):
        key = f"{qid}|{condition}"
        if key in done:
            continue
        question = questions[qid]
        row = {"key": key, "id": qid, "claim": claims[qid], "query": question, "condition": condition, "order": number,
               "relevant": sorted(qrels[qid]), **ask(engines[condition], recorder, question, vectors[question])}
        done[key] = row
        append_partial(partial, row)
        if number % 25 == 0:
            print(f"  {number}/{len(order)}", flush=True)
    records = [done[f"{qid}|{condition}"] for qid, condition in order if f"{qid}|{condition}" in done]
    summary = {condition: {"n": sum(r["condition"] == condition for r in records),
                           "empty_path": sum(r["empty_path"] for r in records if r["condition"] == condition),
                           "mean_ms": float(np.mean([r["ms"] for r in records if r["condition"] == condition] or [0]))}
               for condition in CONDITIONS}
    payload = {"experiment": "stock-endtoend", "system": SYSTEM, "chat_model": args.chat_model, "embedding": NOMIC,
               "endpoint": args.endpoint, "temperature": 0.0, "defaults": defaults, "operational": OPERATIONAL,
               "cutoff": cutoff, "cutoff_source": f"{args.cutoff_file}:{CUTOFF_KEY}", "claims": len(claims),
               "order_seed": args.order_seed, "removed_judged": {"count": len(removed), "ids": removed},
               "indexed_documents": len(corpus) - len(removed), "indexed_chunks": len(keep), "summary": summary,
               "query_embedding": "all questions embedded in one batch before the calls (same nomic call as the retriever's own)",
               "query_embed_seconds": round(query_embed_seconds, 1),
               "limit": args.limit or None, "seconds": round(time.perf_counter() - started),
               "generated": time.strftime("%Y-%m-%d %H:%M"), "records": records}
    write_json(args.out, out_name, payload)
    partial.unlink(missing_ok=True)


def run_pilot(args):
    """20 SciFact train claims (seed 13) x the chat models, no cutoff, full index; the answers are for freezing the refusal patterns."""
    defaults = verify_defaults()
    started = time.perf_counter()
    embed_model = make_embedder(NOMIC, args.endpoint)
    folder, corpus, nodes, matrix = scifact_index(embed_model, args.cache_dir)
    claims, qrels = beir.load_split(folder, "train")
    claims = beir.sample(claims, args.n, SAMPLE_SEED)
    index = build_stock_index(nodes, matrix, embed_model)
    recorder = recording_retriever(index.as_retriever())
    partial = Path(args.out) / (PILOT_OUTPUT + ".partial.jsonl")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    done = load_partial(partial)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    questions = {qid: claim_to_question(claims[qid]) for qid in claims}
    vectors, _ = embed_queries(embed_model, list(questions.values()))
    for model in models:
        engine = build_engine(recorder, make_llm(model, args.endpoint))
        for qid in sorted(claims):
            key = f"{model}|{qid}"
            if key in done:
                continue
            question = questions[qid]
            done[key] = {"key": key, "model": model, "id": qid, "claim": claims[qid], "query": question,
                         "relevant": sorted(qrels[qid]), **ask(engine, recorder, question, vectors[question])}
            append_partial(partial, done[key])
        print(f"  pilot {model} done", flush=True)
    records = [done[f"{model}|{qid}"] for model in models for qid in sorted(claims)]
    payload = {"experiment": "stock-pilot", "system": SYSTEM, "embedding": NOMIC, "endpoint": args.endpoint, "temperature": 0.0,
               "claims": len(claims), "sample_seed": SAMPLE_SEED, "split": "train", "models": models, "defaults": defaults,
               "operational": OPERATIONAL, "note": "pilot answers are not test data; no cutoff; full SciFact index; the first "
               f"{args.n} of the seed-13 calibration sample", "seconds": round(time.perf_counter() - started),
               "generated": time.strftime("%Y-%m-%d %H:%M"), "records": records}
    write_json(args.out, PILOT_OUTPUT, payload)
    partial.unlink(missing_ok=True)


# ---------------------------------------------------------------- command line

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sweep", "endtoend", "pilot"):
        p = sub.add_parser(name)
        p.add_argument("--out", default=OUT)
        p.add_argument("--cache-dir", default=CACHE_DIR)
    p = sub.choices["sweep"]
    p.add_argument("--dataset", choices=COLLECTIONS, required=True)
    p.add_argument("--embedder", choices=list(EMBEDDERS), required=True)
    p.add_argument("--endpoint", default=None, help="Ollama endpoint (default: 11435 for nomic, 11434 for all-minilm)")
    p.add_argument("--max-docs", type=int, default=0, help="Index only the first N documents (timing samples)")
    p.add_argument("--max-queries", type=int, default=0, help="First N queries of every group (smoke tests)")
    p.add_argument("--verify", type=int, default=20, help="Queries compared with the stock VectorIndexRetriever")
    p = sub.choices["endtoend"]
    p.add_argument("--chat-model", required=True)
    p.add_argument("--endpoint", default=GPU, help="Ollama endpoint for the chat model and nomic")
    p.add_argument("--cutoff-file", default=CUTOFF_FILE)
    p.add_argument("--order-seed", type=int, default=ORDER_SEED)
    p.add_argument("--limit", type=int, default=0, help="Only the first N calls of the shuffled order (timing samples)")
    p = sub.choices["pilot"]
    p.add_argument("--models", default=",".join(CHAT_MODELS))
    p.add_argument("--endpoint", default=GPU)
    p.add_argument("--n", type=int, default=PILOT_CLAIMS)
    sub.add_parser("defaults")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "defaults":
        print(json.dumps(library_defaults(), indent=1))
        return
    {"sweep": sweep, "endtoend": run_endtoend, "pilot": run_pilot}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
