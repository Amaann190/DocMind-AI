"""Round eight, E10: FiQA completion (cross-encoder re-rank, cross-encoder gate scores, classifier negatives).

Pre-registration: "R8 pre-registration" in ``.claude/plans/claims.md``. Two sub-commands, both writing into ``--out``:

* ``fiqa``: indexes FiQA once (as ``research sweep`` does) and writes
  - ``e10-scifact-train-fiqa-<embedder>.json``: the 300 SciFact *train* claims (``beir.sample(train, 300, 13)``, disjoint from the SciFact test
    claims that are FiQA's off-topic group) run through the same ``round4`` retrieval as every sweep group (same row format, ``rows``
    group ``scifact_train``), the negatives of the FiQA classifier;
  - ``e10-rerank-fiqa-<embedder>.json``: for the 648 test and 100 calibration (dev, seed 13) queries the plain RRF list (100 + 100 candidates,
    RRF k = 60, exactly ``retrieval_ext.plain_rankings``), its top-50 ``pool``, and the cross-encoder (ms-marco-MiniLM-L-6-v2) re-ranking of that pool
    (``rerank`` = top 10, ``rerank_scores`` aligned with ``pool``), plus nDCG@10 of both. The saved sweep lists hold only the top 10, so the pool needs
    the index again; this job is that re-run for test + calibration only (no negative groups, no BM25-only or floor configurations).
* ``ce-gate``: cross-encoder scores of the top-10 ``refill_hybrid_no_floor`` lists of a FiQA sweep for the groups test, calib, offtopic, neg_quora,
  neg_squad, written as ``ce-gate-fiqa-<embedder>.jsonl`` in the cache format of ``paper/analysis/round5/cross_encoder_gate.py``
  (``collection, embedder, group, qid, docs, scores``). Offline, CPU only, no index. Copy or append the lines to
  ``paper/analysis/round5/out/cache/ce_scores.jsonl`` and the round-five script skips them.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from evaluation import beir, research, retrieval_ext, stats  # noqa: E402
from evaluation.public import ndcg_at_k  # noqa: E402

CROSS_ENCODER = retrieval_ext.CROSS_ENCODER
LIST_KEY = "refill_hybrid_no_floor"
CE_GROUPS = ("test", "calib", "offtopic", "neg_quora", "neg_squad")
EMBEDDER_LABELS = {"nomic-embed-text:latest": "nomic", "all-minilm:latest": "minilm"}
SCIFACT_TRAIN_N = 300
K = 10
BATCH_PAIRS = 128
ROUND7_PLAIN = "paper/results/round7/sweep-fiqa-{slug}-round4-refill.json"


def embedder_label(model):
    """``nomic`` / ``minilm`` as used by the round-five analysis cache; other models keep their slug."""
    return EMBEDDER_LABELS.get(model, research.slug(model))


def scifact_train_claims(n=SCIFACT_TRAIN_N, seed=13):
    """The SciFact train claims used as FiQA classifier negatives: ``beir.sample(train queries, n, seed)`` (its first 100 are the E7 calibration claims)."""
    return beir.sample(beir.load_split(beir.ensure_beir("scifact"), "train")[0], n, seed)


def document_text(corpus_row):
    """Cross-encoder input of a BEIR document: title and text joined by one space (as ``cross_encoder_gate.py`` does)."""
    return (corpus_row.get("title") or "").strip() + " " + (corpus_row.get("text") or "").strip()


def load_corpus_text(dataset):
    docs = {}
    with (beir.ensure_beir(dataset) / "corpus.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            docs[row["_id"]] = document_text(row)
    return docs


def pool_of(dense, sparse, depth=retrieval_ext.RERANK_DEPTH):
    """The plain RRF list over the two candidate lists [(doc, score)] and its top ``depth`` documents (the cross-encoder's pool)."""
    full = retrieval_ext.rrf_fusion([[d for d, _ in dense], [d for d, _ in sparse]])
    return full, full[:depth]


def reorder(pool, scores):
    """``pool`` sorted by descending score (stable, ties keep pool order)."""
    return [doc for doc, _ in sorted(zip(pool, scores, strict=True), key=lambda item: -item[1])]


def mean_ndcg(lists, qrels, k=K):
    values = [ndcg_at_k(ranked, qrels[qid], k) for qid, ranked in lists.items()]
    return sum(values) / len(values) if values else 0.0


def load_ce(batch=32):
    import torch
    from sentence_transformers import CrossEncoder
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    return CrossEncoder(CROSS_ENCODER, max_length=512, device="cpu", local_files_only=True)


# ---------------------------------------------------------------- fiqa (index, re-rank, SciFact train negatives)

def limit_corpus(corpus, qrels_by_query, n_docs):
    """Smoke-test corpus: every judged document of the given queries plus the first documents of the corpus up to ``n_docs`` in all."""
    keep = {doc for judged in qrels_by_query.values() for doc in judged}
    for doc in corpus:
        if len(keep) >= n_docs:
            break
        keep.add(doc)
    return {doc: text for doc, text in corpus.items() if doc in keep}


def run_fiqa(args):
    from llama_index.core import Document

    from evaluation import round4
    from utils.llama_index import create_index
    started = time.perf_counter()
    folder = beir.ensure_beir("fiqa")
    corpus = beir.load_corpus(folder)
    test, qrels = beir.load_split(folder, "test")
    calib_all, calib_qrels = beir.load_split(folder, research.calibration_split("fiqa", "test"))
    calib = beir.sample(calib_all, args.calib)
    train = scifact_train_claims(args.n_train)
    if args.limit_queries:
        test = beir.sample(test, args.limit_queries)
        calib = dict(list(calib.items())[:args.limit_queries])
        train = dict(list(train.items())[:args.limit_queries])
    all_qrels = {**qrels, **calib_qrels}
    if args.limit_docs:
        corpus = limit_corpus(corpus, {qid: all_qrels[qid] for qid in (*test, *calib)}, args.limit_docs)
    text_by_id = load_corpus_text("fiqa")
    label = embedder_label(args.model)
    print(f"  fiqa {len(corpus)} documents; test {len(test)}, calib {len(calib)}, scifact_train {len(train)}", flush=True)
    with research.live_state(args.endpoint, args.model) as st:
        round4.limit_embedding_threads(st.session_state["embedding_model"])
        index = create_index([Document(text=text, metadata={"file_name": f"{doc_id}.txt"}) for doc_id, text in corpus.items()])
        index_seconds = time.perf_counter() - started
        print(f"  indexed in {index_seconds:.0f}s", flush=True)
        research.cache_query_embeddings(index)
        began = time.perf_counter()
        train_rows = round4.run_queries(index, {"scifact_train": train}, {}, K, True)
        train_seconds = time.perf_counter() - began
        research.write(args.out, f"e10-scifact-train-fiqa-{research.slug(args.model)}.json",
                       {"experiment": "e10-scifact-train", "dataset": "fiqa", "embedding": args.model, "rows": train_rows, "n": len(train),
                        "sample_seed": 13, "source": "beir.sample(SciFact train queries, 300, 13); same round4 --refill retrieval as the sweep groups",
                        "index_seconds": round(index_seconds, 1), "seconds": round(train_seconds, 1), "generated": time.strftime("%Y-%m-%d %H:%M")})
        began = time.perf_counter()
        signals = retrieval_ext.PlainSignals(corpus, index.as_retriever(similarity_top_k=400))
        plain = {}
        for kind, queries in (("test", test), ("calib", calib)):
            for number, (qid, text) in enumerate(queries.items(), 1):
                full, pool = pool_of(signals.dense(text), signals.sparse(text))
                plain[(kind, qid)] = {"query": text, "rrf_plain": full[:K], "pool": pool}
                if number % 100 == 0:
                    print(f"  plain candidates {kind}: {number}/{len(queries)}", flush=True)
        candidate_seconds = time.perf_counter() - began
        print(f"  plain candidates {candidate_seconds:.0f}s", flush=True)
    model = load_ce()
    began = time.perf_counter()
    pairs = 0
    rows = {"test": {}, "calib": {}}
    items = list(plain.items())
    for start in range(0, len(items), 4):
        batch = items[start:start + 4]
        flat = [(row["query"], text_by_id[doc]) for _, row in batch for doc in row["pool"]]
        scores = [float(s) for s in model.predict(flat, batch_size=32, show_progress_bar=False)] if flat else []
        pairs += len(flat)
        offset = 0
        for (kind, qid), row in batch:
            own = scores[offset:offset + len(row["pool"])]
            offset += len(row["pool"])
            rows[kind][qid] = {**row, "rerank": reorder(row["pool"], own)[:K], "rerank_scores": own}
        done = start + len(batch)
        if done % 100 < 4:
            print(f"  rerank {done}/{len(items)} ({pairs / (time.perf_counter() - began):.1f} pairs/s)", flush=True)
    rerank_seconds = time.perf_counter() - began
    summary = {}
    for kind, qr in (("test", qrels), ("calib", calib_qrels)):
        plain_lists = {qid: row["rrf_plain"] for qid, row in rows[kind].items()}
        rerank_lists = {qid: row["rerank"] for qid, row in rows[kind].items()}
        a = [ndcg_at_k(rerank_lists[q], qr[q], K) for q in rows[kind]]
        b = [ndcg_at_k(plain_lists[q], qr[q], K) for q in rows[kind]]
        summary[kind] = {"n": len(a), "ndcg@10_rrf_plain": mean_ndcg(plain_lists, qr), "ndcg@10_rerank": mean_ndcg(rerank_lists, qr),
                         "paired_rerank_vs_rrf_plain": stats.paired_bootstrap(a, b)}
    check = round7_check(rows, label)
    payload = {"experiment": "e10-rerank", "dataset": "fiqa", "embedding": args.model, "embedder": label, "reranker": CROSS_ENCODER,
               "pool_depth": retrieval_ext.RERANK_DEPTH, "candidate_depth": retrieval_ext.CANDIDATE_DEPTH, "rrf_k": retrieval_ext.RRF_K, "k": K,
               "corpus_docs": len(corpus), "smoke": bool(args.limit_docs or args.limit_queries), "summary": summary, "round7_check": check,
               "rows": rows, "index_seconds": round(index_seconds, 1), "train_rows_seconds": round(train_seconds, 1),
               "candidate_seconds": round(candidate_seconds, 1), "rerank_seconds": round(rerank_seconds, 1), "rerank_pairs": pairs,
               "seconds": round(time.perf_counter() - started), "generated": time.strftime("%Y-%m-%d %H:%M")}
    research.write(args.out, f"e10-rerank-fiqa-{research.slug(args.model)}.json", payload)
    print(json.dumps({"summary": summary, "round7_check": check}, indent=1)[:2000])


def round7_check(rows, label):
    """Share of test queries whose rrf_plain list equals the round-seven plain sweep's (None when that file is absent or the run is a smoke test)."""
    path = Path(ROUND7_PLAIN.format(slug={"nomic": "nomic-embed-text-latest-plain", "minilm": "all-minilm-latest-plain"}.get(label, label)))
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))["rows"]["test"]
    shared = [qid for qid in rows["test"] if qid in saved and "rrf_plain" in saved[qid]]
    same = sum(rows["test"][qid]["rrf_plain"] == saved[qid]["rrf_plain"] for qid in shared)
    return {"compared": len(shared), "identical_lists": same}


# ---------------------------------------------------------------- ce-gate (offline scores of saved lists)

def ce_records_done(path):
    done = set()
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            done.add((record["group"], record["qid"]))
    return done


def ce_work(rows, groups=CE_GROUPS, key=LIST_KEY):
    """[(group, qid, query, docs)] for every query of the groups present in the sweep (documents distinct, saved order)."""
    return [(group, qid, row["query"], list(dict.fromkeys(row[key]))) for group in groups if group in rows for qid, row in rows[group].items()]


def run_ce_gate(args):
    sweep = json.loads(Path(args.sweep).read_text(encoding="utf-8"))
    label = embedder_label(sweep["embedding"])
    work = ce_work(sweep["rows"])
    if args.limit:
        counts, limited = {}, []
        for item in work:
            counts[item[0]] = counts.get(item[0], 0) + 1
            if counts[item[0]] <= args.limit:
                limited.append(item)
        work = limited
    out = Path(args.ce_out) if args.ce_out else Path(args.out) / f"ce-gate-fiqa-{label}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = ce_records_done(out)
    todo = [item for item in work if (item[0], item[1]) not in done]
    print(f"  {len(todo)} queries to do, {len(work) - len(todo)} done ({sweep['dataset']} / {label})", flush=True)
    docs = load_corpus_text(sweep["dataset"])
    model = load_ce()
    began = time.perf_counter()
    pairs = 0
    with out.open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), 16):
            batch = todo[start:start + 16]
            flat = [(text, docs[doc]) for _, _, text, ds in batch for doc in ds]
            scores = [float(s) for s in model.predict(flat, batch_size=32, show_progress_bar=False)] if flat else []
            pairs += len(flat)
            offset = 0
            for group, qid, _, ds in batch:
                handle.write(json.dumps({"collection": sweep["dataset"], "embedder": label, "group": group, "qid": qid, "docs": ds,
                                         "scores": scores[offset:offset + len(ds)]}) + "\n")
                offset += len(ds)
            handle.flush()
            if (start // 16) % 10 == 0:
                print(f"  {start + len(batch)}/{len(todo)} queries ({pairs / (time.perf_counter() - began):.1f} pairs/s)", flush=True)
    seconds = round(time.perf_counter() - began)
    print(f"  scored {pairs} pairs in {seconds}s", flush=True)
    if not args.limit:
        Path(str(out).removesuffix(".jsonl") + ".done.json").write_text(
            json.dumps({"experiment": "e10-ce-gate", "sweep": Path(args.sweep).name, "dataset": sweep["dataset"], "embedder": label,
                        "reranker": CROSS_ENCODER, "list": LIST_KEY, "groups": list(CE_GROUPS), "queries": len(work), "pairs_last_run": pairs,
                        "seconds_last_run": seconds}, indent=1), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fiqa")
    p.add_argument("--endpoint", default="http://localhost:11434")
    p.add_argument("--model", default="nomic-embed-text:latest", help="Embedding model")
    p.add_argument("--out", default="paper/results/round8")
    p.add_argument("--calib", type=int, default=100)
    p.add_argument("--n-train", type=int, default=SCIFACT_TRAIN_N)
    p.add_argument("--limit-docs", type=int, default=0, help="Timing runs: index only this many documents (judged ones kept)")
    p.add_argument("--limit-queries", type=int, default=0, help="Timing runs: only this many queries per group")
    p = sub.add_parser("ce-gate")
    p.add_argument("--sweep", required=True, help="FiQA sweep JSON of round seven (nomic or all-minilm)")
    p.add_argument("--out", default="paper/results/round8", help="Output folder (file ce-gate-fiqa-<embedder>.jsonl, resumable)")
    p.add_argument("--ce-out", default="", help="Output jsonl path instead of the default file name")
    p.add_argument("--limit", type=int, default=0, help="Timing runs: at most N queries per group")
    args = parser.parse_args(argv)
    {"fiqa": run_fiqa, "ce-gate": run_ce_gate}[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
