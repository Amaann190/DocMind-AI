"""Round eight, E7: missing evidence with power. Chunk capture, offline gate inputs and the floor-emulation check.

Pre-registration: "R8 pre-registration" in ``.claude/plans/claims.md``. The live part is ``evaluation.endtoend`` with
``--save-chunks``; this module holds what the offline gates need.

* ``ChunkRecorder`` wraps DocMind's ``HybridRetriever``; for every call it stores the chunks the retriever returned (text, document,
  dense similarity, keyword-evidence flag), the first ten candidates of the ranked list, and how many ranked candidates would survive
  each evidence floor of the grid. Retrieval itself is DocMind's own code (the wrapper only spies on ``_rank_candidates``).
* ``python -m evaluation.e7 chunks --index noevidence|full``: retrieval only (no chat model) on the index without the judged documents
  of all 300 test claims, or on the full index (300 test claims, plus the 100 SciFact train calibration claims); writes
  ``e7-chunks-<index>.json``. Also runs DocMind's real floor-0.60 / 0.50 retrieval for each query and stores its emptiness, as a check
  of the offline emulation.
* ``python -m evaluation.e7 suff``: offline LLM sufficiency scores (log-odds of Yes, ``evaluation.sufficiency`` scoring) of the chunk
  sets, resumable jsonl.
* ``python -m evaluation.e7 validate``: rebuilds the round-seven setting (index without the judged documents of the 100 claims) and
  compares the floor-0.60 emulation, and DocMind's real floor-0.60 retrieval, with the round-seven live decisions.
* Pure helpers for the analysis: ``floor_empty``, ``emulate_floor``, ``max_sim``, ``has_judged``, ``highest_threshold``.

Gate rule of the pre-registration: a gate that rejects a claim makes it count as refused; otherwise the no_floor answer stands. G1 is
DocMind's floor 0.60 (``floor_empty(info, 0.60)``: no ranked candidate survives, i.e. DocMind's retrieval at that floor is empty),
G2 max dense similarity of the chunks >= t, G3/G4 sufficiency scores >= t, with t calibrated on the full index (``highest_threshold``).
"""
import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from evaluation import beir, research, sufficiency

SEED = 20261205
OUT = "paper/results/round8"
CHUNK_FILES = {"noevidence": "e7-chunks-noevidence.json", "full": "e7-chunks-full.json"}
VALIDATION_FILE = "e7-validate-round7.json"
ROUND7_FILES = ("endtoend-llama3-latest-noevidence.json", "endtoend-qwen2.5-7b-noevidence.json", "endtoend-llama3.2-3b-noevidence.json")
FLOOR_GRID = tuple(research.FLOORS)
DOCMIND_FLOOR = 0.60
TOP_CANDIDATES = 10
TOP_K = 3
CALIBRATION_KEEP = 0.98
SUFF_GATES = {"g3": ("llama3.1:8b", "p1"), "g4": ("qwen2.5:7b", "p2")}


# ---------------------------------------------------------------- recording

def floor_key(floor):
    return f"{floor:.2f}"


def chunk_entry(rank, node, hits):
    """One returned chunk: its text, document, dense similarity (0.0 for a keyword-only candidate) and keyword-evidence flag."""
    metadata = node.node.metadata or {}
    return {"rank": rank, "node_id": node.node.node_id, "doc": metadata.get("file_name", "").removesuffix(".txt"),
            "sim": float(node.score or 0.0), "kw": node.node.node_id in hits, "text": node.node.get_content()}


def survives(similarity, keyword, floor):
    """DocMind's credibility rule for a ranked candidate at ``floor`` (``HybridRetriever._is_credible``, cutoff 0.3 already applied)."""
    return bool(keyword) or similarity >= floor


def retrieval_info(nodes, ranked, vector_scores, hits, files, query=None, floors=FLOOR_GRID):
    """Record of one retrieval.

    ``nodes`` is what ``retrieve`` returned (the chunks passed to the model), ``ranked`` the no-floor ranked list of
    (node id, RRF score), ``vector_scores`` {node id: dense similarity}, ``hits`` the keyword-evidence node ids,
    ``files`` {node id: document id}.
    """
    candidates = [{"node_id": node_id, "doc": files.get(node_id, ""), "sim": float(vector_scores.get(node_id, 0.0)),
                   "kw": node_id in hits} for node_id, _ in ranked]
    return {"query": query,
            "chunks": [chunk_entry(rank, node, hits) for rank, node in enumerate(nodes, 1)],
            "candidates": candidates[:TOP_CANDIDATES], "n_ranked": len(candidates),
            "n_pass": {floor_key(f): sum(survives(c["sim"], c["kw"], f) for c in candidates) for f in floors},
            "empty": not nodes}


class ChunkRecorder:
    """Retriever wrapper for ``context_chat``: delegates to DocMind's ``HybridRetriever`` and keeps the last retrieval in ``last``."""

    def __init__(self, inner):
        self.inner = inner
        self.last = None

    def __getattr__(self, name):  # evidence_floor, top_k, ... of the wrapped retriever
        return getattr(self.inner, name)

    def retrieve(self, query):
        inner, seen = self.inner, {}
        original = inner._rank_candidates

        def spy(question, rewritten, rrf_scores, vector_scores, bm25_hit_ids, **options):
            ranked = original(question, rewritten, rrf_scores, vector_scores, bm25_hit_ids, **options)
            seen.update(ranked=ranked, vector_scores=dict(vector_scores), hits=set(bm25_hit_ids))
            return ranked
        inner._rank_candidates = spy
        began = time.perf_counter()
        try:
            nodes = inner.retrieve(query)
        finally:
            del inner._rank_candidates  # drop the instance attribute; the class method is visible again
        files = {node_id: inner.docstore.get_node(node_id).metadata.get("file_name", "").removesuffix(".txt")
                 for node_id, _ in seen.get("ranked", [])}
        self.last = retrieval_info(nodes, seen.get("ranked", []), seen.get("vector_scores", {}), seen.get("hits", set()), files, query)
        self.last["retrieve_ms"] = round((time.perf_counter() - began) * 1000)
        return nodes


# ---------------------------------------------------------------- gates on a saved retrieval

def floor_empty(info, floor=DOCMIND_FLOOR):
    """True when DocMind's retrieval at ``floor`` would return nothing (no ranked candidate is credible). Exact, from ``n_pass``."""
    return info["n_pass"][floor_key(floor)] == 0


def emulate_floor(info, floor=DOCMIND_FLOOR):
    """Documents (one entry per chunk, in rank order) of the first ``TOP_K`` saved candidates that survive ``floor``: what DocMind's retrieval
    at that floor returns when nothing is cut by the context budget. ``floor_empty`` (exact, from ``n_pass``) decides emptiness."""
    return [c["doc"] for c in info["candidates"] if survives(c["sim"], c["kw"], floor)][:TOP_K]


def chunks_survive(info, floor=DOCMIND_FLOOR):
    """Variant of G1 read strictly on the chunks passed to the model: True when at least one of them survives ``floor``."""
    return any(survives(chunk["sim"], chunk["kw"], floor) for chunk in info["chunks"])


def max_sim(info):
    """Highest dense similarity among the chunks passed to the model (None when there are none)."""
    return max((chunk["sim"] for chunk in info["chunks"]), default=None)


def has_judged(info, relevant):
    """True when a chunk passed to the model comes from a judged (qrels-relevant) document."""
    return any(chunk["doc"] in set(relevant) for chunk in info["chunks"])


def highest_threshold(scores, flags, keep=CALIBRATION_KEEP):
    """Highest observed score t keeping at least ``keep`` of the flagged items (flag = retrieved chunks include a judged document)
    at or above t. Items with a missing score (None) never pass. Returns None when there is no flagged item."""
    flagged = [score for score, flag in zip(scores, flags, strict=True) if flag]
    if not flagged:
        return None
    for t in sorted({s for s in flagged if s is not None}, reverse=True):
        if sum(s is not None and s >= t for s in flagged) >= keep * len(flagged) - 1e-9:
            return t
    return None


def passages(info):
    """Chunk texts in rank order: the numbered passages of the sufficiency prompt."""
    return [chunk["text"] for chunk in info["chunks"]]


# ---------------------------------------------------------------- retrieval-only pipeline

@contextmanager
def retrieval_pipeline(endpoint, model, corpus):
    """DocMind session with ``corpus`` indexed, as ``endtoend.pipeline`` builds it, but without a chat model; yields (state, hybrid)."""
    from llama_index.core import Document

    from utils.llama_index import build_hybrid_retriever, create_index
    with research.live_state(endpoint, model) as st:
        st.session_state.update(eco_mode=False, top_k=TOP_K, similarity_cutoff=research.CUTOFF)
        index = create_index([Document(text=text, metadata={"file_name": f"{doc_id}.txt"}) for doc_id, text in corpus.items()])
        hybrid = build_hybrid_retriever(index.as_retriever(similarity_top_k=TOP_K), index, top_k=TOP_K, similarity_cutoff=research.CUTOFF)
        yield st, hybrid


def trace_queries(hybrid, items, log=print):
    """Run each item through the recorder at no floor, then through DocMind's real retriever at floor 0.60 and 0.50.

    Returns {item id: retrieval info + ``live_floor`` {floor: {"empty": bool, "docs": [...]}}}.
    """
    recorder = ChunkRecorder(hybrid)
    out = {}
    for number, item in enumerate(items, 1):
        hybrid.evidence_floor = None
        recorder.retrieve(item["query"])
        info = recorder.last
        live = {}
        for floor in (DOCMIND_FLOOR, 0.50):
            hybrid.evidence_floor = floor
            live_nodes = hybrid.retrieve(item["query"])
            live[floor_key(floor)] = {"empty": not live_nodes, "docs": [n.node.metadata.get("file_name", "").removesuffix(".txt") for n in live_nodes]}
        hybrid.evidence_floor = None
        info["live_floor"] = live
        out[item["id"]] = {**{k: item[k] for k in ("id", "claim", "query", "relevant")}, "retrieval": info}
        if number % 50 == 0:
            log(f"  {number}/{len(items)}", flush=True)
    return out


def emulation_report(traced):
    """Agreement of the offline floor emulation with DocMind's real floor retrieval over traced queries."""
    report = {}
    for floor in (DOCMIND_FLOOR, 0.50):
        key = floor_key(floor)
        pairs = [(floor_empty(t["retrieval"], floor), t["retrieval"]["live_floor"][key]["empty"]) for t in traced.values()]
        report[key] = {"n": len(pairs), "agree_empty_decision": sum(a == b for a, b in pairs),
                       "emulated_empty": sum(a for a, _ in pairs), "live_empty": sum(b for _, b in pairs),
                       "docs_agree": sum(emulate_floor(t["retrieval"], floor) == t["retrieval"]["live_floor"][key]["docs"][:TOP_K]
                                         for t in traced.values() if not t["retrieval"]["live_floor"][key]["empty"]),
                       "docs_compared": sum(not t["retrieval"]["live_floor"][key]["empty"] for t in traced.values())}
    return report


# ---------------------------------------------------------------- items

def test_items(n=300, seed=13, query_form="question"):
    """The SciFact test claims as DocMind items (id, claim, query, relevant), in sample order, plus qrels and corpus."""
    from evaluation import endtoend
    folder = beir.ensure_beir("scifact")
    claims, qrels = beir.load_split(folder, "test")
    claims = beir.sample(claims, n, seed)
    items = [{"id": qid, "claim": text, "relevant": sorted(qrels[qid]),
              "query": endtoend.claim_to_question(text) if query_form == "question" else text} for qid, text in claims.items()]
    return items, qrels, beir.load_corpus(folder)


def calibration_items(n=100, seed=13, query_form="question"):
    """The SciFact train claims sampled as the round-five calibration group (``beir.sample(train, n, 13)``), same query form as the test items."""
    from evaluation import endtoend
    claims, qrels = beir.load_split(beir.ensure_beir("scifact"), "train")
    claims = beir.sample(claims, n, seed)
    return [{"id": qid, "claim": text, "relevant": sorted(qrels[qid]),
             "query": endtoend.claim_to_question(text) if query_form == "question" else text} for qid, text in claims.items()]


def run_chunks(args):
    started = time.perf_counter()
    items, qrels, corpus = test_items(args.n_claims, args.sample_seed, args.query_form)
    groups = {"test": items}
    extra = {}
    if args.index == "noevidence":
        from evaluation import endtoend
        corpus, removed = endtoend.remove_judged(corpus, qrels, [item["id"] for item in items])
        extra["removed_judged"] = {"count": len(removed), "ids": removed, "corpus_docs": len(corpus)}
    else:
        groups["calib"] = calibration_items(args.calib, args.sample_seed, args.query_form)
    if args.limit_claims:
        groups = {name: members[:args.limit_claims] for name, members in groups.items()}
    print(f"  index {args.index}: {len(corpus)} documents; " + ", ".join(f"{g} {len(m)}" for g, m in groups.items()), flush=True)
    result = {}
    with retrieval_pipeline(args.endpoint, args.model, corpus) as (_, hybrid):
        index_seconds = time.perf_counter() - started
        print(f"  indexed in {index_seconds:.0f}s", flush=True)
        for name, members in groups.items():
            began = time.perf_counter()
            traced = trace_queries(hybrid, members)
            result[name] = {"n": len(traced), "seconds": round(time.perf_counter() - began, 1), "items": traced}
            print(f"  {name}: {len(traced)} queries in {time.perf_counter() - began:.0f}s", flush=True)
    payload = {"experiment": "e7-chunks", "index": args.index, "embedding": args.model, "endpoint": args.endpoint, "top_k": TOP_K,
               "cutoff": research.CUTOFF, "floor_grid": list(FLOOR_GRID), "query_form": args.query_form, "sample_seed": args.sample_seed,
               "corpus_docs": len(corpus), "index_seconds": round(index_seconds, 1), "seconds": round(time.perf_counter() - started),
               "groups": result, "generated": time.strftime("%Y-%m-%d %H:%M"),
               "emulation_check": {name: emulation_report(group["items"]) for name, group in result.items()}, **extra}
    research.write(args.out, args.name or CHUNK_FILES[args.index], payload)
    for name, report in payload["emulation_check"].items():
        for key, row in report.items():
            print(f"  emulation {name} floor {key}: empty decision agrees {row['agree_empty_decision']}/{row['n']}, "
                  f"documents agree {row['docs_agree']}/{row['docs_compared']}", flush=True)


# ---------------------------------------------------------------- validation against round seven

def run_validate(args):
    """Round-seven index setting (judged documents of the 100 round-seven claims removed): emulate floor 0.60 on the saved
    chunks and compare with the live floor_0.60 decisions stored in the round-seven files."""
    from evaluation import endtoend
    started = time.perf_counter()
    items, qrels, corpus = test_items(100, args.sample_seed, "question")
    corpus, removed = endtoend.remove_judged(corpus, qrels, [item["id"] for item in items])
    if args.limit_claims:
        items = items[:args.limit_claims]
    with retrieval_pipeline(args.endpoint, args.model, corpus) as (_, hybrid):
        traced = trace_queries(hybrid, items)
    report = {"experiment": "e7-validate-round7", "index_docs": len(corpus), "removed": len(removed), "claims": len(items),
              "emulation_vs_live_rerun": emulation_report(traced), "round7": {}}
    for name in ROUND7_FILES:
        path = Path(args.round7_dir) / name
        if not path.exists():
            report["round7"][name] = "missing"
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        floor = {r["id"]: r for r in payload["gates"]["floor_0.60"]["records"] if r["kind"] == "scifact"}
        none = {r["id"]: r for r in payload["gates"]["no_floor"]["records"] if r["kind"] == "scifact"}
        compared = [qid for qid in traced if qid in floor]
        info = {qid: traced[qid]["retrieval"] for qid in compared}
        disagree = [qid for qid in compared if floor_empty(info[qid]) != floor[qid]["retrieved_none"]]
        report["round7"][name] = {
            "chat_model": payload["chat_model"], "compared": len(compared),
            "round7_floor_0.60_empty": sum(floor[q]["retrieved_none"] for q in compared),
            "emulated_floor_0.60_empty": sum(floor_empty(info[q]) for q in compared),
            "empty_decisions_agree": len(compared) - len(disagree), "disagreeing_ids": disagree,
            "no_floor_retrieved_docs_same": sum(none[q]["retrieved"] == [c["doc"] for c in info[q]["chunks"]] for q in compared if q in none),
            "no_floor_compared": sum(q in none for q in compared),
            "floor_0.60_docs_same_as_live_rerun": sum(floor[q]["retrieved"] == traced[q]["retrieval"]["live_floor"]["0.60"]["docs"]
                                                      for q in compared)}
    report["seconds"] = round(time.perf_counter() - started)
    research.write(args.out, args.name or VALIDATION_FILE, report)
    print(json.dumps({k: v for k, v in report.items() if k != "emulation_vs_live_rerun"}, indent=1)[:3000])


# ---------------------------------------------------------------- offline sufficiency scores

def suff_items(out_dir, only=None):
    """[(group, id, query, texts, docs)] for every saved retrieval: groups ``noevidence_test``, ``full_test``, ``full_calib``."""
    items = []
    for index, filename in CHUNK_FILES.items():
        if only and not any(label.startswith(f"{index}_") for label in only):
            continue  # a subset of groups needs only the files it reads
        path = Path(out_dir) / filename
        if not path.exists():
            raise SystemExit(f"chunk file not found: {path} (run the e7 chunks jobs first)")
        for name, group in json.loads(path.read_text(encoding="utf-8"))["groups"].items():
            label = f"{index}_{name}"
            if only and label not in only:
                continue
            for qid, item in group["items"].items():
                info = item["retrieval"]
                items.append((label, qid, item["query"], passages(info), [chunk["doc"] for chunk in info["chunks"]]))
    return items


def run_suff(args):
    out = Path(args.suff_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    only = [g.strip() for g in args.groups.split(",") if g.strip()] if args.groups else None
    items = suff_items(args.out, only)
    if args.limit:
        counts, limited = {}, []
        for item in items:
            counts[item[0]] = counts.get(item[0], 0) + 1
            if counts[item[0]] <= args.limit:
                limited.append(item)
        items = limited
    prompt = sufficiency.PROMPTS[args.prompt_variant]
    done = sufficiency.done_keys(out)
    todo = [item for item in items if (item[0], item[1]) not in done]
    print(f"  {len(todo)} to do, {len(items) - len(todo)} done", flush=True)
    meta = {"experiment": "e7-sufficiency", "model": args.model, "prompt_variant": args.prompt_variant, "prompt": prompt, "word_budget": args.words,
            "temperature": 0, "seed": 0, "num_predict": 1, "top_logprobs": sufficiency.TOP_LOGPROBS, "num_ctx": sufficiency.NUM_CTX,
            "chunk_files": CHUNK_FILES, "groups": sorted({item[0] for item in items})}
    sufficiency.meta_path(out).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    started = time.perf_counter()
    with out.open("a", encoding="utf-8") as handle:
        for number, (group, qid, query, texts, docs) in enumerate(todo, 1):
            record = {"group": group, "id": qid, "query": query, "model": args.model, "prompt_variant": args.prompt_variant,
                      "doc_ids": docs, "n_docs": len(texts), "word_budget": args.words}
            if texts:
                began = time.perf_counter()
                response = sufficiency.ask(args.endpoint, args.model, sufficiency.build_prompt(query, texts, args.words, prompt))
                record["latency_ms"] = round((time.perf_counter() - began) * 1000)
                record["p_yes"], record["source"], record["token"] = sufficiency.parse_response(response)
                record["prompt_tokens"] = response.get("prompt_eval_count")
            else:  # nothing retrieved: no call, no score (the gate rejects)
                record.update(latency_ms=0, p_yes=None, source="no_documents", token=None, prompt_tokens=0)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            if number % 50 == 0:
                print(f"  {number}/{len(todo)}", flush=True)
    seconds = round(time.perf_counter() - started)
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    sources = {}
    for record in lines:
        sources[record["source"]] = sources.get(record["source"], 0) + 1
    print(f"  wrote {len(todo)} new records in {seconds}s; score sources: {sources}", flush=True)
    if not args.limit:
        sufficiency.done_path(out).write_text(json.dumps({**meta, "records": len(lines), "score_sources": sources, "seconds_last_run": seconds}, indent=1),
                                              encoding="utf-8")


# ---------------------------------------------------------------- command line

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("chunks", "validate", "suff"):
        p = sub.add_parser(name)
        p.add_argument("--endpoint", default="http://localhost:11435")
        p.add_argument("--out", default=OUT, help="Folder of the chunk files and results")
        p.add_argument("--sample-seed", type=int, default=13)
    p = sub.choices["chunks"]
    p.add_argument("--index", choices=list(CHUNK_FILES), required=True)
    p.add_argument("--model", default="nomic-embed-text:latest", help="Embedding model")
    p.add_argument("--n-claims", type=int, default=300)
    p.add_argument("--calib", type=int, default=100)
    p.add_argument("--query-form", choices=("claim", "question"), default="question")
    p.add_argument("--limit-claims", type=int, default=0, help="Timing runs: only the first N claims of each group")
    p.add_argument("--name", default="", help="Output file name (default: the pre-registered one)")
    p = sub.choices["validate"]
    p.add_argument("--model", default="nomic-embed-text:latest")
    p.add_argument("--round7-dir", default="paper/results/round7")
    p.add_argument("--limit-claims", type=int, default=0)
    p.add_argument("--name", default="")
    p = sub.choices["suff"]
    p.add_argument("--model", required=True)
    p.add_argument("--prompt-variant", choices=list(sufficiency.PROMPTS), required=True)
    p.add_argument("--suff-out", required=True, help="Output jsonl (resumable)")
    p.add_argument("--groups", default="", help="Comma-separated subset of noevidence_test, full_test, full_calib")
    p.add_argument("--words", type=int, default=sufficiency.WORD_BUDGET)
    p.add_argument("--limit", type=int, default=0, help="Timing runs: at most N items per group")
    args = parser.parse_args(argv)
    {"chunks": run_chunks, "validate": run_validate, "suff": run_suff}[args.command](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
