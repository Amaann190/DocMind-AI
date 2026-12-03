"""Cross-encoder max-score gate on the top-10 of `refill_hybrid_no_floor` (round-five sweeps).

Run from the repo root: python paper/analysis/round5/cross_encoder_gate.py [--embedders minilm,nomic]
CPU only, offline: the model is loaded with local_files_only=True from the local Hugging Face cache (nothing is downloaded).
Scores are cached in paper/analysis/round5/out/cache/ce_scores.jsonl keyed by (collection, embedder, group, qid); reruns skip
finished queries. The first 50 pending queries of each sweep are timed and the projected time for the sweep is printed.
"""

import json
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402

from common5 import OUT, ROOT, SEED, header, load, qrels, rel, table  # noqa: E402
from lib5 import calibrate_score, load_runs, parse_args, round5_path, scorer_sections  # noqa: E402

SCRIPT = "cross_encoder_gate.py"
MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CACHE_DIR = OUT / "cache"
CACHE = CACHE_DIR / "ce_scores.jsonl"
TIMING = CACHE_DIR / "ce_timing.jsonl"
SAMPLE = CACHE_DIR / "ce_sample.json"  # evaluation-query sample, written only if a sweep exceeds the time budget
LIST_KEY = "refill_hybrid_no_floor"
BUDGET_SECONDS = 45 * 60
TIMED_QUERIES = 50
SCIDOCS_SAMPLE = 300
BATCH_PAIRS = 128


def corpus_text(dataset, _cache={}):
    if dataset not in _cache:
        docs = {}
        with (ROOT / "data" / "benchmarks" / dataset / "corpus.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                docs[row["_id"]] = (row.get("title") or "").strip() + " " + (row.get("text") or "").strip()
        _cache[dataset] = docs
    return _cache[dataset]


def read_cache():
    records, pairs = {}, {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            records[(rec["collection"], rec["embedder"], rec["group"], rec["qid"])] = rec
            for doc, score in zip(rec["docs"], rec["scores"]):
                pairs[(rec["collection"], rec["group"], rec["qid"], doc)] = score
    return records, pairs


def work_items(run, groups, test_ids=None):
    """(group, qid, query, docs) for every query of the run's gate groups."""
    items = []
    for group in groups:
        for qid, row in run.payload["rows"][group].items():
            if group == "test" and test_ids is not None and qid not in test_ids:
                continue
            items.append((group, qid, row["query"], list(row[LIST_KEY])))
    return items


def score_items(model, run, items, records, pairs, handle):
    """Score the items in order, appending finished queries to the cache. Returns (pairs scored, seconds)."""
    docs = corpus_text(run.dataset)
    scored, seconds, start = 0, 0.0, 0
    while start < len(items):
        batch, count = [], 0
        while start < len(items) and count < BATCH_PAIRS:
            batch.append(items[start])
            count += sum((run.dataset, items[start][0], items[start][1], d) not in pairs for d in items[start][3])
            start += 1
        todo = [(run.dataset, g, q, d) for g, q, _, ds in batch for d in dict.fromkeys(ds) if (run.dataset, g, q, d) not in pairs]
        if todo:
            queries = {(g, q): text for g, q, text, _ in batch}
            began = time.perf_counter()
            predicted = model.predict([(queries[(g, q)], docs[d]) for _, g, q, d in todo], batch_size=32, show_progress_bar=False)
            seconds += time.perf_counter() - began
            scored += len(todo)
            for key, value in zip(todo, predicted):
                pairs[key] = float(value)
        for g, q, _, ds in batch:
            rec = {"collection": run.dataset, "embedder": run.embedder, "group": g, "qid": q, "docs": ds,
                   "scores": [pairs[(run.dataset, g, q, d)] for d in ds]}
            records[(run.dataset, run.embedder, g, q)] = rec
            handle.write(json.dumps(rec) + "\n")
        handle.flush()
    return scored, seconds


def run_scoring(model, runs, sample_note):
    """Score every needed query; returns {run name: restricted test ids or None} and the timing notes."""
    records, pairs = read_cache()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    subsets = {}
    with CACHE.open("a", encoding="utf-8") as handle, TIMING.open("a", encoding="utf-8") as timing:
        for run in runs:
            groups = ["test", "calib", *run.neg_keys]
            saved = json.loads(SAMPLE.read_text(encoding="utf-8")) if SAMPLE.exists() else {}
            test_ids = set(saved[run.dataset]) if run.dataset in saved else None
            if test_ids is not None:
                subsets[run.dataset] = sorted(test_ids)
            items = work_items(run, groups, test_ids)
            pending = [it for it in items if (run.dataset, run.embedder, it[0], it[1]) not in records]
            if not pending:
                print(f"{run.name}: all {len(items)} queries cached", flush=True)
                continue
            probe = pending[:TIMED_QUERIES]
            scored, seconds = score_items(model, run, probe, records, pairs, handle)
            rate = scored / seconds if seconds else float("inf")
            rest = [it for it in pending[TIMED_QUERIES:]]
            rest_pairs = sum(1 for it in rest for d in dict.fromkeys(it[3]) if (run.dataset, it[0], it[1], d) not in pairs)
            projected = rest_pairs / rate
            print(f"{run.name}: timed {len(probe)} queries ({scored} pairs, {seconds:.1f}s, {rate:.1f} pairs/s); "
                  f"remaining {len(rest)} queries / {rest_pairs} pairs -> projected {projected / 60:.1f} min", flush=True)
            timing.write(json.dumps({"run": run.name, "timed_queries": len(probe), "timed_pairs": scored, "timed_seconds": seconds,
                                     "remaining_queries": len(rest), "remaining_pairs": rest_pairs, "projected_seconds": projected}) + "\n")
            timing.flush()
            if projected > BUDGET_SECONDS and run.dataset == "scidocs":
                qids = sorted(run.payload["rows"]["test"])
                test_ids = set(np.random.default_rng(SEED).choice(qids, SCIDOCS_SAMPLE, replace=False).tolist())
                rest = [it for it in rest if it[0] != "test" or it[1] in test_ids]
                subsets[run.dataset] = sorted(test_ids)
                SAMPLE.write_text(json.dumps({**saved, run.dataset: sorted(test_ids)}), encoding="utf-8")
                sample_note.append(f"{run.name}: projected {projected / 60:.0f} min exceeds the 45 min budget, so the evaluation queries "
                                   f"were restricted to a seeded {SCIDOCS_SAMPLE}-query sample (seed {SEED}).")
                print(sample_note[-1], flush=True)
            started = time.perf_counter()
            for chunk in range(0, len(rest), 100):
                score_items(model, run, rest[chunk:chunk + 100], records, pairs, handle)
                print(f"  {run.name}: {min(chunk + 100, len(rest))}/{len(rest)} queries, {(time.perf_counter() - started) / 60:.1f} min",
                      flush=True)
            timing.write(json.dumps({"run": run.name, "completed_seconds": time.perf_counter() - started + seconds}) + "\n")
            timing.flush()
    return records, subsets


def build_scorer(run, records):
    def top(group, qid):
        rec = records[(run.dataset, run.embedder, group, qid)]
        return max(rec["scores"]) if rec["scores"] else -np.inf

    grades = qrels(run.dataset, "test")
    near = []
    for qid in run.rows["test"]:
        rec = records[(run.dataset, run.embedder, "test", qid)]
        kept = [s for d, s in zip(rec["docs"], rec["scores"]) if d not in grades[qid]]
        near.append(max(kept) if kept else -np.inf)
    return {"test": np.array([top("test", q) for q in run.rows["test"]]),
            "calib": np.array([top("calib", q) for q in run.rows["calib"]]),
            "negs": {k: np.array([top(k, q) for q in run.rows[k]]) for k in run.neg_keys},
            "near": np.array(near)}


def timing_summary():
    """Last timing entries per run from the sidecar file."""
    rows = {}
    if TIMING.exists():
        for line in TIMING.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            rows.setdefault(rec["run"], {}).update(rec)
    return rows


def main():
    args = parse_args(__doc__)
    runs, skipped = load_runs(args)
    import torch
    from sentence_transformers import CrossEncoder
    torch.set_num_threads(4)
    model = CrossEncoder(MODEL, max_length=512, device="cpu", local_files_only=True)
    sample_note = []
    records, subsets = run_scoring(model, runs, sample_note)
    # Rebuild restricted runs if an evaluation sample was needed (the sample is recorded in the cache only via its queries).
    if subsets:
        runs, _ = load_runs(args, subsets=subsets)
    scorers, thresholds, empties = {}, {}, []
    for run in runs:
        scorers[run.name] = build_scorer(run, records)
        thresholds[run.name] = calibrate_score(scorers[run.name]["calib"], run.calib.rrf_hit)
        s = scorers[run.name]
        for lab, arr in (("Test (answerable)", s["test"]), ("Calibration", s["calib"]),
                         *zip(run.labels, (s["negs"][k] for k in run.neg_keys)), ("Near-topic", s["near"])):
            empties.append([run.name, lab, f"{int(np.isneginf(arr).sum())}/{len(arr)}"])
        print(run.name, "threshold", thresholds[run.name])
    inputs = [rel(r.path) for r in runs] + [rel(CACHE), rel(TIMING), rel(SAMPLE) + " (only if present)", "data/benchmarks/<dataset>/corpus.jsonl", "data/benchmarks/<dataset>/qrels/test.tsv",
                                            f"{MODEL} (local Hugging Face cache, loaded offline)"]
    parts = [header(SCRIPT, inputs, "Cross-encoder max-score gate")]
    parts.append(
        f"**Score.** `{MODEL}` (local cache, `local_files_only=True`, CPU, max length 512) scores (query, title + text) for each document in "
        f"the top-10 of `{LIST_KEY}` (the saved document list, up to 10 documents, possibly fewer or empty when the cutoff-0.3 hybrid "
        "already returns less); the confidence is the maximum score (an empty list scores −inf and is always rejected). "
        "Near-topic: the same list for the answerable evaluation query with its judged documents removed, no back-filling, so it has at "
        "most 10 documents (an empty remainder scores −inf). This is an approximation of the sweep's leave-relevant-out retrieval, "
        "which re-ran retrieval without the relevant chunks. Near-domain, Quora, SQuAD and FiQA groups are scored on their own lists. "
        "**Gate.** Return the ungated chunk RRF list when the score reaches the threshold, else an empty list (the max-similarity convention; "
        "the CE only decides the gate). **Threshold.** The 98% Hit@10 rule on the 100 calibration queries (reference: ungated RRF hits), "
        "highest observed calibration CE score; no training, so no cross-fitting. Bootstrap: 10,000 paired query resamples, seed "
        f"{SEED}. Scores are cached per (collection, embedder, group, qid); (query, document) pairs repeated across embedders are scored once.")
    if skipped:
        parts.append("Skipped (file not found): " + "; ".join(skipped))
    parts += [f"**Evaluation sample note.** {r.name}: evaluation restricted to a seeded {SCIDOCS_SAMPLE}-query sample of the "
              f"{len(load(round5_path(r.dataset, r.embedder))['rows']['test'])} test queries (seed {SEED}), because the projected scoring time "
              "exceeded 45 minutes." for r in runs if "evaluation sample" in r.name]
    timing = timing_summary()
    trows = []
    for run in runs:
        t = timing.get(run.name.split(" (")[0])
        if t:
            trows.append([run.name, f"{t.get('timed_pairs', '')} pairs in {t.get('timed_seconds', 0):.1f}s ({t.get('timed_pairs', 0) / max(t.get('timed_seconds', 1e-9), 1e-9):.1f} pairs/s)",
                          t.get("remaining_pairs", ""), f"{t.get('projected_seconds', 0) / 60:.1f}" if "projected_seconds" in t else "",
                          f"{t['completed_seconds'] / 60:.1f}" if "completed_seconds" in t else ""])
    parts.append("## Timing (CPU, 4 threads; from the sidecar timing file of the scoring runs)")
    parts.append("Timed on the first 50 pending queries of each sweep, then projected for the remaining uncached pairs. Pairs already scored "
                 "for another embedder are not rescored, so later sweeps are shorter. A sweep restarted from a partly filled cache reports only its last invocation.")
    parts.append(table(["Run", "Timing probe (first 50 queries)", "Remaining uncached pairs", "Projected minutes for the rest", "Measured minutes (probe + rest)"], trows))
    parts.append("## Empty lists (score -inf, always rejected)")
    parts.append("Queries whose `refill_hybrid_no_floor` list is empty (for near-topic: empty after removing the judged documents):")
    parts.append(table(["Run", "Group", "Empty lists / queries"], empties))
    parts += scorer_sections(runs, scorers, "cross-encoder", thresholds)
    OUT.mkdir(exist_ok=True)
    (OUT / "cross_encoder_gate.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT / "cross_encoder_gate.md")


if __name__ == "__main__":
    main()
