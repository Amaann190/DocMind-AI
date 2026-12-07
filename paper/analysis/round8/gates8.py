"""Per-query near-topic decisions of every held-out calibrated gate of rounds 5-8 (the input of the E9 recomputation of X).

A "held-out calibrated" gate has its threshold set on the 100 calibration queries only (98% Hit@10 rule) and is then applied to the evaluation queries.
For each collection x embedder this module rebuilds, with the unchanged round-5/6/7 code, the near-topic rejection of every query (a boolean per test query id):
DocMind floor f* (grid and continuous), max-similarity (grid and continuous), cross-encoder gate, LLM sufficiency (qwen2.5:7b prompt 1, llama3.1:8b prompt 1,
qwen2.5:7b prompt 2; nomic only, as run), and the E8 stock-LlamaIndex cutoff (grid and continuous). The classifier cannot score near-topic queries (n/a).
"""

import numpy as np

from common8 import (
    COLLECTIONS, R5, R6, R7, R8, Run7, analysis_with_run, fiqa_sweep_path, lib5, load, rel,
)
import stock8
from gates_symmetric import calibrate_doc_cont, calibrate_ms
from sufficiency_gate import Analysis, done_path, jsonl_path, read_records

EMBS = ("nomic", "minilm")
OFFTOPIC = "SciFact claims (off-topic)"
CE_CACHE = R5.parent.parent / "analysis" / "round5" / "out" / "cache" / "ce_scores.jsonl"


def _ce_records():
    import json
    records = {}
    for line in CE_CACHE.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        records[(rec["collection"], rec["embedder"], rec["group"], rec["qid"])] = rec
    return records


def _suff_sources(ds):
    """[(label, path, done)] of the sufficiency runs that exist for ``ds`` (nomic)."""
    out = []
    if ds == "fiqa":
        out.append(("sufficiency qwen2.5:7b prompt 1", jsonl_path("fiqa", "qwen2.5:7b", R7), done_path("fiqa", "qwen2.5:7b", R7)))
    else:
        out.append(("sufficiency qwen2.5:7b prompt 1", jsonl_path(ds, "qwen2.5:7b", R5), done_path(ds, "qwen2.5:7b", R5)))
        out.append(("sufficiency llama3.1:8b prompt 1", jsonl_path(ds, "llama3.1:8b", R6), done_path(ds, "llama3.1:8b", R6)))
        p2 = R7 / f"sufficiency-{ds}-qwen2.5-7b-p2.jsonl"
        out.append(("sufficiency qwen2.5:7b prompt 2", p2, p2.with_name(p2.name.removesuffix(".jsonl") + ".done.json")))
    return out


def collect(ds, ce_records=None, notes=None):
    """List of gate rows for one collection: {source, run, gate, kept (k, n), near {query id: rejected}, test_ids, files}."""
    notes = notes if notes is not None else []
    rows = []
    for emb in EMBS:
        run = Run7("fiqa", emb, fiqa_sweep_path(emb), OFFTOPIC) if ds == "fiqa" else lib5.Run5(ds, emb)
        ids = list(run.rows["test"])

        def add(source, gate_name, gate, files, run=run, emb=emb, ids=ids):
            near = gate["near"]
            if near is None:
                return
            rows.append({"source": source, "ds": ds, "emb": emb, "run": f"{ds} / {emb}", "gate": gate_name, "kept": (int(gate["keep"].sum()), run.test.n),
                         "near": dict(zip(ids, (bool(x) for x in near), strict=True)), "files": files})
        sweep = rel(run.path)
        add("round5/7 DocMind", f"DocMind floor f* ({lib5.label(run.hit_floor)}), grid rule", lib5.docmind_gate(run, run.hit_floor, "f*"), [sweep])
        t = calibrate_doc_cont(run)[0]
        add("round5/7 DocMind", f"DocMind floor continuous ({lib5.label(t)})", lib5.docmind_gate(run, t, "f* cont"), [sweep])
        for grid, tag in ((True, "grid"), (False, "continuous")):
            t = calibrate_ms(run, grid)[0]
            add("round5/7 max-sim", f"max-sim calibrated {tag} ({lib5.label(t)})", lib5.maxsim_gate(run, t, "ms"), [sweep])
        # cross-encoder gate
        recs = ce_records
        files = [rel(CE_CACHE)]
        if ds == "fiqa":
            path, done = R8 / f"ce-gate-fiqa-{emb}.jsonl", R8 / f"ce-gate-fiqa-{emb}.done.json"
            if path.exists() and done.exists():
                from common8 import jsonl
                recs = {(r["collection"], r["embedder"], r["group"], r["qid"]): r for r in jsonl(path)}
                files = [rel(path)]
            else:
                recs = None
                notes.append(f"cross-encoder gate {ds} / {emb}: PENDING (E10 scores not finished)")
        if recs is not None:
            from cross_encoder_gate import build_scorer
            sc = build_scorer(run, recs)
            thr = lib5.calibrate_score(sc["calib"], run.calib.rrf_hit)[0]
            add("round5/8 cross-encoder", f"cross-encoder gate (threshold {thr:.4f})", lib5.score_gate(run, thr, "ce", sc), files + [sweep])
        # sufficiency (nomic only)
        if emb == "nomic":
            for label, path, done in _suff_sources(ds):
                if not (path.exists() and done.exists()):
                    notes.append(f"{label} {ds} / nomic: PENDING")
                    continue
                a = analysis_with_run(ds, read_records(path), run)
                assert a.complete, (label, ds, a.missing)
                sc = a.scorer()
                thr = lib5.calibrate_score(sc["calib"], run.calib.rrf_hit)[0]
                add("round5/6/7 sufficiency", f"{label} (threshold {thr:.4f})", lib5.score_gate(run, thr, label, sc), [rel(path), sweep])
        del run
    # E8 stock cutoffs
    for emb in stock8.EMBS:
        s = stock8.load_run(ds, emb, with_docmind=False)
        if s is None:
            notes.append(f"stock LlamaIndex {ds} / {emb}: PENDING (sweep not finished)")
            continue
        for mode in ("grid", "continuous"):
            t = s["calibration"][mode]
            keep = stock8.passes(s["test_top1"], t)
            near_rej = ~stock8.passes(s["near_top1"], t)
            rows.append({"source": "round8 stock LlamaIndex (E8)", "ds": ds, "emb": stock8.DOCMIND_LABEL[emb], "run": f"{ds} / {stock8.DOCMIND_LABEL[emb]}",
                         "gate": f"stock cutoff {mode} ({stock8.fmt_t(t)})", "kept": (int(keep.sum()), len(keep)),
                         "near": dict(zip(s["test_ids"], (bool(x) for x in near_rej), strict=True)), "files": [rel(s["path"])]})
    return rows
