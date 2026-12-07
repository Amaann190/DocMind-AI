"""Round eight, E10: FiQA completion (cross-encoder re-rank, cross-encoder gate, classifier), per the "R8 pre-registration".

Run from the repo root: see the command at the top of out/e10_fiqa.md.
Reads `paper/results/round8/e10-rerank-fiqa-<embedder>.json`, `e10-scifact-train-fiqa-<embedder>.json`, `ce-gate-fiqa-<embedder>.jsonl` (+ `.done.json`) and the
round-7 FiQA sweeps (`sweep-fiqa-<embedder>-latest[-plain]-round4-refill.json`). Parts whose files are absent or unfinished print PENDING; a rerun fills them.
No model is called.
"""

import json
import sys
import warnings

import numpy as np

from common8 import (
    PENDING, R7, R8, Numbers, Run7, calibration_qrel_split, fiqa_sweep_path, header8, jsonl, lib5, load, ndcg_at_k, pct, qrels, rel, stats, table, write_md,
)
from common7 import table1_data, PLAIN_COLS, sufficiency_parts  # noqa: F401

warnings.filterwarnings("ignore")
SCRIPT = "e10_fiqa.py"
MD = "e10_fiqa.md"
EMBS = ("nomic", "minilm")
SLUG = {"nomic": "nomic-embed-text-latest", "minilm": "all-minilm-latest"}
OFFTOPIC = "SciFact claims (off-topic)"
BASELINES = (("DocMind dense", "vector_only"), ("DocMind hybrid (no floor)", "hybrid_no_floor"), ("BM25 plain", "bm25_plain"), ("Dense plain", "dense_plain"),
             ("RRF plain (round 7)", "rrf_plain"), ("Convex", "convex"))


def plain_path(emb):
    return fiqa_sweep_path(emb, plain=True)


def hit10(lists, grades):
    return sum(any(d in grades[q] for d in ranked[:10]) for q, ranked in lists.items())


def rerank_section(emb, nums):
    path = R8 / f"e10-rerank-fiqa-{SLUG[emb]}.json"
    if not path.exists():
        return [f"### {emb}: {PENDING} (`{rel(path)}` not found)"], None
    d = load(path)
    assert d["dataset"] == "fiqa" and not d["smoke"] and d["pool_depth"] == 50 and d["k"] == 10, path
    g_test, g_cal = qrels("fiqa", "test"), qrels("fiqa", "dev")
    out = [f"### {emb} ({d['generated']}; reranker `{d['reranker']}`, pool = top {d['pool_depth']} of plain RRF (candidates {d['candidate_depth']} + {d['candidate_depth']}, k={d['rrf_k']}), {d['rerank_pairs']} (query, document) pairs)"]
    res = {}
    for kind, grades, size in (("test", g_test, 648), ("calib", g_cal, 100)):
        rows = d["rows"][kind]
        assert len(rows) == size
        rr = {q: ndcg_at_k(r["rerank"], grades[q], 10) for q, r in rows.items()}
        pl = {q: ndcg_at_k(r["rrf_plain"], grades[q], 10) for q, r in rows.items()}
        assert abs(np.mean(list(rr.values())) - d["summary"][kind]["ndcg@10_rerank"]) < 1e-12 and abs(np.mean(list(pl.values())) - d["summary"][kind]["ndcg@10_rrf_plain"]) < 1e-12
        res[kind] = (rr, pl)
    # test: vs round-7 rows
    p7 = load(plain_path(emb))
    t1 = table1_data(p7, plain_path(emb))
    qids = list(p7["rows"]["test"])
    base_q = {key: dict(zip(qids, t1["per"][key], strict=True)) for _, key in BASELINES if key in t1["per"]}
    rr, pl = res["test"]
    assert set(rr) == set(qids)
    order = list(rr)
    a = [rr[q] for q in order]
    rows_out = [["Cross-encoder re-rank (E10)", f"{np.mean(a):.4f}", f"{sum(rr[q] > 0 for q in order)}/648", "", ""]]
    nums.add("E10 rerank (test)", f"{emb}: nDCG@10 re-rank of top-50 plain RRF", f"{np.mean(a):.4f} (Hit@10 {sum(rr[q] > 0 for q in order)}/648)", "1", rel(path))
    cmp_rows = []
    own = [("RRF plain (same E10 run)", pl)] + [(name, base_q[key]) for name, key in BASELINES if key in base_q]
    for name, per in own:
        b = [per[q] for q in order]
        pb = stats.paired_bootstrap(a, b)
        rows_out.append([name, f"{np.mean(b):.4f}", "", f"{pb['diff']:+.4f} [{pb['low']:+.4f}, {pb['high']:+.4f}]", "excludes 0" if pb["low"] > 0 or pb["high"] < 0 else "includes 0"])
        nums.add("E10 rerank (test)", f"{emb}: re-rank minus {name} [paired bootstrap CI]", f"{pb['diff']:+.4f} [{pb['low']:+.4f}, {pb['high']:+.4f}] (baseline {np.mean(b):.4f})", "1", rel(path))
    out.append(table(["Run (648 test queries)", "nDCG@10", "Hit@10", "Re-rank minus this row [95% CI, paired bootstrap seed 7]", "Interval"], rows_out))
    c_rr, c_pl = res["calib"]
    pb = d["summary"]["calib"]["paired_rerank_vs_rrf_plain"]
    out.append(f"Calibration (100 dev queries): re-rank {np.mean(list(c_rr.values())):.4f} vs plain RRF {np.mean(list(c_pl.values())):.4f}, difference {pb['diff']:+.4f} [{pb['low']:+.4f}, {pb['high']:+.4f}] "
               "(as saved by the run; descriptive).")
    nums.add("E10 rerank (calibration)", f"{emb}: nDCG@10 re-rank / plain RRF (100 dev queries)", f"{np.mean(list(c_rr.values())):.4f} / {np.mean(list(c_pl.values())):.4f}", "1", rel(path))
    chk = d["round7_check"]
    best = t1["best_plain"]
    same = sum(d["rows"]["test"][q]["rrf_plain"] == p7["rows"]["test"][q]["rrf_plain"] for q in qids)
    out.append(f"Reproducibility check: the E10 run's plain-RRF top-10 list equals the round-7 plain sweep's for {chk['identical_lists']}/{chk['compared']} test queries (recomputed here: {same}/648); "
               f"the other {648 - same} lists differ (the index was embedded again, so a few near-tied candidates move). Round-7 best plain baseline on this embedder: `{best}`. "
               "Comparisons against the round-7 rows are therefore descriptive; the paired test against the E10 run's own plain RRF list is the like-for-like one.")
    nums.add("E10 rerank (test)", f"{emb}: plain RRF lists identical to round 7", f"{same}/648", "1", rel(path))
    return out, res


def relabel(part, number):
    """Demote the round-5 section headings ("## A. ...") to "### <number>A. ..." so the cross-encoder and classifier sections stay distinguishable."""
    import re
    return re.sub(r"^## ([A-D])\. ", rf"### {number}\1. ", part, flags=re.M)


def ce_scorer(run, records):
    from cross_encoder_gate import build_scorer
    return build_scorer(run, records)


def run_for(emb):
    return Run7("fiqa", emb, fiqa_sweep_path(emb), OFFTOPIC)


def summary_row(run, gate, name):
    s = lib5.summarize(run, gate)
    return name, s


def main():
    nums = Numbers("e10", MD, "paper/results/round8/e10-rerank-fiqa-<embedder>.json (rows.<kind>.<qid>.rerank, rrf_plain); ce-gate-fiqa-<embedder>.jsonl (scores); e10-scifact-train-fiqa-<embedder>.json; round-7 FiQA sweeps")
    parts = []
    inputs = []
    for emb in EMBS:
        inputs += [rel(R8 / f"e10-rerank-fiqa-{SLUG[emb]}.json"), rel(R8 / f"e10-scifact-train-fiqa-{SLUG[emb]}.json"), rel(R8 / f"ce-gate-fiqa-{emb}.jsonl"),
                   rel(fiqa_sweep_path(emb)), rel(plain_path(emb))]
    inputs += ["paper/analysis/round5/{cross_encoder_gate,classifier,lib5,gates_symmetric}.py (imported)", "evaluation/stats.py (paired bootstrap)"]
    parts.append(header8(SCRIPT, inputs, "E10: FiQA completion, cross-encoder re-rank, cross-encoder gate and classifier (round eight)"))
    parts.append("Pre-registered (R8 pre-registration, E10; `.claude/plans/claims.md`). Descriptive like the other FiQA rows (FiQA is a non-scientific collection added in round 7). "
                 "**Re-rank**: ms-marco-MiniLM-L-6-v2 on the top 50 of plain RRF (Table I Rerank column) for the 648 test and 100 dev calibration queries, both embedders. "
                 "**Cross-encoder gate**: max cross-encoder score over the top 10 of the refilled hybrid list (`refill_hybrid_no_floor`), all FiQA groups, threshold by the Hit@10 98% rule on the 100 "
                 "dev queries (`lib5.calibrate_score`; near-topic = the list without the judged documents, as in `round5/cross_encoder_gate.py`). **Classifier**: the same nine retrieval-score features as "
                 "`round5/classifier.py`, logistic regression (L2, standardised, C by 5-fold CV log-loss, seed 20261125), trained on the 100 FiQA dev queries (positives) against 300 SciFact **train** "
                 "claims (negatives; `beir.sample(train, 300, 13)`, disjoint from the SciFact test claims that form FiQA's off-topic group); out-of-fold calibration scores; the 98% Hit@10 rule. "
                 "The off-topic evaluation group shares its source (SciFact claims) with the training negatives, so its rejection rate is in-distribution for the classifier (as the FiQA group was in "
                 "round 5); Quora and SQuAD are not. The classifier cannot score near-topic queries (the saved near-topic signals lack the top-10 traces), marked n/a. Same Table V metrics.")
    parts.append("## Readings")
    parts.append("1. The re-rank comparison against \"round-7 FiQA rows\" uses the round-7 plain-sweep baselines (BM25, dense, RRF, convex; DocMind dense and hybrid), each paired by query id with a "
                 "paired bootstrap (10,000 resamples, seed 7, as Table I). The re-rank was computed on a fresh index, so some plain-RRF lists differ from round 7 (see the reproducibility line); "
                 "the like-for-like contrast is against the E10 run's own plain RRF list (first row of each comparison).\n"
                 "2. A part whose result file is absent or unfinished (the `.done.json` of a `ce-gate` run) is reported PENDING; nothing is imputed.")

    # ---- 1 rerank
    parts.append("## 1. Cross-encoder re-rank of the top 50 of plain RRF (FiQA test, Table I Rerank column)")
    for emb in EMBS:
        sec, _ = rerank_section(emb, nums)
        parts += sec

    # ---- 2 CE gate and 3 classifier
    runs_ce, scorers_ce, thr_ce, pend_ce = [], {}, {}, []
    for emb in EMBS:
        path, done = R8 / f"ce-gate-fiqa-{emb}.jsonl", R8 / f"ce-gate-fiqa-{emb}.done.json"
        if not (path.exists() and done.exists()):
            n = len(jsonl(path)) if path.exists() else 0
            pend_ce.append(f"{emb} ({n}/1648 queries scored)")
            continue
        run = run_for(emb)
        records = {}
        for rec in jsonl(path):
            records[(rec["collection"], rec["embedder"], rec["group"], rec["qid"])] = rec
        assert load(done)["queries"] == 1648 and len(records) == 1648, emb
        sc = ce_scorer(run, records)
        t = lib5.calibrate_score(sc["calib"], run.calib.rrf_hit)
        runs_ce.append(run)
        scorers_ce[run.name], thr_ce[run.name] = sc, t
        nums.add("E10 CE gate", f"{run.name}: threshold; Hit@10 kept on calibration", f"{t[0]:.4f}; {t[2]} of {t[1]}", "2", rel(path))
        s = lib5.summarize(run, lib5.score_gate(run, t[0], "cross-encoder", sc))
        nums.add("E10 CE gate", f"{run.name}: answerable kept; nDCG@10 delta [CI]; rejected " + "/".join(run.labels) + "; near-topic",
                 f"{pct(s['kept'], run.test.n)}; {s['delta'][0]:+.4f} [{s['delta'][1]:+.4f}, {s['delta'][2]:+.4f}]; " + "; ".join(pct(*s["rej"][k]) for k in run.neg_keys) +
                 f"; near {pct(*s['near'])}", "2", rel(path))
        nums.add("E10 CE gate", f"{run.name}: AUROC vs " + "/".join(run.labels) + "/near-topic",
                 "; ".join(f"{lib5.auroc(sc['test'], sc['negs'][k]):.3f}" for k in run.neg_keys) + f"; {lib5.auroc(sc['test'], sc['near']):.3f}", "2", rel(path))
    parts.append("## 2. Cross-encoder max-score gate on FiQA (Table V metrics)")
    if pend_ce:
        parts.append("**PENDING**: " + ", ".join(pend_ce) + " (scores not finished).")
    if runs_ce:
        parts += [relabel(x, "2") for x in lib5.scorer_sections(runs_ce, scorers_ce, "cross-encoder", thr_ce)]

    from classifier import fit_run
    runs_cl, scorers_cl, thr_cl, infos, pend_cl = [], {}, {}, {}, []
    for emb in EMBS:
        tp = R8 / f"e10-scifact-train-fiqa-{SLUG[emb]}.json"
        if not tp.exists():
            pend_cl.append(emb)
            continue
        td = load(tp)
        run = run_for(emb)
        run.rows["fiqa_train"] = td["rows"]["scifact_train"]
        assert len(run.rows["fiqa_train"]) == 300 and td["dataset"] == "fiqa" and td["sample_seed"] == 13, emb
        sc, info = fit_run(run)
        t = lib5.calibrate_score(sc["calib"], run.calib.rrf_hit)
        runs_cl.append(run)
        scorers_cl[run.name], thr_cl[run.name], infos[run.name] = sc, t, info
        nums.add("E10 classifier", f"{run.name}: C; out-of-fold AUROC (dev vs SciFact train); threshold; Hit@10 kept", f"{info['C']:.4g}; {info['oof_auroc_train']:.3f}; {t[0]:.4f}; {t[2]} of {t[1]}", "3", rel(tp))
        s = lib5.summarize(run, lib5.score_gate(run, t[0], "classifier", sc))
        nums.add("E10 classifier", f"{run.name}: answerable kept; nDCG@10 delta [CI]; rejected " + "/".join(run.labels),
                 f"{pct(s['kept'], run.test.n)}; {s['delta'][0]:+.4f} [{s['delta'][1]:+.4f}, {s['delta'][2]:+.4f}]; " + "; ".join(pct(*s["rej"][k]) for k in run.neg_keys), "3", rel(tp))
        nums.add("E10 classifier", f"{run.name}: AUROC vs " + "/".join(run.labels), "; ".join(f"{lib5.auroc(sc['test'], sc['negs'][k]):.3f}" for k in run.neg_keys), "3", rel(tp))
    parts.append("## 3. Classifier on FiQA (100 dev queries vs 300 SciFact train claims)")
    if pend_cl:
        parts.append("**PENDING**: " + ", ".join(pend_cl) + " (`e10-scifact-train-fiqa-<embedder>.json` not found).")
    if runs_cl:
        parts.append("### Fit")
        parts.append(table(["Run", "Training queries", "C (CV)", "CV log-loss", "Out-of-fold AUROC, dev (+) vs SciFact train (-)", "In-sample AUROC"],
                           [[r.name, infos[r.name]["n"], f"{infos[r.name]['C']:.4g}", f"{infos[r.name]['cv_loss']:.4f}", f"{infos[r.name]['oof_auroc_train']:.3f}",
                             f"{infos[r.name]['insample_calib_auroc']:.3f}"] for r in runs_cl]))
        parts += [relabel(x, "3") for x in lib5.scorer_sections(runs_cl, scorers_cl, "classifier", thr_cl)]
    nums.write()
    write_md(MD, parts)


if __name__ == "__main__":
    sys.exit(main())
