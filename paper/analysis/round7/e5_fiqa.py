"""Round seven, E5: FiQA as a main collection (Tables I, II, III rows and the qwen2.5:7b prompt-1 sufficiency gate), per the "R7 pre-registration".

Run from the repo root: see the command at the top of out/e5_fiqa.md (`python paper/analysis/round7/e5_fiqa.py`).
Reads the round-7 FiQA sweeps (`sweep-fiqa-<embedder>-latest-round4-refill.json` with negatives; `...-plain-round4-refill.json` with the plain
baselines; the all-minilm plain file may still be missing, in which case its Table I baselines are reported as PENDING and a rerun fills them)
and `sufficiency-fiqa-qwen2.5-7b.jsonl`. No model is called. Also writes `out/e5_gate_rows.json` (used by `e6_prompt2.py`).
"""

import json
import sys

import numpy as np

from common7 import (
    gate_rows_from_text, CONFIGS, GRID, OUT7, R7, Numbers, Run7, analysis_with_run, fiqa_sweep_path, header7, lib5, load, rel, stats, sufficiency_parts, table,
    table1_data, wilson_cell, DOCMIND_COLS, PLAIN_COLS,
)
import gapfill  # noqa: E402  (after common7, which puts round5 on the path)
from common5 import fmt_ci  # noqa: E402
from gates_symmetric import (  # noqa: E402
    Run as R5Run, calibrate_doc_cont, calibrate_doc_grid, calibrate_ms, calibrated_block, compare, doc_point, label, ms_point,
)
from sufficiency_gate import done_path, jsonl_path, read_records

SCRIPT = "e5_fiqa.py"
MD = "e5_fiqa.md"
EMBEDDERS = ("nomic", "minilm")
OFFTOPIC = "SciFact claims (off-topic)"


def cfg_index(f):
    """Column of `CONFIGS` for floor ``f`` (None = no floor)."""
    return 0 if f is None else 1 + GRID.index(f)


def floor_rows(run, nums):
    """Table II rows: calibration (100 dev queries) -> 648 test queries, for the default floor 0.50, f* (Hit@10 rule) and the quality-bounded floor."""
    t, c = run.test, run.calib
    rows = []
    for name, f in (("default 0.50", 0.50), ("f* Hit@10 rule", run.hit_floor), ("quality-bounded (post hoc)", run.bounded_floor)):
        j = cfg_index(f)
        delta = ci(t.nd[:, j] - t.nd[:, 0])
        newly = int((t.E[:, j] & ~t.E[:, 0]).sum())
        cal_delta = float((c.nd[:, j] - c.nd[:, 0]).mean())
        cal_newly = int((c.E[:, j] & ~c.E[:, 0]).sum())
        rej = {k: int(g.E[:, j].sum()) for k, g in run.negs.items()}
        base = {k: int(g.E[:, 0].sum()) for k, g in run.negs.items()}
        rows.append([run.embedder, name, label(f), f"{t.nd[:, 0].mean():.4f} → {t.nd[:, j].mean():.4f}",
                     f"{delta[0]:+.4f} [{delta[1]:+.4f}, {delta[2]:+.4f}]", f"{int(t.hit[:, 0].sum())} → {int(t.hit[:, j].sum())}",
                     f"{int(t.E[:, 0].sum())} → {int(t.E[:, j].sum())}", newly, f"{cal_delta:+.4f}", cal_newly,
                     *[f"{base[k]} / {rej[k]}" for k in run.neg_keys]])
        nums.add("E5 Table II", f"{run.embedder} {name} (floor {label(f)}): nDCG none -> floor, Δ [CI], Hit@10, newly empty answerable, rejected "
                 + "/".join(run.labels) + " (no floor / floor, of 300)",
                 f"{rows[-1][3]}; {rows[-1][4]}; Hit@10 {rows[-1][5]}; newly empty {newly} (total empty {rows[-1][6]}); "
                 + "; ".join(f"{lab} {base[k]}/300 -> {rej[k]}/300" for k, lab in zip(run.neg_keys, run.labels)), "2")
    return rows


def ci(values):
    """Mean and 95% percentile interval of the 10,000 paired resamples (the round-five `common5.ci`, seed 20261125)."""
    from common5 import ci as _ci
    return _ci(values, RUN_IDX[0])


RUN_IDX = [None]


def gate_rows_for(run, with_floor=True):
    """Calibrated gates of one run as lib5 gate dicts: default floor, f* (Hit@10), quality-bounded, max-sim grid and continuous."""
    gates = [lib5.docmind_gate(run, 0.50, "DocMind default 0.50"),
             lib5.docmind_gate(run, run.hit_floor, f"DocMind f* Hit@10 rule ({label(run.hit_floor)})"),
             lib5.docmind_gate(run, run.bounded_floor, f"DocMind f* quality-bounded rule ({label(run.bounded_floor)})")]
    for grid, tag in ((True, "grid"), (False, "continuous")):
        t = calibrate_ms(run, grid)[0]
        gates.append(lib5.maxsim_gate(run, t, f"Max-sim calibrated, {tag} ({'none' if t is None else f'{t:.4f}'})"))
    return gates


# Table III cells as printed in the paper for the six round-five collection x embedder rows (paper TEX, tab:gates). Per mode (grid / continuous):
# FiQA DM, FiQA MS, Kept DM, Kept MS, Delta (MS - DM nDCG@10), bold (95% interval excludes 0), Near DM, Near MS.
PAPER_T3 = {
    ("scifact", "nomic"): {"grid": ("60.0", "90.3", "299", "298", "+0.004", False, "0.7", "1.0"),
                           "cont": ("63.7", "99.3", "299", "286", "-0.020", True, "1.0", "6.7")},
    ("scifact", "minilm"): {"grid": ("63.3", "97.0", "299", "295", "-0.001", False, "2.3", "4.3"),
                            "cont": ("63.7", "97.7", "296", "289", "-0.008", False, "3.7", "6.7")},
    ("nfcorpus", "nomic"): {"grid": ("51.0", "68.7", "315", "303", "-0.007", True, "4.3", "7.4"),
                            "cont": ("64.0", "83.7", "306", "289", "-0.008", False, "10.5", "14.2")},
    ("nfcorpus", "minilm"): {"grid": ("65.0", "off", "310", "323", "+0.004", False, "8.4", "off"),
                             "cont": ("65.0", "off", "308", "323", "+0.004", False, "9.9", "off")},
    ("scidocs", "nomic"): {"grid": ("35.3", "85.3", "896", "885", "+0.001", False, "0.6", "2.0"),
                           "cont": ("37.0", "98.0", "892", "817", "-0.006", True, "1.2", "12.2")},
    ("scidocs", "minilm"): {"grid": ("28.3", "94.7", "898", "854", "-0.006", True, "0.2", "6.3"),
                            "cont": ("32.0", "95.3", "897", "841", "-0.009", True, "0.3", "8.2")},
}


def table3_cells(run):
    """Table III cells of one run through the round-five `gates_symmetric` code: {'grid'|'cont': (cells, compare dict, (DM t, MS t))}."""
    out = {}
    for mode, grid in (("grid", True), ("cont", False)):
        t_d = (calibrate_doc_grid if grid else calibrate_doc_cont)(run)[0]
        t_m = calibrate_ms(run, grid)[0]
        c = compare(run, doc_point(run, t_d), ms_point(run, t_m))
        nf, n, d, off = run.fiqa.n, run.test.n, c["m_minus_d"], t_m is None
        cells = (f"{100 * c['fiqa_counts'][0] / nf:.1f}", "off" if off else f"{100 * c['fiqa_counts'][1] / nf:.1f}",
                 str(c["kept"][0]), str(c["kept"][1]), f"{d[0]:+.3f}", bool(d[1] > 0 or d[2] < 0),
                 f"{100 * c['near_counts'][0] / n:.1f}", "off" if off else f"{100 * c['near_counts'][1] / n:.1f}")
        out[mode] = (cells, c, (t_d, t_m))
    return out


def tex_delta(cells):
    return f"$\\mathbf{{{cells[4]}}}$" if cells[5] else f"${cells[4]}$"


def table3_section(runs, nums):
    """Section 6: Table III, all columns for FiQA (round-five `gates_symmetric` functions on the FiQA sweeps) with the reproduction checks."""
    parts = ["## 6. Table III, all columns (DocMind gate vs max-sim gate, both calibrated by the Hit@10 rule on the 100 dev queries)"]
    parts.append(
        "Computed with the round-five `gates_symmetric.py` functions imported unchanged (`calibrate_doc_grid`, `calibrate_doc_cont`, `calibrate_ms`, "
        "`doc_point`, `ms_point`, `compare`): the continuous DocMind gate is emulated (a list is empty iff no candidate has keyword evidence and the "
        "best dense similarity is below max(0.3, f); nDCG@10 from the nearest grid list) and calibrated over [0.35, 0.70] by the 98% Hit@10 rule on the "
        "100 dev queries; max-sim thresholds by the same rule on the grid and over the observed calibration values (plus 0.35, 0.70). FiQA column = the "
        "300 SciFact claims (`offtopic`), Near = `near_topic` (648 test queries without judged documents). Δ = max-sim minus DocMind nDCG@10 with the 95% "
        "interval of 10,000 paired resamples (seed 20261125, thresholds fixed); Δ is bold in the paper if its interval excludes zero. The matched-retention "
        "columns of Table III are section 4C above (unchanged).")
    for grid, tag in ((True, "grid"), (False, "continuously")):
        parts.append(f"### Calibrated {tag}")
        parts += list(calibrated_block(runs, grid))
    cells_by_run = {r.name: table3_cells(r) for r in runs}
    body = []
    for r in runs:
        for mode in ("grid", "cont"):
            cells, c, (t_d, t_m) = cells_by_run[r.name][mode]
            body.append([r.name, mode, label(t_d), "off" if t_m is None else label(t_m), *cells[:4], fmt_ci(c["m_minus_d"], 4, True), cells[5],
                         cells[6], cells[7], tex_delta(cells)])
            nums.add("E5 Table III all columns", f"{r.name} {mode}: FiQA DM/MS rejected %, kept DM/MS, Δ MS−DM [CI], Near DM/MS %",
                     f"{cells[0]}/{cells[1]}; {cells[2]}/{cells[3]}; {fmt_ci(c['m_minus_d'], 4, True)} (interval {'excludes' if cells[5] else 'includes'} 0); "
                     f"{cells[6]}/{cells[7]}", "6")
    parts.append("### Table III cells (FiQA rows)")
    parts.append(table(["Run", "Calibration", "DM threshold", "MS threshold", "FiQA DM", "FiQA MS", "Kept DM", "Kept MS", "Δ MS − DM [95% CI]",
                        "CI excludes 0", "Near DM", "Near MS", "Δ as TeX"], body))
    # Check 1: the new code path agrees with the lib5 path used by sections 3-4 for the grid columns already in the paper.
    for r in runs:
        sd = lib5.summarize(r, lib5.docmind_gate(r, r.hit_floor, "d"))
        sm = lib5.summarize(r, lib5.maxsim_gate(r, calibrate_ms(r, True)[0], "m"))
        c = cells_by_run[r.name]["grid"][1]
        assert (sd["kept"], sm["kept"]) == c["kept"], (r.name, sd["kept"], sm["kept"], c["kept"])
        assert (sd["rej"]["offtopic"][0], sm["rej"]["offtopic"][0]) == c["fiqa_counts"], r.name
        assert (sd["near"][0], sm["near"][0]) == c["near_counts"], r.name
    parts.append("Check 1: for both embedders the grid FiQA rejection, kept and near-topic counts of both gates equal those of the `lib5` summaries in section 3 "
                 "(asserted).")
    # Check 2: the same code path reproduces the six round-five rows of Table III.
    rows, bad = [], 0
    for (dataset, embedder), expected in PAPER_T3.items():
        got = table3_cells(R5Run(dataset, embedder))
        for mode in ("grid", "cont"):
            ok = got[mode][0] == expected[mode]
            bad += not ok
            rows.append([f"{dataset} / {embedder}", mode, "yes" if ok else f"NO: got {got[mode][0]}, paper {expected[mode]}"])
    parts.append("### Check 2: the same code path on the six round-five rows of Table III")
    parts.append("Compared with the printed cells (FiQA DM/MS, Kept DM/MS, Δ to three decimals, bold, Near DM/MS), calibrated on the grid and continuously:")
    parts.append(table(["Run", "Calibration", "Reproduces the paper row"], rows))
    assert bad == 0, "Table III reproduction failed; see the table above"
    parts.append("All 12 cell groups reproduce.")
    return parts


def main():
    nums = Numbers("e5", MD)
    plain_status = {e: fiqa_sweep_path(e, plain=True).exists() for e in EMBEDDERS}
    neg_paths = {e: fiqa_sweep_path(e) for e in EMBEDDERS}
    runs = {e: Run7("fiqa", e, neg_paths[e], OFFTOPIC) for e in EMBEDDERS}
    for e, r in runs.items():
        assert r.test.n == 648 and r.calib.n == 100 and r.fiqa.n == 300 and set(r.neg_keys) == {"offtopic", "neg_quora", "neg_squad"}, e
        assert all(g.n == 300 for g in r.negs.values())
        assert r.payload["calibration_split"] == "dev", e
    suff_path, suff_done = jsonl_path("fiqa", "qwen2.5:7b", R7), done_path("fiqa", "qwen2.5:7b", R7)
    inputs = [rel(p) for p in neg_paths.values()] + [rel(fiqa_sweep_path(e, True)) + ("" if plain_status[e] else " (NOT YET PRESENT: pending)") for e in EMBEDDERS] + [
        rel(suff_path), rel(suff_done), "data/benchmarks/fiqa/qrels/{dev,test}.tsv",
        "paper/analysis/round5/{lib5,gapfill,gates_symmetric,sufficiency_gate,calibration_robustness}.py (imported)"]
    parts = [header7(SCRIPT, inputs, "E5: FiQA as a main collection (non-scientific domain), round seven")]
    pending = [e for e in EMBEDDERS if not plain_status[e]]
    parts.append(
        "**Status of the plain baselines.** " + ("Complete: both embedders' plain sweeps were present for this run." if not pending else
        "PENDING (run still going): the plain-baseline sweep for " + ", ".join(pending) + " is not present yet (`paper/results/round7/"
        "sweep-fiqa-all-minilm-latest-plain-round4-refill.json`). Section 1 reports its DocMind columns from the negatives sweep and writes "
        "`PENDING (run still going)` for the plain baselines. Rerun with the one command above when the file exists; nothing else changes."))
    parts.append(
        "Pre-registered design (R7 pre-registration, E5; `.claude/plans/claims.md`): FiQA corpus (57,638 documents); all 648 test queries are the "
        "evaluation set; calibration on 100 dev queries (`beir.sample` seed 13). Negatives: 300 SciFact test claims as the off-topic group "
        "(`offtopic` key; seed 13), 300 Quora and 300 SQuAD questions (seed 13), `near_topic` = the 648 test queries with their judged documents "
        "removed. No near-domain group. Embedders nomic-embed-text (GPU) and all-minilm (CPU). Same configurations and plain baselines (BM25, dense, RRF, "
        "convex) as SciDocs; **the cross-encoder rerank was skipped** (CPU cost), so the Table I `Rerank` column does not exist for FiQA and \"best "
        "plain baseline\" is the best of BM25 / dense / RRF / convex (chosen per row after seeing the test numbers: descriptive). Stronger gates "
        "run: max-sim and the LLM sufficiency check (qwen2.5:7b, round-5 prompt, nomic only); classifier (trained on FiQA negatives) and "
        "cross-encoder were not run. Bootstrap: 10,000 paired resamples, seed 20261125 (nDCG deltas of gates), and the sweeps' own paired "
        "bootstrap (`evaluation.stats.paired_bootstrap`, seed 7) for Table I, as in the existing Table I. Thresholds chosen on the test "
        "queries (matched retention) are descriptive; the quality-bounded rule is post hoc. FiQA queries are questions with long documents, so "
        "the \"off-topic\" group here is the scientific claims, not FiQA questions.")

    # ---------------- 1. Table I
    parts.append("## 1. Table I rows: nDCG@10, DocMind channels and plain baselines (648 test queries)")
    t1_rows, t1 = [], {}
    xcheck = []
    for e in EMBEDDERS:
        use_plain = plain_status[e]
        path = fiqa_sweep_path(e, plain=use_plain)
        payload = load(path)
        if use_plain:
            assert payload["test_queries"] == 648 and payload["summary"]["paired"]
        d = table1_data(payload, path) if use_plain else None
        if not use_plain:  # DocMind columns only, from the negatives sweep
            rows = payload["rows"]["test"]
            from common5 import ndcg_at_k, qrels
            per = {k: np.array([ndcg_at_k(r[k], qrels("fiqa", "test")[q], 10) for q, r in rows.items()]) for _, k in DOCMIND_COLS}
            for _, k in DOCMIND_COLS:
                np.testing.assert_allclose(per[k], np.array(payload["summary"]["per_query_ndcg"][k]), rtol=0, atol=1e-12)
            pb = stats.paired_bootstrap(list(per["hybrid_no_floor"]), list(per["vector_only"]))
            saved = payload["summary"]["paired"]["hybrid_no_floor vs vector_only"]
            assert abs(pb["diff"] - saved["diff"]) < 1e-12 and abs(pb["low"] - saved["low"]) < 1e-12
            d = {"n": len(rows), "means": {k: float(v.mean()) for k, v in per.items()}, "per": per, "hybrid_minus_dense": pb, "best_plain": None,
                 "path": rel(path), "alpha": None}
        t1[e] = d
        m = d["means"]
        cell = lambda k: f"{m[k]:.3f}" if k in m else "PENDING (run still going)" if not use_plain else "not run"  # noqa: E731
        hd = d["hybrid_minus_dense"]
        t1_rows.append([e, d["n"], *[cell(k) for _, k in DOCMIND_COLS], f"{hd['diff']:+.4f} [{hd['low']:+.4f}, {hd['high']:+.4f}]",
                        *[cell(k) for _, k in PLAIN_COLS]])
        nums.add("E5 Table I", f"{e}: DocMind dense / BM25 / hybrid nDCG@10 (648 test queries)", " / ".join(f"{m[k]:.4f}" for _, k in DOCMIND_COLS), "1")
        nums.add("E5 Table I", f"{e}: hybrid minus dense Δ [95% CI] (sweep paired bootstrap)",
                 f"{hd['diff']:+.4f} [{hd['low']:+.4f}, {hd['high']:+.4f}]; CI {'excludes' if hd['low'] > 0 or hd['high'] < 0 else 'includes'} 0", "1")
        direction = "below" if hd["high"] < 0 else "above" if hd["low"] > 0 else "not detectably different from"
        nums.add("E5 rule", f"{e}: DocMind hybrid vs DocMind dense on FiQA (paper rule: report fusion result on the non-scientific collection)",
                 f"hybrid {direction} dense ({hd['diff']:+.4f} [{hd['low']:+.4f}, {hd['high']:+.4f}])", "1")
        if use_plain:
            nums.add("E5 Table I", f"{e}: plain BM25 / dense / RRF / convex nDCG@10", " / ".join(f"{m[k]:.4f}" for k in ("bm25_plain", "dense_plain", "rrf_plain", "convex")), "1")
            b = d["best_plain"]
            nums.add("E5 Table I", f"{e}: best plain baseline = {b} ({m[b]:.4f}); hybrid minus best / dense minus best [CI] (descriptive)",
                     f"{d['hybrid_minus_best']['diff']:+.4f} [{d['hybrid_minus_best']['low']:+.4f}, {d['hybrid_minus_best']['high']:+.4f}] / "
                     f"{d['dense_minus_best']['diff']:+.4f} [{d['dense_minus_best']['low']:+.4f}, {d['dense_minus_best']['high']:+.4f}]", "1")
    parts.append(table(["Emb.", "n", "DocMind dense", "DocMind BM25", "DocMind hybrid", "Δ hybrid − dense [95% CI]", "Plain BM25", "Plain dense",
                        "Plain RRF", "Plain convex", "Plain rerank"], t1_rows))
    parts.append("Plain-baseline `Rerank` = not run for FiQA (CPU cost). Convex fusion alpha (tuned on the 100 dev queries by nDCG@10): "
                 + "; ".join(f"{e} {t1[e]['alpha']}" if t1[e]["alpha"] is not None else f"{e} PENDING (run still going)" for e in EMBEDDERS) + ".")
    parts.append("Best plain baseline and contrasts (paired bootstrap of the sweep, 95%; descriptive because the best baseline is chosen after seeing "
                 "the test numbers):")
    rows = []
    for e in EMBEDDERS:
        d = t1[e]
        if d["best_plain"] is None:
            rows.append([e, "PENDING (run still going)", "", "", ""])
            continue
        b = d["best_plain"]
        hb, db = d["hybrid_minus_best"], d["dense_minus_best"]
        rows.append([e, f"{dict((k, n) for n, k in PLAIN_COLS)[b]} ({d['means'][b]:.4f})", f"{d['means']['hybrid_no_floor'] - d['means'][b]:+.4f}",
                     f"{hb['diff']:+.4f} [{hb['low']:+.4f}, {hb['high']:+.4f}]", f"{db['diff']:+.4f} [{db['low']:+.4f}, {db['high']:+.4f}]"])
    parts.append(table(["Emb.", "Best plain baseline", "Hybrid − best (point)", "Hybrid − best [95% CI]", "DocMind dense − best [95% CI]"], rows))
    # cross-check plain vs negatives files
    for e in EMBEDDERS:
        if plain_status[e]:
            a = load(fiqa_sweep_path(e))["summary"]["per_query_ndcg"]
            b = load(fiqa_sweep_path(e, True))["summary"]["per_query_ndcg"]
            diffs = {k: float(np.max(np.abs(np.array(a[k]) - np.array(b[k])))) for k in ("vector_only", "bm25_only", "hybrid_no_floor") + tuple(f"floor_{g:.2f}" for g in GRID)}
            xcheck.append(f"{e}: max |per-query nDCG difference| between the negatives sweep and the plain sweep over DocMind dense/BM25/hybrid and all floors = "
                          f"{max(diffs.values()):.3g}")
    if xcheck:
        parts.append("Cross-check of the two sweep files of one embedder: " + "; ".join(xcheck) + ".")

    # ---------------- 2. Table II
    parts.append("## 2. Table II rows: floors calibrated on the 100 dev queries, applied to the 648 test queries")
    parts.append("Rules as in rounds four and five: **Hit@10 rule** (f*) = highest floor keeping at least 98% of the no-floor hybrid's calibration "
                 "Hit@10; **quality-bounded** (post hoc) = also at most 0.01 calibration nDCG@10 loss and at most two newly empty answerable lists. "
                 "Lists are the saved non-refilled grid lists (`hybrid_no_floor`, `floor_*`). Δ = nDCG@10 of the floor list minus the no-floor hybrid, "
                 "with the 10,000-resample paired bootstrap interval. Empty = answerable test lists that are empty (no floor → floor); newly empty "
                 "= empty with the floor and not without. Rejected = empty lists among the 300 queries of the group, no floor / floor.")
    rows2, share_rows, direction_checks = [], [], []
    for e in EMBEDDERS:
        run = runs[e]
        RUN_IDX[0] = run.test_idx
        # the same row through the round-five direction table code (asserts the saved per-query nDCG equal the recomputed ones)
        cells, extra = gapfill.direction_row(run.path, "dev", "test", 648, "draws")
        assert extra["old"] == (0 if run.hit_floor is None else 1 + GRID.index(run.hit_floor)) and extra["new"] == cfg_index(run.bounded_floor)
        rows2 += floor_rows(run, nums)
        j = cfg_index(run.bounded_floor)
        mine = ci(run.test.nd[:, j] - run.test.nd[:, 0])
        assert np.allclose(mine, extra["delta"], rtol=0, atol=1e-12), (mine, extra["delta"])
        direction_checks.append(f"{e}: gapfill.direction_row (round-five direction-table code) reproduces the quality-bounded-rule Δ {extra['delta'][0]:+.6f}, "
                                f"interval and counts")
        share_rows.append([e, "Hit@10 rule", *extra["shares"]["old"]])
        share_rows.append([e, "quality-bounded", *extra["shares"]["new"]])
        f_old = run.hit_floor
        nums.add("E5 Table II", f"{e}: f* (Hit@10 rule on 100 dev queries) and bootstrap selection share",
                 f"{label(f_old)}; share {extra['shares']['old'][cfg_index(f_old)] if f_old is not None else extra['shares']['old'][0]}; quality-bounded {label(run.bounded_floor)}", "2")
    hdr = ["Emb.", "Rule", "Floor", "nDCG@10 none → floor", "Δ [95% CI]", "Hit@10 none → floor", "Empty answerable none → floor", "Newly empty", "Calibration Δ",
           "Calibration newly empty", *[f"{lab} empty (no floor / floor)" for lab in runs["nomic"].labels]]
    parts.append(table(hdr, rows2))
    parts.append("Calibration bootstrap (5,000 resamples of the 100 dev queries): share choosing each floor (`none`, 0.35, ..., 0.70):")
    parts.append(table(["Emb.", "Rule", "none", *[f"{g:.2f}" for g in GRID]], share_rows))
    parts.append("Checks: " + "; ".join(direction_checks) + ".")

    # ---------------- 3. rejection per negative group, all gates
    parts.append("## 3. Rejection per negative group and answerable kept (floor and max-sim gates)")
    parts.append("Rejection = empty list (DocMind floor) or gate closed (max-sim gate). Wilson 95% intervals. The off-topic group is the 300 SciFact claims; "
                 "near-topic = the 648 test queries with judged documents removed. nDCG Δ vs ungated chunk RRF (10,000 paired resamples, seed 20261125).")
    for e in EMBEDDERS:
        run = runs[e]
        gates = gate_rows_for(run)
        body = []
        for g in gates:
            s = lib5.summarize(run, g)
            body.append([g["name"], *lib5.gate_row_cells(run, s)])
            if "default" in g["name"] or "Hit@10" in g["name"] or "grid" in g["name"]:
                nums.add("E5 gates", f"{run.name}: {g['name']}: kept; Δ nDCG; rejected " + " / ".join(run.labels) + " / near-topic",
                         f"{s['kept']}/{run.test.n}; {s['delta'][0]:+.4f} [{s['delta'][1]:+.4f}, {s['delta'][2]:+.4f}]; "
                         + "; ".join(f"{s['rej'][k][0]}/{s['rej'][k][1]}" for k in run.neg_keys) + f"; {s['near'][0]}/{s['near'][1]}", "3")
        parts.append(f"### {run.name}")
        parts.append(table(["Gate", *lib5.gate_headers(run)], body))

    # ---------------- 4. Table III
    parts.append("## 4. Table III rows: max-sim AUROC, held-out calibrated max-sim, matched retention (descriptive)")
    run_list = [runs[e] for e in EMBEDDERS]
    scorers = {r.name: lib5.maxsim_scorer(r) for r in run_list}
    thr = {r.name: lib5.calibrate_score(scorers[r.name]["calib"], r.calib.rrf_hit) for r in run_list}
    sec = lib5.scorer_sections(run_list, scorers, "max dense similarity", thr)
    parts.append("Section A below has the max-sim AUROC against each negative group (the two AUROC columns coincide here because the score is max-sim "
                 "itself). Section B: held-out calibrated max-sim; the threshold of the first row is the 98% Hit@10 rule applied continuously to the "
                 "calibration max-sim values, the third row is the grid-calibrated max-sim (Table III convention). Section C: matched retention, "
                 "thresholds set on the evaluation queries (oracle, descriptive).")
    parts += sec
    for r in run_list:
        s = scorers[r.name]
        for k, lab in zip(r.neg_keys, r.labels):
            nums.add("E5 Table III", f"{r.name}: max-sim AUROC vs {lab}", f"{lib5.auroc(s['test'], s['negs'][k]):.3f}", "4A")
        nums.add("E5 Table III", f"{r.name}: max-sim AUROC vs near-topic", f"{lib5.auroc(s['test'], s['near']):.3f}", "4A")

    from common5 import matched_threshold

    def gate_text(r, g):
        sm = lib5.summarize(r, g)
        return (f"kept {sm['kept']}/{r.test.n}; Δ nDCG@10 {sm['delta'][0]:+.4f} [{sm['delta'][1]:+.4f}, {sm['delta'][2]:+.4f}]; rejected "
                + " / ".join(f"{lab} {sm['rej'][k][0]}/{sm['rej'][k][1]}" for k, lab in zip(r.neg_keys, r.labels)) + f" / near-topic {sm['near'][0]}/{sm['near'][1]}")
    for r in run_list:
        t_c = thr[r.name][0]
        nums.add("E5 Table III held-out calibrated", f"{r.name}: max-sim calibrated continuously (threshold {t_c:.4f}, Hit@10 {thr[r.name][2]} of {thr[r.name][1]} on 100 dev queries)",
                 gate_text(r, lib5.score_gate(r, t_c, "max-sim", scorers[r.name])), "4B")
        for tname, f in (("DocMind f* (Hit@10 rule)", r.hit_floor), ("DocMind default floor 0.50", 0.50)):
            doc = lib5.docmind_gate(r, f, tname)
            target = int(doc["keep"].sum())
            t_m = matched_threshold(r.test.m, target)
            nums.add("E5 Table III matched retention (descriptive; thresholds set on test queries)", f"{r.name}: {tname}, retention target {target}/{r.test.n}: DocMind floor {label(f)}",
                     gate_text(r, doc), "4C")
            nums.add("E5 Table III matched retention (descriptive; thresholds set on test queries)", f"{r.name}: {tname}, retention target {target}/{r.test.n}: max-sim matched at {t_m:.4f}",
                     gate_text(r, lib5.maxsim_gate(r, t_m, "max-sim matched")), "4C")

    # ---------------- 5. sufficiency
    parts.append("## 5. LLM sufficiency gate on FiQA (qwen2.5:7b, round-5 prompt 1, nomic)")
    assert suff_done.exists(), "sufficiency run not finished"
    analysis = analysis_with_run("fiqa", read_records(suff_path), runs["nomic"])
    assert analysis.complete, analysis.missing
    meta = json.loads((suff_path.parent / (suff_path.name + ".meta.json")).read_text(encoding="utf-8"))
    parts.append(
        f"**Score.** As in `round5/out/sufficiency_gate.md`: `{meta['model']}` through Ollama, temperature {meta['temperature']}, seed {meta['seed']}, one generated "
        f"token, {meta['word_budget']} words per document, top-{meta['top_docs']} documents of the saved `refill_hybrid_no_floor` list, prompt variant "
        f"`{meta.get('prompt_variant')}` (the round-5 prompt); score = log-odds of P(yes) clipped to [1e-12, 1-1e-12]; an empty list or a first token that "
        "is neither yes nor no scores -inf and is rejected. **Threshold**: the 98% Hit@10 rule on the 100 dev calibration queries (reference: ungated "
        "chunk RRF hits). **Gate**: the ungated chunk RRF list when the score reaches the threshold, else an empty list. Near-topic = the 648 "
        "test queries with their judged documents removed. Records per group: " + ", ".join(f"{g} {len(ids)}" for g, ids in analysis.ids.items())
        + f"; prompt text in `{rel(suff_path)}.meta.json`.")
    sp, info = sufficiency_parts([analysis])
    parts += sp
    i = info["fiqa"]
    s = i["summary"]
    run = i["run"]
    parts.append("### Headline row (qwen2.5:7b prompt 1, FiQA, nomic; Table V format)")
    parts.append(table(["Threshold", "Kept", "Δ nDCG@10 [CI]", *[f"{lab} rejected" for lab in run.labels], "Near-topic rejected", "AUROC vs off-topic claims",
                        "AUROC vs near-topic"],
                       [[f"{i['threshold']:.4f} (Hit@10 {i['got']} of {i['ref']})", lib5.wilson_cell(s["kept"], run.test.n), lib5.delta_cell(s["delta"]),
                         *[lib5.wilson_cell(*s["rej"][k]) for k in run.neg_keys], lib5.wilson_cell(*s["near"]),
                         f"{i['auroc'][OFFTOPIC]:.3f}", f"{i['auroc_near']:.3f}"]]))
    nums.add("E5 sufficiency (qwen P1, FiQA)", "threshold; kept; Δ nDCG@10 [CI]",
             f"{i['threshold']:.4f}; {s['kept']}/{run.test.n} ({s['kept'] / run.test.n:.1%}); {s['delta'][0]:+.4f} [{s['delta'][1]:+.4f}, {s['delta'][2]:+.4f}]", "5 (B)")
    nums.add("E5 sufficiency (qwen P1, FiQA)", "rejected " + " / ".join(run.labels) + " / near-topic",
             "; ".join(f"{s['rej'][k][0]}/{s['rej'][k][1]} ({s['rej'][k][0] / s['rej'][k][1]:.1%})" for k in run.neg_keys)
             + f"; {s['near'][0]}/{s['near'][1]} ({s['near'][0] / s['near'][1]:.1%})", "5 (B)")
    nums.add("E5 sufficiency (qwen P1, FiQA)", "AUROC vs off-topic claims / Quora / SQuAD / near-topic",
             " / ".join(f"{i['auroc'][lab]:.3f}" for lab in run.labels) + f" / {i['auroc_near']:.3f}", "5 (A)")
    parts += table3_section([runs[e] for e in EMBEDDERS], nums)
    text = "\n\n".join(parts)
    gate_rows = [{"source": r[0], "section": r[1], "run": r[2], "gate": r[3], "kept": list(r[4]) if r[4] else None, "near": list(r[5]) if r[5] else None}
                 for r in gate_rows_from_text("round7/out/e5_fiqa.md", text)]
    (OUT7 / "e5_gate_rows.json").write_text(json.dumps(gate_rows, indent=1), encoding="utf-8")
    nums.write()
    OUT7.mkdir(exist_ok=True)
    (OUT7 / MD).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT7 / MD, "pending plain baselines:", pending or "none")


if __name__ == "__main__":
    sys.exit(main())
