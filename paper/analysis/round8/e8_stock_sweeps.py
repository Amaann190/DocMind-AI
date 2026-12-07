"""Round eight, E8 (part 1): stock LlamaIndex retrieval sweeps, cutoff calibration, transfer and sample dependence, per the "R8 pre-registration".

Run from the repo root: see the command at the top of out/e8_stock_sweeps.md.
Reads `paper/results/round8/stock-sweep-<dataset>-<embedder>.json` (4 collections x 2 embedders; absent files are reported PENDING and a rerun fills
them), `stock-cutoff.json`, the DocMind sweeps of rounds 5 / 7 (dense nDCG@10 and max-similarity references) and round5/out/calibration_robustness.md
(DocMind Table IV). No model is called.
"""

import sys

import numpy as np

from common8 import (
    COLLECTIONS, OUT8, PENDING, R8, Numbers, Run7, draws, fiqa_sweep_path, header8, lib5, load, pct, qrels, rel, table, wilson_cell, write_md,
)
from common7 import md_tables
import stock8
from evaluation import stock
from gates_symmetric import calibrate_ms

SCRIPT = "e8_stock_sweeps.py"
MD = "e8_stock_sweeps.md"
MAJOR = ("scifact", "nfcorpus", "scidocs", "fiqa")


def docmind_reference(dataset, emb):
    """DocMind max-similarity numbers of the same collection x embedder: calibrated thresholds (grid, continuous), f*, test and off-topic max similarities."""
    from lib5 import Run5
    label = stock8.DOCMIND_LABEL[emb]
    run = Run7("fiqa", label, fiqa_sweep_path(label), "SciFact claims") if dataset == "fiqa" else Run5(dataset, label)
    out = {"t_grid": calibrate_ms(run, True)[0], "t_cont": calibrate_ms(run, False)[0], "f_star": run.hit_floor, "test_m": run.test.m.copy(),
           "off_m": run.fiqa.m.copy(), "path": rel(run.path)}
    del run
    return out


def docmind_table4():
    """DocMind Table IV (round 5, pool design, Hit@10 rule): {run name 'scifact / nomic': (draws with loss > 0.01, FiQA rejection median)}."""
    text = (stock8.R5.parent.parent / "analysis" / "round5" / "out" / "calibration_robustness.md").read_text(encoding="utf-8")
    out = {}
    for heading, header, rows in md_tables(text):
        if "Draws with loss > 0.01" not in header or not any(h.startswith("A.") for h in heading):
            continue
        for cells in rows:
            if cells[1] == "pool" and cells[2] == "Hit@10":
                out[cells[0]] = (cells[header.index("Draws with loss > 0.01")], cells[header.index("FiQA rejection median")])
    return out


def main():
    nums = Numbers("e8sweeps", MD, "paper/results/round8/stock-sweep-<collection>-<embedder>.json (rows.<group>.<query>.top1, .docs); stock-cutoff.json")
    runs, pending = {}, []
    for ds in MAJOR:
        for emb in stock8.EMBS:
            r = stock8.load_run(ds, emb)
            if r is None:
                pending.append((ds, emb))
            else:
                runs[(ds, emb)] = r
    frozen = load(R8 / "stock-cutoff.json")
    inputs = [rel(r["path"]) for r in runs.values()] + [rel(R8 / "stock-cutoff.json"), "paper/results/round5/sweep-<collection>-<embedder>-latest-round4-refill.json (DocMind dense nDCG@10 reference)",
                                                         "paper/results/round7/sweep-fiqa-<embedder>-latest-round4-refill.json", "paper/analysis/round5/out/calibration_robustness.md (DocMind Table IV)",
                                                         "evaluation/stock.py (calibrate_cutoff, passes_cutoff, GRID; imported)"]
    parts = [header8(SCRIPT, inputs, "E8: stock LlamaIndex, retrieval sweeps, cutoff calibration, transfer and sample dependence (round eight)")]
    parts.append(
        "Pre-registered (R8 pre-registration, E8; `.claude/plans/claims.md`). **System**: llama_index.core 0.14 defaults (SentenceSplitter 1024/200, in-memory VectorStoreIndex, "
        "similarity_top_k 2, SimilarityPostprocessor cutoff when set, default response synthesizer and QA prompt), Ollama embeddings on raw text, no query normalisation, no BM25, "
        "no keyword rule; the empty answer path = top-1 chunk similarity < t. **Metrics**: ranking nDCG@10 from the retriever with the top 100 chunks collapsed to documents by best "
        "chunk (descriptive vs DocMind dense `vector_only`, same queries); cutoff t by the Hit@10 98% rule on the 100 calibration queries (`stock.calibrate_cutoff`: highest t on the grid "
        "0.35..0.70 step 0.05, and continuously, keeping >= 98% of the no-cutoff Hit@10); at t: answerable kept, nDCG@10 delta vs no cutoff (paired bootstrap 10,000 resamples, seed 20261125), "
        "rejection per negative group, near-topic rejection (`near_topic` = query without its judged documents), AUROC of top-1 similarity (answerable vs off-topic group). "
        "Transfer and sample dependence are descriptive.")
    parts.append("## Readings")
    parts.append("1. **Sample dependence pool.** The pre-registration says \"5,000 random 100-query calibration samples (as Table IV)\". Table IV samples 100 distinct queries from a larger "
                 "saved pool (SciFact 809 train, NFCorpus 324 dev, SciDocs 1,000 test). The stock sweeps hold only the 100 calibration queries and the evaluation queries, so the pool here is "
                 "calibration + evaluation queries (SciFact 400, NFCorpus 423, SciDocs 1,000, FiQA 748) and each draw is evaluated on the remaining pool queries (the \"complement\" design Table IV "
                 "uses for SciDocs, where the pool is identical). Draws: `default_rng(20261125)`, `rng.choice(n, 100, replace=False)` in sequence; grid rule only. "
                 "Only SciDocs is therefore directly comparable with DocMind Table IV; the other rows differ in pool and are marked.")
    parts.append("2. **Ranking nDCG@10 of the stock retriever** uses `docs` (top-100 chunks collapsed to documents by best chunk); DocMind dense = the saved `vector_only` list of the same "
                 "embedder's round-5 / round-7 sweep on the same test queries (DocMind chunks and indexes differently, so the difference is descriptive).")
    parts.append("3. **Cutoff when no grid value qualifies**: none = cutoff off (reported \"off\"). Rejection of the near-domain groups uses the same top-1 rule at t.")
    if pending:
        parts.append("**PENDING sweeps** (file absent): " + ", ".join(f"{ds} / {emb}" for ds, emb in pending) + ". Rerun this script when they appear; all tables fill automatically.")

    # ---- 0 checks
    parts.append("## 0. Integrity")
    rows = []
    for (ds, emb), r in runs.items():
        v = r["verified"] or {}
        rows.append([r["name"], r["generated"], r["n_docs"], r["n_chunks"], len(r["test_ids"]), len(r["cal_ids"]), r["cal_split"], v.get("queries", ""),
                     v.get("same_chunk_ids", ""), v.get("max_abs_similarity_diff", "")])
    parts.append(table(["Run", "Generated", "Documents", "Chunks", "Evaluation queries", "Calibration queries", "Calibration split",
                        "Queries verified vs `VectorIndexRetriever`", "Same chunk ids", "Max |similarity difference|"], rows))
    sc = runs.get(("scifact", "nomic"))
    if sc is not None:
        cal = sc["calibration"]
        ok = cal["grid"] == frozen["scifact_nomic"] and abs(cal["continuous"] - frozen["continuous"]) < 1e-12
        parts.append(f"Frozen live cutoff (`stock-cutoff.json`): {frozen['scifact_nomic']} (grid), {frozen['continuous']:.6f} (continuous). Recomputed here from the SciFact nomic sweep: grid "
                     f"{cal['grid']}, continuous {cal['continuous']:.6f}, Hit@10 without cutoff on the 100 calibration claims {cal['hit@10_no_cutoff']:.2f}: {'MATCH' if ok else 'MISMATCH'}.")
        assert ok
        nums.add("E8 live cutoff", "SciFact nomic calibrated cutoff (grid / continuous), Hit@10 no cutoff", f"{cal['grid']} / {cal['continuous']:.4f}; {cal['hit@10_no_cutoff']:.2f}", "0",
                 "stock-cutoff.json")

    # ---- 1 ranking
    parts.append("## 1. Ranking nDCG@10 (descriptive): stock retriever vs DocMind dense")
    rows = []
    for (ds, emb), r in runs.items():
        idx = draws(len(r["test_ids"]))
        d = r["test_nd"] - r["docmind_dense_nd"]
        mean, lo, hi = stock8.ci_triple(d, idx)
        r["nd_delta"] = (mean, lo, hi)
        rows.append([r["name"], len(r["test_ids"]), f"{r['test_nd'].mean():.4f}", f"{r['docmind_dense_nd'].mean():.4f}", f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]"])
        nums.add("E8 ranking nDCG@10", f"{r['name']}: stock / DocMind dense / difference [CI]",
                 f"{r['test_nd'].mean():.4f} / {r['docmind_dense_nd'].mean():.4f} / {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]", "1", rel(r["path"]))
    parts.append(table(["Run", "Queries", "Stock nDCG@10", "DocMind dense nDCG@10", "Stock - DocMind dense [95% CI]"], rows))

    # ---- 2 cutoffs
    parts.append("## 2. Cutoff t by the Hit@10 98% rule (100 calibration queries) and the cutoff at t")
    parts.append("Rejection = share of the negative group whose top-1 similarity is below t (empty answer path). Answerable kept = evaluation queries with top-1 >= t. nDCG@10 delta = gated minus ungated "
                 "(an emptied query scores 0). AUROC: top-1 similarity of the answerable evaluation queries vs the off-topic group (FiQA queries for the science collections, SciFact claims for FiQA).")
    cut_rows, at = [], {}
    neg_cols = {}
    for (ds, emb), r in runs.items():
        for k in r["groups"]:
            neg_cols.setdefault(k, stock8.neg_label(k))
    order = [k for k in ("offtopic", "neg_quora", "neg_squad") if k in neg_cols] + sorted(k for k in neg_cols if k.startswith("neg_near_"))
    for (ds, emb), r in runs.items():
        idx = draws(len(r["test_ids"]))
        cal = r["calibration"]
        for mode, t in (("grid", cal["grid"]), ("continuous", cal["continuous"])):
            m = stock8.at_cutoff(r, t, idx)
            at[(ds, emb, mode)] = m
            rej = [pct(*m["rej"][k]) if k in m["rej"] else "n/a" for k in order]
            d = m["delta"]
            cut_rows.append([r["name"], mode, f"{cal['hit@10_no_cutoff']:.2f}", stock8.fmt_t(t), pct(m["kept"], m["n"]), f"{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]", *rej, pct(*m["near"]),
                             f"{m['auroc_offtopic']:.3f}", f"{m['auroc_near']:.3f}"])
            nums.add("E8 cutoff", f"{r['name']} {mode}: t; answerable kept; nDCG@10 delta [CI]; rejection " + "/".join(neg_cols[k] for k in order if k in m["rej"]) +
                     "; near-topic; AUROC off-topic",
                     f"t {stock8.fmt_t(t)}; {pct(m['kept'], m['n'])}; {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]; " + "; ".join(pct(*m["rej"][k]) for k in order if k in m["rej"]) +
                     f"; near {pct(*m['near'])}; AUROC {m['auroc_offtopic']:.3f}", "2", rel(r["path"]))
    parts.append(table(["Run", "Rule", "Calibration Hit@10, no cutoff", "t", "Answerable kept", "nDCG@10 delta [CI]", *[neg_cols[k] + " rejected" for k in order],
                        "Near-topic rejected", "AUROC vs off-topic", "AUROC vs near-topic"], cut_rows))
    parts.append("Near-domain groups: for SciFact, NFCorpus and SciDocs the other two science collections' queries; FiQA has none (as for DocMind). Held-out calibrated rows: t is set on the 100 "
                 "calibration queries only; the evaluation queries enter only the metrics.")

    # ---- 3 transfer
    parts.append("## 3. Transfer of each calibrated cutoff (descriptive)")
    parts.append("Each source run's calibrated t (grid and continuous) applied unchanged to the other embedder on the same collection and to the other collections (same embedder and the other embedder). "
                 "Kept = answerable evaluation queries of the target with top-1 >= t; off-topic = share of the target's off-topic group rejected; nDCG@10 delta vs no cutoff on the target.")
    for mode in ("grid", "continuous"):
        rows = []
        for (sds, semb), src in runs.items():
            t = src["calibration"][mode]
            for (tds, temb), tgt in runs.items():
                if (sds, semb) == (tds, temb):
                    continue
                kind = ("other embedder, same collection" if tds == sds else "other collection, same embedder" if temb == semb else "other collection, other embedder")
                m = stock8.at_cutoff(tgt, t, draws(len(tgt["test_ids"])))
                rows.append([src["name"], stock8.fmt_t(t), tgt["name"], kind, pct(m["kept"], m["n"]), f"{m['delta'][0]:+.4f}", pct(*m["rej"]["offtopic"]), pct(*m["near"])])
                if tds == sds:
                    nums.add("E8 transfer", f"{mode}: t of {src['name']} ({stock8.fmt_t(t)}) applied to {tgt['name']}: answerable kept; nDCG@10 delta; off-topic rejected",
                             f"{pct(m['kept'], m['n'])}; {m['delta'][0]:+.4f}; {pct(*m['rej']['offtopic'])}", "3", rel(tgt["path"]))
        parts.append(f"### Calibrated {mode}")
        parts.append(table(["Source run (t from)", "t", "Target run", "Transfer kind", "Answerable kept", "nDCG@10 delta", "Off-topic rejected", "Near-topic rejected"], rows))

    # ---- 4 sample dependence
    parts.append("## 4. Sample dependence of the calibrated cutoff (5,000 random 100-query calibration samples, grid rule)")
    parts.append("Share of draws with evaluation nDCG@10 loss > 0.01 (no cutoff minus chosen cutoff, over the pool queries not in the sample) and the median off-topic rejection at the chosen "
                 "cutoff (0 when no grid value qualifies = cutoff off). Pool = calibration + evaluation queries (see Readings 1).")
    t4 = docmind_table4()
    rows, dm_rows, samples = [], [], {}
    for (ds, emb), r in runs.items():
        s = stock8.sample_summary(stock8.draw_calibration_samples(r))
        samples[(ds, emb)] = s
        dm = t4.get(f"{ds} / {stock8.DOCMIND_LABEL[emb]}")
        rows.append([r["name"], len(r["cal_ids"]) + len(r["test_ids"]), f"{s['loss_gt_001']}/{s['n']} ({s['loss_gt_001'] / s['n']:.1%})",
                     f"{s['median_loss']:.4f} ({s['p5_loss']:.4f} to {s['p95_loss']:.4f})", f"{s['median_off']:.1%} ({s['p5_off']:.1%} to {s['p95_off']:.1%})",
                     ", ".join(f"{k} {v}" for k, v in s["shares"].items() if v), (dm[0] if dm else "n/a (FiQA not in Table IV)"), (dm[1] if dm else "n/a")])
        nums.add("E8 sample dependence", f"{r['name']}: draws with loss > 0.01; median off-topic rejection; (5th-95th); chosen cutoffs",
                 f"{s['loss_gt_001']}/{s['n']} ({s['loss_gt_001'] / s['n']:.1%}); {s['median_off']:.1%} ({s['p5_off']:.1%} to {s['p95_off']:.1%}); " +
                 ", ".join(f"{k} {v}" for k, v in s["shares"].items() if v), "4", rel(r["path"]))
    parts.append(table(["Run", "Pool queries", "Draws with nDCG@10 loss > 0.01", "Median loss (5th to 95th)", "Off-topic rejection, median (5th to 95th)", "Cutoffs chosen (draws)",
                        "DocMind Table IV: draws with loss > 0.01 (round 5, larger pools for SciFact/NFCorpus)", "DocMind Table IV: FiQA rejection median"], rows))

    # ---- 5 DocMind comparison inputs
    parts.append("## 5. Inputs for the generality paragraph: where stock LlamaIndex and DocMind agree or differ")
    parts.append("DocMind's gate analogous to the stock cutoff is the max-similarity gate calibrated by the same Hit@10 98% rule (round-5 `gates_symmetric.calibrate_ms`); DocMind's own floor f* is shown too. "
                 "Transfer for DocMind max-sim: its calibrated t applied unchanged to the other embedder (same collection) with kept = share of answerable evaluation queries with max similarity >= t and "
                 "off-topic = share of the off-topic group below t.")
    ref = {}
    for ds in MAJOR:
        for emb in stock8.EMBS:
            if (ds, emb) in runs:
                ref[(ds, emb)] = docmind_reference(ds, emb)
    rows, cross = [], []
    for (ds, emb), r in runs.items():
        d = ref[(ds, emb)]
        rows.append([r["name"], stock8.fmt_t(r["calibration"]["grid"]), stock8.fmt_t(r["calibration"]["continuous"]), stock8.fmt_t(d["t_grid"]), stock8.fmt_t(d["t_cont"]),
                     stock8.fmt_t(d["f_star"])])
    parts.append(table(["Run", "Stock cutoff grid", "Stock cutoff continuous", "DocMind max-sim t grid", "DocMind max-sim t continuous", "DocMind floor f* (grid)"], rows))
    for ds in MAJOR:
        pair = {emb: (ds, emb) for emb in stock8.EMBS}
        if not all(k in runs for k in pair.values()):
            cross.append([ds, PENDING, PENDING, PENDING, PENDING])
            continue
        for src_e, tgt_e in (("nomic", "all-minilm"), ("all-minilm", "nomic")):
            s, t = runs[(ds, src_e)], runs[(ds, tgt_e)]
            m = stock8.at_cutoff(t, s["calibration"]["grid"], draws(len(t["test_ids"])))
            dm_t, dm_tgt = ref[(ds, src_e)]["t_grid"], ref[(ds, tgt_e)]
            if dm_t is None:
                dm_cell = "source gate off"
            else:
                dm_cell = f"kept {pct(int((dm_tgt['test_m'] >= dm_t).sum()), len(dm_tgt['test_m']))}; off-topic {pct(int((dm_tgt['off_m'] < dm_t).sum()), len(dm_tgt['off_m']))}"
            cross.append([f"{ds}: t from {src_e} -> {tgt_e}", f"stock {stock8.fmt_t(s['calibration']['grid'])} / DocMind {stock8.fmt_t(dm_t)}",
                          f"kept {pct(m['kept'], m['n'])}; off-topic {pct(*m['rej']['offtopic'])}", dm_cell,
                          f"target's own t: stock {stock8.fmt_t(t['calibration']['grid'])} / DocMind {stock8.fmt_t(dm_tgt['t_grid'])}"])
            nums.add("E8 vs DocMind transfer", f"{ds}: grid t from {src_e} applied to {tgt_e}", f"stock {cross[-1][2]} | DocMind {dm_cell}", "5", rel(t["path"]))
    parts.append("### Grid thresholds applied across embedders (same collection)")
    parts.append(table(["Transfer", "t (stock / DocMind)", "Stock cutoff at the target", "DocMind max-sim at the target", "Target's own calibrated t"], cross))
    parts.append("The paper states a finding as common to both systems only where both rows above show it (threshold not transferring across embedders; sample dependence; see also the end-to-end "
                 "result in `e8_endtoend.md` and E7 for \"no gate catching missing evidence\"). Compare the Table IV columns in section 4 for sample dependence.")
    nums.write()
    write_md(MD, parts)


if __name__ == "__main__":
    sys.exit(main())
