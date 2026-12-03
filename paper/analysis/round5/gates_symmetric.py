"""Symmetric DocMind-floor vs max-similarity gate comparison from saved round-four sweeps.

Run from the repo root: python paper/analysis/round5/gates_symmetric.py
"""

import numpy as np

from common5 import (
    CONFIGS, COLLECTIONS, CUTOFF, EMBEDDERS, GRID, OUT, R4, RESAMPLES, SEED, calibration_qrel_split, ci, draws,
    fmt_ci, header, load, matched_threshold, ndcg_at_k, pct, qrels, rel, round4_path, table, history_path,
)

SCRIPT = "gates_symmetric.py"
FLOOR_ARRAY = np.array(GRID)
N_CFG = len(CONFIGS)


def eff(t):
    return CUTOFF if t is None else max(CUTOFF, t)


def label(t):
    return "none" if t is None else f"{t:.4f}".rstrip("0").rstrip(".") if t not in GRID else f"{t:.2f}"


class Group:
    """Saved signals and per-config lists for one query group (test, calibration or FiQA)."""

    def __init__(self, rows, grades=None):
        self.n = len(rows)
        self.m = np.array([r["scores"]["max_dense_similarity"] for r in rows.values()], dtype=float)
        assert np.isfinite(self.m).all()
        self.E = np.array([[not r[c] for c in CONFIGS] for r in rows.values()])
        # Keyword evidence read from the highest floor; only defined (and only needed) where m < 0.70.
        self.kw = (self.m < GRID[-1]) & ~self.E[:, -1]
        near = [r.get("near_topic") for r in rows.values()]
        if all(near):
            nm = [x["max_dense_similarity"] for x in near]
            self.near_m = np.array([-np.inf if v is None else v for v in nm], dtype=float)
            self.near_kw = np.array([x["keyword_evidence"] for x in near], dtype=bool)
        if grades is not None:
            self.nd = np.column_stack([
                np.array([ndcg_at_k(r[c], grades[q], 10) for q, r in rows.items()]) for c in CONFIGS])
            self.rrf = np.array([ndcg_at_k(r["rrf_ungated"], grades[q], 10) for q, r in rows.items()])
            assert all(r["rrf_ungated"] for r in rows.values())
            self.hit = self.nd > 0
            self.rrf_hit = self.rrf > 0


class Run:
    def __init__(self, dataset, embedder):
        self.dataset, self.embedder = dataset, embedder
        self.path = round4_path(dataset, embedder)
        payload = load(self.path)
        rows = payload["rows"]
        self.test = Group(rows["test"], qrels(dataset, "test"))
        self.calib = Group(rows["calib"], qrels(dataset, calibration_qrel_split(payload)))
        self.fiqa = Group(rows["offtopic"])
        self.test_idx, self.fiqa_idx = draws(self.test.n), draws(self.fiqa.n)
        self.saved_floor = payload["summary"]["calibrated_floor"]
        self.name = f"{dataset} / {embedder}"


# ----------------------------------------------------------------------------- emulation of the floor decision

def emulate(group):
    """Predicted nonempty list for every config from (max dense similarity, keyword evidence)."""
    effective = np.array([CUTOFF, *GRID])
    return group.kw[:, None] | (group.m[:, None] >= effective[None, :])


def verification(runs):
    rows, total_pairs, total_bad, total_binding, total_bad_binding = [], 0, 0, 0, 0
    near_bad = near_checked = 0
    for run in runs:
        for name, group in (("test", run.test), ("FiQA", run.fiqa), ("calib", run.calib)):
            predicted = emulate(group)
            mismatch = predicted != ~group.E
            binding = group.m[:, None] < np.array([CUTOFF, *GRID])[None, :]
            pairs, bad = mismatch.size, int(mismatch.sum())
            rows.append([run.name, name, group.n, pairs, int(binding.sum()), bad, f"{1 - bad / pairs:.4%}",
                         int(group.kw.sum())])
            total_pairs += pairs
            total_bad += bad
            total_binding += int(binding.sum())
            total_bad_binding += int((mismatch & binding).sum())
        # Consistency of the leave-relevant-out keyword flag with the full-query evidence flag.
        usable = run.test.m < GRID[-1]
        near_checked += int(usable.sum())
        near_bad += int((run.test.near_kw & ~run.test.kw & usable).sum())
    return rows, (total_pairs, total_bad, total_binding, total_bad_binding, near_checked, near_bad)


# ----------------------------------------------------------------------------- lists under a gate

def nearest_index(t, mode="nearest"):
    """Index into CONFIGS of the grid list standing in for threshold ``t`` (0 = no floor)."""
    if t is None:
        return 0
    if mode == "lo":
        return 1 + int(np.max(np.nonzero(FLOOR_ARRAY <= t + 1e-12)[0]))
    if mode == "hi":
        return 1 + int(np.min(np.nonzero(FLOOR_ARRAY >= t - 1e-12)[0]))
    return 1 + int(np.argmin(np.round(np.abs(FLOOR_ARRAY - t), 9)))


def doc_eval(group, t, mode="nearest"):
    """Emptiness is emulated at ``t``; list contents come from the grid list nearest to ``t``."""
    ne = group.kw | (group.m >= eff(t))
    j = nearest_index(t, mode)
    nd = group.nd[:, j].copy()
    unresolved = ne & group.E[:, j]
    for k in range(j - 1, -1, -1):
        if not unresolved.any():
            break
        use = unresolved & ~group.E[:, k]
        nd[use] = group.nd[use, k]
        unresolved &= group.E[:, k]
    overrides = int((ne & group.E[:, j]).sum()) + int((~ne & ~group.E[:, j]).sum())
    nd[~ne] = 0.0
    return ne, nd, overrides


def doc_point(run, t, mode="nearest"):
    ne, nd, overrides = doc_eval(run.test, t, mode)
    return {"t": t, "ne": ne, "nd": nd, "overrides": overrides,
            "fiqa_rej": ~(run.fiqa.kw | (run.fiqa.m >= eff(t))),
            "near_rej": ~run.test.near_kw & (run.test.near_m < eff(t))}


def ms_point(run, t):
    ne = np.ones(run.test.n, bool) if t is None else run.test.m >= t
    return {"t": t, "ne": ne, "nd": run.test.rrf * ne,
            "fiqa_rej": np.zeros(run.fiqa.n, bool) if t is None else run.fiqa.m < t,
            "near_rej": np.zeros(run.test.n, bool) if t is None else run.test.near_m < t}


# ----------------------------------------------------------------------------- calibration (98% Hit@10 rule)

def qualifies(count, reference):
    return 100 * count >= 98 * reference


def calibrate_doc_grid(run):
    c = run.calib
    ref = int(c.hit[:, 0].sum())
    chosen = max((j for j in range(N_CFG) if qualifies(int(c.hit[:, j].sum()), ref)))
    return None if chosen == 0 else GRID[chosen - 1], ref, int(c.hit[:, chosen].sum())


def calibrate_doc_cont(run):
    c = run.calib
    ref = int(c.hit[:, 0].sum())
    mids = (FLOOR_ARRAY[:-1] + FLOOR_ARRAY[1:]) / 2
    cands = {float(x) for x in (*GRID, *mids)} | {float(x) for x in c.m if GRID[0] <= x <= GRID[-1]}
    best, best_hits = None, ref
    for cand in sorted(cands, reverse=True):
        ne, nd, _ = doc_eval(c, cand)
        hits = int((ne & (nd > 0)).sum())
        if qualifies(hits, ref):
            best, best_hits = cand, hits
            break
    return best, ref, best_hits


def calibrate_ms(run, grid):
    c = run.calib
    ref = int(c.rrf_hit.sum())
    cands = GRID if grid else sorted({float(x) for x in c.m if GRID[0] <= x <= GRID[-1]} | {GRID[0], GRID[-1]})
    for cand in sorted(cands, reverse=True):
        hits = int((c.rrf_hit & (c.m >= cand)).sum())
        if qualifies(hits, ref):
            return cand, ref, hits
    return None, ref, ref


# ----------------------------------------------------------------------------- matched retention

def doc_threshold_for_retention(group, target):
    """Highest continuous floor in [0.35, 0.70] keeping at least ``target`` queries (None: no floor)."""
    kept_at_min = int((group.kw | (group.m >= GRID[0])).sum())
    if kept_at_min < target:
        return None
    need = target - int(group.kw.sum())
    if need <= 0:
        return GRID[-1]
    ordered = np.sort(group.m[~group.kw])[::-1]
    return float(min(ordered[need - 1], GRID[-1]))


def ms_grid_for_retention(group, target):
    for g in sorted(GRID, reverse=True):
        if int((group.m >= g).sum()) >= target:
            return g
    return None


# ----------------------------------------------------------------------------- comparison rows

def compare(run, D, M):
    t_idx, f_idx = run.test_idx, run.fiqa_idx
    ungated = run.test.rrf
    out = {"kept": (int(D["ne"].sum()), int(M["ne"].sum()))}
    out["fiqa_counts"] = (int(D["fiqa_rej"].sum()), int(M["fiqa_rej"].sum()))
    out["near_counts"] = (int(D["near_rej"].sum()), int(M["near_rej"].sum()))
    out["fiqa_diff"] = ci(M["fiqa_rej"].astype(float) - D["fiqa_rej"], f_idx)
    out["near_diff"] = ci(M["near_rej"].astype(float) - D["near_rej"], t_idx)
    out["ndcg_ungated"] = float(ungated.mean())
    out["ndcg"] = (float(D["nd"].mean()), float(M["nd"].mean()))
    out["d_vs_ungated"] = ci(D["nd"] - ungated, t_idx)
    out["m_vs_ungated"] = ci(M["nd"] - ungated, t_idx)
    out["m_minus_d"] = ci(M["nd"] - D["nd"], t_idx)
    return out


def rows_for(run, tag, D, M, c):
    n, nf = run.test.n, run.fiqa.n
    ops = [run.name, tag, label(D["t"]), label(M["t"]), f"{c['kept'][0]} / {c['kept'][1]} of {n}"]
    rej = [run.name, tag, pct(c["fiqa_counts"][0], nf), pct(c["fiqa_counts"][1], nf),
           fmt_ci(c["fiqa_diff"], 1, True, 100), pct(c["near_counts"][0], n), pct(c["near_counts"][1], n),
           fmt_ci(c["near_diff"], 1, True, 100)]
    qual = [run.name, tag, f"{c['ndcg_ungated']:.4f}", f"{c['ndcg'][0]:.4f}", f"{c['ndcg'][1]:.4f}",
            fmt_ci(c["d_vs_ungated"], 4, True), fmt_ci(c["m_vs_ungated"], 4, True), fmt_ci(c["m_minus_d"], 4, True)]
    return ops, rej, qual


OPS_HEAD = ["Run", "Point", "DocMind threshold", "Max-sim threshold", "Eval kept (DocMind / max-sim)"]
REJ_HEAD = ["Run", "Point", "FiQA rejected DocMind", "FiQA rejected max-sim", "FiQA Δ pp (max − DocMind) [CI]",
            "Near-topic rejected DocMind", "Near-topic rejected max-sim", "Near-topic Δ pp [CI]"]
QUAL_HEAD = ["Run", "Point", "nDCG@10 ungated RRF", "nDCG DocMind", "nDCG max-sim", "DocMind − ungated [CI]",
             "Max-sim − ungated [CI]", "Max-sim − DocMind [CI]"]


def calibrated_block(runs, grid):
    ops, rej, qual, cal = [], [], [], []
    for run in runs:
        t_d, ref_d, got_d = (calibrate_doc_grid if grid else calibrate_doc_cont)(run)
        t_m, ref_m, got_m = calibrate_ms(run, grid)
        D, M = doc_point(run, t_d), ms_point(run, t_m)
        if grid:
            assert (t_d == run.saved_floor), (run.name, t_d, run.saved_floor)
        c = compare(run, D, M)
        o, r, q = rows_for(run, "calibrated", D, M, c)
        ops.append(o), rej.append(r), qual.append(q)
        cal.append([run.name, f"{got_d} of {ref_d} (hybrid no floor)", f"{got_m} of {ref_m} (ungated RRF)",
                    f"{D['overrides']}"])
    return (table(["Run", "Calibration Hit@10 under DocMind gate", "Calibration Hit@10 under max-sim gate",
                   "Test lists whose emulated emptiness disagrees with the nearest grid list"], cal),
            table(OPS_HEAD, ops), table(REJ_HEAD, rej), table(QUAL_HEAD, qual))


def matched_block(runs, grid):
    out = []
    for run in runs:
        ops, rej, qual, extra = [], [], [], []
        points = [(f"{g:.2f}", g) for g in GRID]
        t_cal = calibrate_doc_grid(run)[0] if grid else calibrate_doc_cont(run)[0]
        if not grid:
            points.append((f"calibrated t* ({label(t_cal)})", "cal"))
        for tag, g in points:
            if g == "cal":
                target = int(doc_point(run, t_cal)["ne"].sum())
            else:
                target = int(doc_point(run, g)["ne"].sum())
            if grid:
                D = doc_point(run, g)
                M = ms_point(run, ms_grid_for_retention(run.test, target))
                star = " (calibrated f*)" if g == t_cal else ""
                tag = tag + star
            else:
                t_d = doc_threshold_for_retention(run.test, target)
                D = doc_point(run, t_d)
                M = ms_point(run, matched_threshold(run.test.m, target))
                lo, hi = doc_point(run, t_d, "lo"), doc_point(run, t_d, "hi")
                extra.append([tag, label(t_d), f"{lo['nd'].mean():.4f} / {D['nd'].mean():.4f} / {hi['nd'].mean():.4f}",
                              D["overrides"]])
            c = compare(run, D, M)
            o, r, q = rows_for(run, f"retention of {tag}", D, M, c)
            ops.append(o), rej.append(r), qual.append(q)
        block = [f"#### {run.name}", table(OPS_HEAD, ops), "", table(REJ_HEAD, rej), "", table(QUAL_HEAD, qual)]
        if not grid:
            block += ["", "DocMind nDCG sensitivity to the grid list standing in for the continuous threshold "
                          "(lower-floor list / nearest list / upper-floor list, mean nDCG@10 on the evaluation queries):", "",
                      table(["Target", "DocMind threshold", "nDCG lower / nearest / upper", "Overridden lists"], extra)]
        out.append("\n".join(block))
    return "\n\n".join(out)


# ----------------------------------------------------------------------------- A7 feasibility (saved kw2 lists)

def a7_table(runs):
    rows = []
    for dataset in ("scifact", "nfcorpus"):
        for embedder in EMBEDDERS:
            payload = load(history_path(dataset, embedder))
            fiqa, test = payload["rows"]["offtopic"], payload["rows"]["test"]
            for floor in ("0.35", "0.50", "0.70"):
                cells = []
                for prefix in ("", "kw2_"):
                    key = f"{prefix}floor_{floor}"
                    cells += [pct(sum(not r[key] for r in fiqa.values()), len(fiqa)),
                              pct(sum(bool(r[key]) for r in test.values()), len(test))]
                rows.append([dataset, embedder, floor, *cells])
    return table(["Collection", "Embedder", "Floor", "FiQA empty, 1-term rule (app)", "Answerable kept, 1-term rule",
                  "FiQA empty, min-2-terms rule", "Answerable kept, min-2-terms rule"], rows)


def kw_prevalence(runs):
    rows = []
    for run in runs:
        f, t = run.fiqa, run.test
        rows.append([run.name, pct(int(f.kw.sum()), f.n), pct(int((f.m >= GRID[-1]).sum()), f.n),
                     pct(int(t.kw.sum()), t.n), pct(int((t.m >= GRID[-1]).sum()), t.n)])
    return table(["Run", "FiQA with keyword evidence (m < 0.70)", "FiQA with max-sim ≥ 0.70",
                  "Eval with keyword evidence (m < 0.70)", "Eval with max-sim ≥ 0.70"], rows)


def main():
    runs = [Run(d, e) for d in COLLECTIONS for e in EMBEDDERS]
    inputs = [rel(run.path) for run in runs] + [rel(history_path(d, e)) for d in ("scifact", "nfcorpus") for e in EMBEDDERS]
    inputs += ["data/benchmarks/<dataset>/qrels/*.tsv", "utils/llama_index/retrieval.py (gate logic read, not run)"]
    rows, (pairs, bad, binding, bad_binding, near_checked, near_bad) = verification(runs)
    parts = [header(SCRIPT, inputs, "Symmetric gate comparison: DocMind floor vs max-similarity gate")]
    parts.append(
        f"Bootstrap: {RESAMPLES:,} paired query resamples, percentile 95% intervals, seed {SEED}, thresholds held fixed "
        "(same style as round four; the FiQA and evaluation resample index matrices are shared by all comparisons of a run). "
        "Max-sim gate: return the ungated chunk RRF ranking (`rrf_ungated`) when the highest dense cosine reaches the "
        "threshold, otherwise an empty list. DocMind: the saved `floor_*` lists, or an emulated floor (below). "
        "Rejection means an empty list. Near-topic rejection removes the positively judged documents' candidates "
        "(saved `near_topic` signals); DocMind rejects when no keyword evidence remains and the remaining max dense "
        f"similarity is below max({CUTOFF}, floor), max-sim rejects below its threshold. "
        "Differences are max-sim minus DocMind, in percentage points for rejection rates.")

    parts.append("## 1. Emulating the DocMind floor decision from saved signals")
    parts.append(
        "In `HybridRetriever._is_credible` a candidate chunk is kept if it is in the keyword-evidence set, or its dense "
        f"similarity is at least the cutoff ({CUTOFF}) and at least the floor. A query's list is therefore empty exactly when "
        "no candidate has keyword evidence and the maximum dense similarity `m` is below max(cutoff, floor). "
        "Keyword evidence is not saved for the real query (only for the leave-relevant-out near-topic case), so it is "
        "read per query from `floor_0.70` (nonempty with m < 0.70 implies evidence); it does not depend on the floor. "
        "The emulation then predicts emptiness for all nine configs (`hybrid_no_floor`, `floor_0.35`..`floor_0.70`); "
        "the table compares it with the saved lists. Eight of the nine configs per query are therefore tested "
        "against a decision rule fitted from the ninth, and the 'binding' column counts pairs where m is below the "
        "effective threshold, so the keyword flag actually decides the outcome.")
    parts.append(table(["Run", "Group", "Queries", "Query × config pairs", "Binding pairs (m below threshold)",
                        "Mismatches", "Agreement", "Queries with keyword evidence"], rows))
    parts.append(
        f"Overall: {pairs - bad:,} of {pairs:,} pairs agree ({1 - bad / pairs:.4%}); among {binding:,} binding pairs "
        f"{binding - bad_binding:,} agree. Consistency of the saved leave-relevant-out keyword flag with the full-query flag "
        f"(a near-topic flag can be true only if the full-query flag is): {near_checked - near_bad:,} of {near_checked:,} "
        "evaluation queries with m < 0.70 consistent.")
    parts.append(
        "Emptiness is therefore reproduced exactly (this also covers the no-floor hybrid, whose cutoff is 0.3). "
        "List contents cannot be emulated, because which chunks survive the gate depends on every candidate's dense score, "
        "and only the top score is saved. For a continuous threshold t the script emulates emptiness exactly and takes "
        "the nDCG@10 of the nearest grid list (ties go to the lower floor); if that grid list's emptiness disagrees "
        "with the emulation, an empty emulated list scores 0 and a nonempty one falls back to the nearest lower-floor "
        "nonempty list (counted as 'overridden'). The continuous floor is restricted to [0.35, 0.70], because keyword "
        "evidence is unknown for queries with m ≥ 0.70. Everything at or on the grid is exact. "
        "Continuous DocMind nDCG is approximate; the matched-retention tables show a lower/nearest/upper grid-list bracket.")

    parts.append("## 2. Both gates on the grid {0.35, 0.40, ..., 0.70}: held-out calibration")
    parts.append(
        "Each gate takes the highest grid threshold whose calibration Hit@10 stays at or above 98% of its own reference "
        "(DocMind: no-floor hybrid; max-sim: ungated RRF, as in round four) on the run's saved calibration queries "
        f"(100 queries; SciFact train sample, NFCorpus dev sample, SciDocs held-out sample). If no grid value qualifies the gate is off. "
        "The DocMind choice is asserted equal to the run's saved calibrated floor.")
    for blk in calibrated_block(runs, True):
        parts.append(blk)

    parts.append("## 3. Both gates continuous in [0.35, 0.70]: held-out calibration")
    parts.append(
        "Same rule with a continuous search: max-sim thresholds are the calibration max-sim values (plus 0.35 and 0.70); "
        "DocMind candidates are the grid values, the grid midpoints and the calibration max-sim values in range. "
        "DocMind nDCG uses nearest grid lists as described in section 1.")
    for blk in calibrated_block(runs, False):
        parts.append(blk)

    parts.append("## 4. Matched retention, both on the grid (descriptive; thresholds set on the evaluation queries)")
    parts.append(
        "For each DocMind floor on the grid the max-sim threshold is the highest grid value retaining at least as many "
        "evaluation queries; if even 0.35 retains fewer the gate is off.")
    parts.append(matched_block(runs, True))

    parts.append("## 5. Matched retention, both continuous (descriptive; thresholds set on the evaluation queries)")
    parts.append(
        "The targets are the DocMind retention counts at each grid floor and at its continuous calibrated threshold t*. "
        "DocMind's threshold is the highest continuous floor in [0.35, 0.70] retaining at least the target; "
        "max-sim's is the highest observed max-sim value retaining at least the target (round-four rule, unbounded).")
    parts.append(matched_block(runs, False))

    parts.append("## 6. A7 feasibility: IDF-weighted keyword rule and min-2-terms rule")
    gate = load(R4 / "gate-analysis.json")
    diffs = [v for r in gate["runs"] for k, v in r["rankings_different_from_paper"]["test"].items() if k.startswith("floor_")]
    hist = [load(history_path(d, e)) for d in ("scifact", "nfcorpus") for e in EMBEDDERS]
    assert all("kw2_floor_0.50" in next(iter(h["rows"][g].values())) for h in hist for g in ("test", "offtopic", "calib"))
    assert not any("near_topic" in r or "scores" in r for h in hist for r in h["rows"]["test"].values())
    assert not history_path("scidocs", "nomic").exists()
    parts.append(
        "**Min-2-terms.** Already evaluated and saved: the historical sweeps (`keyword_min_terms: 2`) store, besides the app's "
        "1-term rule lists (`floor_*`), a second set of lists under the min-2-terms rule (`kw2_floor_*`, `kw2_hybrid_no_floor`) "
        "for SciFact and NFCorpus (test, FiQA and calibration groups; checked by the script). So FiQA rejection (empty lists), "
        "answerable kept and nDCG@10 of the min-2 rule can be read offline for those two collections on the grid. "
        "What the saved data cannot give: (i) SciDocs (no historical sweep exists; the round-four SciDocs sweeps use the 1-term rule); "
        "(ii) near-topic rejection under min-2 (historical sweeps carry no `near_topic` signals and no `max_dense_similarity`, "
        "so the symmetric comparison against max-sim cannot be repeated under min-2 without a new trace run); "
        "(iii) continuous floors for min-2: the min-2 keyword flag could be read from `kw2_floor_0.70`, but the max-sim values "
        "would have to be joined by query ID from the round-four sweeps, and the round-four test lists differ from the historical "
        f"ones for {min(diffs)} to {max(diffs)} queries per `floor_*` config (gate-analysis `rankings_different_from_paper`), "
        "so the join is not exact. Saved comparison, grid floors (historical sweeps):")
    parts.append(a7_table(runs))
    parts.append(
        "Keyword evidence under the app's 1-term rule is what lets DocMind keep queries below the floor; how often it occurs "
        "(read from `floor_0.70` as in section 1):")
    parts.append(kw_prevalence(runs))
    parts.append(
        "**IDF-weighted rule.** Not computable from the saved results. The keyword flag is a function of each query's "
        "stemmed content terms and every chunk's token set (and the synonym tables), none of which are saved: "
        "only per-query max dense similarity, top-10 score traces, ranked document IDs and one boolean flag are. "
        "Needed: (1) re-chunk the corpora with the app chunker and tokenize chunks and queries with the app tokenizer "
        "(CPU only, no embeddings or LLM calls), compute per-term IDF over the chunk set, and re-evaluate the evidence flag "
        "per query for the full and the leave-relevant-out cases; with the saved max dense similarity this gives exact "
        "gate emptiness, hence FiQA rejection, answerable kept, newly empty lists and near-topic rejection. "
        "(2) For nDCG@10 of the gated lists, the per-chunk dense scores of the dense candidate pool (or a re-run of retrieval "
        "with the new `_keyword_evidence`, as `evaluation/retrieval_ext.py` does for min-2) because list contents depend on "
        "which chunks survive. Step (1) alone is enough for the rejection numbers if the chunker output is deterministic; "
        "it was not run here (the task is limited to saved results).")

    OUT.mkdir(exist_ok=True)
    (OUT / "gates_symmetric.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT / "gates_symmetric.md")


if __name__ == "__main__":
    main()
