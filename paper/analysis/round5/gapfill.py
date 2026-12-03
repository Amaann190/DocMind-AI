"""Gap fills: mxbai (SciFact train pool, NFCorpus dev pool, SciDocs) and nomic with task prefixes (SciDocs), next to the
existing nomic / minilm reference rows, with the paper's existing calibration rules, CI method and seeds (offline, saved sweeps only).

Run from the repo root: python paper/analysis/round5/gapfill.py

How the existing per-embedder numbers were produced (the code is imported or copied, not re-derived):
  * round-four `calibration.py` (rules `choose`, direction table with a 10,000-resample paired bootstrap in chunks of 1,000, 5,000
    calibration-bootstrap selection shares, SciFact 809-query draws) and round-five `calibration_robustness.py` (random 100-query
    draws from a pool, bootstrap design, FiQA rejection) for the SciFact / NFCorpus held-out pools and for SciDocs;
  * round-four `exp_scidocs.py` for the SciDocs calibration table (10,000 paired resamples, `default_rng(20261125).integers(n, ...)`).
All nomic / minilm rows are recomputed here from the existing sweeps and asserted equal to the committed round-four / round-five
outputs (`calibration.md`, `calibration_robustness.md`, `scidocs_analysis.json`) before the new rows are written.
"""

import json

import numpy as np

import calibration_robustness as cr
from common5 import (
    CONFIGS, COLLECTIONS, FLOORS, OUT, R4, RESULTS, ROOT, SEED, ci, draws, header, history_path, load, qrels, rel, round4_path, table,
)
from lib5 import R5
from calibration_robustness import DRAWS, SIZE, Setting, choose, evaluate, fmt_stats, metrics

SCRIPT = "gapfill.py"
ROUND4_MD = cr.ROUND4_MD
ROBUST_MD = OUT / "calibration_robustness.md"
SCIDOCS_JSON = ROOT / "paper" / "analysis" / "round4" / "out" / "scidocs_analysis.json"
MX = "mxbai-embed-large-latest-plain"
NEW_FILES = {
    ("scifact", "pool"): R5 / f"sweep-scifact-train-{MX}-round4-refill.json",
    ("nfcorpus", "pool"): R5 / f"sweep-nfcorpus-dev-{MX}-round4-refill.json",
    ("scidocs", "mxbai"): R5 / f"sweep-scidocs-{MX}-round4-refill.json",
    ("scidocs", "nomic+prefix"): R5 / "sweep-scidocs-nomic-embed-text-latest-plain-prefix-round4-refill.json",
}
MXBAI_MAIN = {d: RESULTS / f"sweep-{d}-{MX}.json" for d in ("scifact", "nfcorpus")}
CHECKS = []  # (what, passed)


def check(what, ok):
    CHECKS.append((what, bool(ok)))
    assert ok, what


# ----------------------------------------------------------------------------- settings (same rules as calibration_robustness.Setting)

class NewSetting(Setting):
    """Setting with explicit paths for the new sweeps; the attributes `evaluate` needs are filled exactly as `Setting` does."""

    def __init__(self, dataset, label, main_path, pool_path=None):
        self.dataset, self.embedder, self.name = dataset, label, f"{dataset} / {label}"
        if dataset == "scidocs":
            payload = load(main_path)
            rows = payload["rows"]
            grades = qrels("scidocs", "test")
            pool_rows = dict(sorted({**rows["test"], **rows["calib"]}.items()))
            self.fixed_calib = metrics(rows["calib"], grades)
            self.fixed_eval = metrics(rows["test"], grades)
            self.pool = metrics(pool_rows, grades)
            self.pool_kind = "complement"
            self.fiqa = rows["offtopic"]
            self.inputs = [rel(main_path)]
            self.pool_desc = f"{len(pool_rows)} test queries"
        else:
            pool_split = {"scifact": "train", "nfcorpus": "dev"}[dataset]
            main, pool = load(main_path), load(pool_path)
            self.fixed_calib = metrics(main["rows"]["calib"], qrels(dataset, main["calibration_split"]))
            self.fixed_eval = metrics(main["rows"]["test"], qrels(dataset, "test"))
            pool_rows = dict(sorted(pool["rows"]["test"].items()))
            self.pool = metrics(pool_rows, qrels(dataset, pool_split))
            self.pool_kind = "fixed"
            self.fiqa = main["rows"]["offtopic"]
            self.inputs = [rel(main_path), rel(pool_path)]
            self.pool_desc = f"{len(pool_rows)} {pool_split} queries"
        self.fiqa_reject = np.array([sum(not r[c] for r in self.fiqa.values()) / len(self.fiqa) for c in CONFIGS])


def md_cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_robust():
    """Rows of calibration_robustness.md tables A and B keyed (run, design, rule) -> ('share'|'stat', cells)."""
    out = {}
    for line in ROBUST_MD.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or (" | pool | " not in line and " | bootstrap | " not in line):
            continue
        cells = md_cells(line)
        out[(cells[0], cells[1], cells[2], "share" if len(cells) == 12 else "stat")] = cells
    return out


# ----------------------------------------------------------------------------- direction rows (round-four calibration.md format)

def bootstrap_means(delta, draws_=10_000):
    """Round-four calibration.py: one generator, chunks of 1,000 resamples."""
    rng = np.random.default_rng(SEED)
    return np.concatenate([delta[rng.integers(len(delta), size=(size, len(delta)))].mean(axis=1)
                           for size in [1000] * (draws_ // 1000)])


def frequencies(picks):
    counts = np.bincount(picks, minlength=len(FLOORS))
    return [f"{count / 5000:.2%}" for count in counts]


def direction_row(path, cal_split, eval_split, n_eval, method):
    """One calibration -> evaluation row: the saved `calib` group (qrels `cal_split`) selects the floor, the `test` group
    (qrels `eval_split`) is evaluated. Values as in round-four calibration.py (method 'chunk') or exp_scidocs.py (method 'draws')."""
    payload = load(path)
    rows = payload["rows"]
    check(f"{path.name}: {n_eval} evaluation queries", len(rows["test"]) == n_eval and len(rows["calib"]) == 100)
    gc, gt = qrels(payload["dataset"], cal_split), qrels(payload["dataset"], eval_split)
    cal, test = metrics(rows["calib"], gc), metrics(rows["test"], gt)
    old, new = choose(*cal, np.arange(100))
    saved = payload["summary"]["calibrated_floor"]
    check(f"{path.name}: Hit@10 rule on the calibration queries reproduces the saved calibrated_floor",
          (None if not old else float(FLOORS[old])) == saved)
    for column, config in enumerate(CONFIGS):  # the saved per-query nDCG of the sweep equals the recomputed one
        np.testing.assert_allclose(test[0][:, column], payload["summary"]["per_query_ndcg"][config], rtol=0, atol=1e-13)
    check(f"{path.name}: recomputed per-query nDCG@10 equals the sweep summary for all 10 lists", True)
    boot = np.random.default_rng(SEED).integers(100, size=(5000, 100))
    shares = {rule: frequencies(p) for rule, p in zip(("old", "new"), choose(*cal, boot), strict=True)}
    mean = test[0].mean(axis=0)
    delta = test[0][:, new] - test[0][:, 0]
    if method == "chunk":
        lo, hi = np.percentile(bootstrap_means(delta), [2.5, 97.5])
        dmean = float(delta.mean())
    else:
        dmean, lo, hi = ci(delta, draws(len(delta)))
    off = rows["offtopic"]
    rejected = lambda config: sum(not r[config] for r in off.values())  # noqa: E731
    cells = [str(len(rows["test"])), FLOORS[old], FLOORS[new], f"{mean[0]:.6f} → {mean[new]:.6f}",
             f"{dmean:+.6f} [{lo:+.6f}, {hi:+.6f}]", f"{test[1].sum(axis=0)[0]} → {test[1].sum(axis=0)[new]}",
             f"{test[2].sum(axis=0)[0]} → {test[2].sum(axis=0)[new]}",
             f"{rejected(CONFIGS[new])}/300 ({rejected(CONFIGS[new]) / 300:.2%})",
             f"{(cal[0][:, new] - cal[0][:, 0]).mean():+.6f}", str(np.count_nonzero(cal[2][:, new] & ~cal[2][:, 0])),
             f"{mean[old] - mean[0]:+.6f}"]
    # Operating point of the old (Hit@10) rule, printed in section C: same functions and seed as the new-rule interval above.
    old_delta_arr = test[0][:, old] - test[0][:, 0]
    if method == "chunk":
        o_lo, o_hi = np.percentile(bootstrap_means(old_delta_arr), [2.5, 97.5])
        old_point = (float(old_delta_arr.mean()), float(o_lo), float(o_hi))
    else:
        old_point = None
    extra = {"old": old, "new": new, "shares": shares, "old_point": old_point, "mean": mean, "hits": test[1].sum(axis=0), "empty": test[2].sum(axis=0),
             "newly_empty": (test[2] & ~test[2][:, :1]).sum(axis=0), "fiqa": {c: rejected(c) for c in CONFIGS},
             "delta": (dmean, float(lo), float(hi)), "cal_hits": cal[1].sum(axis=0), "cal_empty": cal[2].sum(axis=0),
             "cal_new_empty": (cal[2] & ~cal[2][:, :1]).sum(axis=0), "cal_delta": (cal[0] - cal[0][:, :1]).mean(axis=0)}
    return cells, extra


def parse_round4_calibration():
    """Main table of round-four calibration.md: (direction, embedding) -> 13 cells; selection shares (direction, embedding, rule)."""
    text = ROUND4_MD.read_text(encoding="utf-8")
    main_text, rest = text.split("## Calibration bootstrap selection shares")
    main, shares = {}, {}
    for line in main_text.splitlines():
        cells = md_cells(line)
        if len(cells) == 13 and " → " in cells[0]:
            main[(cells[0], cells[1])] = cells
    for line in rest.split("## SciFact training draws")[0].splitlines():
        cells = md_cells(line)
        if len(cells) == 12 and " → " in cells[0]:
            shares[(cells[0], cells[1], cells[2])] = cells[3:]
    return main, shares


# ----------------------------------------------------------------------------- main

def sweep_meta(path):
    payload = load(path)
    rows = payload["rows"]
    sample = next(iter(rows["test"].values()))
    configs = payload["summary"]["configurations"]
    return [rel(path), payload["embedding"], f"{payload['dataset']} / {payload['split']}", len(rows["test"]),
            f"{payload['calibration_split']} ({len(rows['calib'])})", payload["calibrated_floor"] if "calibrated_floor" in payload else
            payload["summary"]["calibrated_floor"], payload.get("keyword_min_terms"), payload.get("nomic_prefixes"),
            "yes" if "rerank" in sample else "no", "yes" if "refill_hybrid_no_floor" in sample else "no",
            "yes" if "kw2_hybrid_no_floor" in sample else "no", ",".join(sorted(payload.get("plain", {}))),
            payload.get("generated")]


def main():
    robust = parse_robust()
    ref_main, ref_shares = parse_round4_calibration()
    scidocs_ref = {run["embedding"]: run for run in load(SCIDOCS_JSON)["runs"]}

    # ---------------------------------------------------------------- sections A/B: random and bootstrap calibration samples
    settings = []  # (kind, setting)
    for dataset in COLLECTIONS:
        for emb in ("minilm", "nomic"):
            settings.append(("reference", Setting(dataset, emb)))
        if dataset in MXBAI_MAIN:
            settings.append(("new", NewSetting(dataset, "mxbai", MXBAI_MAIN[dataset], NEW_FILES[(dataset, "pool")])))
        else:
            settings.append(("new", NewSetting(dataset, "mxbai", NEW_FILES[(dataset, "mxbai")])))
            settings.append(("new", NewSetting(dataset, "nomic+prefix", NEW_FILES[(dataset, "nomic+prefix")])))
    share_rows, stat_rows, matched = {}, {}, 0
    for design in ("pool", "bootstrap"):
        share_rows[design], stat_rows[design] = [], []
        for kind, s in settings:
            result = evaluate(s, design)
            for rule_label in ("Hit@10", "Quality-bounded"):
                share, stat = fmt_stats(s.name, design, rule_label, result[rule_label])
                tag = "reference" if kind == "reference" else "NEW"
                if kind == "reference":
                    check(f"{s.name} {design} {rule_label}: shares equal calibration_robustness.md",
                          robust[(s.name, design, rule_label, "share")] == [str(c) for c in share])
                    check(f"{s.name} {design} {rule_label}: loss / FiQA statistics equal calibration_robustness.md",
                          robust[(s.name, design, rule_label, "stat")] == [str(c) for c in stat])
                    matched += 2
                share_rows[design].append([tag, *share])
                stat_rows[design].append([tag, *stat])
    share_head = ["", "Run", "Design", "Rule", *FLOORS]
    stat_head = ["", "Run", "Design", "Rule", "Median eval loss", "5th to 95th percentile", "Mean", "Draws with loss > 0.01",
                 "FiQA rejection median", "FiQA 5th to 95th", "FiQA mean"]

    # ---------------------------------------------------------------- direction tables (round-four calibration.md format)
    dir_rows, dir_extra = [], {}
    spec = []  # (direction label, dataset, calibration split, evaluation split, n, embedding label, path)
    for dataset, cal_split, eval_split, n in (("scifact", "train", "test", 300), ("nfcorpus", "dev", "test", 323),
                                              ("scifact", "test", "train", 809), ("nfcorpus", "train", "dev", 324)):
        kind = "" if eval_split == "test" else eval_split
        for emb in ("nomic", "minilm", "mxbai"):
            if emb == "mxbai":
                path = MXBAI_MAIN[dataset] if kind == "" else NEW_FILES[(dataset, "pool")]
            else:
                path = history_path(dataset, emb, kind)
            spec.append((f"{dataset} {cal_split} → {eval_split}", dataset, cal_split, eval_split, n, emb, path))
    for direction, dataset, cal_split, eval_split, n, emb, path in spec:
        cells, extra = direction_row(path, cal_split, eval_split, n, "chunk")
        key = (direction, emb)
        new_row = emb == "mxbai" and eval_split != "test"
        if not new_row:
            check(f"{direction} / {emb}: row equals round-four calibration.md", ref_main[key][2:] == cells)
            for rule in ("old", "new"):
                check(f"{direction} / {emb} {rule}: bootstrap selection shares equal round-four calibration.md",
                      ref_shares[(direction, emb, rule)] == extra["shares"][rule])
        else:
            check(f"{direction} / {emb}: calibration.md has no such row (gap fill)", key not in ref_main)
        o = extra["old"]
        op = extra["old_point"]
        old_cells = [f"{op[0]:+.6f} [{op[1]:+.6f}, {op[2]:+.6f}]", f"{extra['hits'][0]} → {extra['hits'][o]}",
                     f"{extra['empty'][0]} → {extra['empty'][o]}",
                     f"{extra['fiqa'][CONFIGS[0]]} / {extra['fiqa']['floor_0.50']} / {extra['fiqa'][CONFIGS[o]]}"]
        dir_rows.append(["NEW" if new_row else "reference", direction, emb, *cells, *old_cells])
        dir_extra[(direction, emb)] = extra
    dir_head = ["", "Calibration → evaluation", "Embedding", "Eval n", "Old f*", "New f*", "Eval nDCG@10", "Δ [95% CI]",
                "Eval Hit@10 count", "Eval empty count", "FiQA empty at new f*", "Calibration Δ", "Calibration newly empty", "Old eval Δ",
                "Old-f* Δ [95% CI]", "Old-f* Hit@10 (none → old f*)", "Old-f* empty lists (none → old f*)",
                "FiQA empty: none / 0.50 / old f*"]
    boot_rows = [["NEW" if r[0] == "NEW" else "reference", d, e, rule, *dir_extra[(d, e)]["shares"][rule]]
                 for r in dir_rows for d, e in [(r[1], r[2])] for rule in ("old", "new")]

    # ---------------------------------------------------------------- SciDocs: 100 calibration -> 900 evaluation (exp_scidocs.py)
    sd_paths = {"minilm": round4_path("scidocs", "minilm"), "nomic": round4_path("scidocs", "nomic"),
                "mxbai": NEW_FILES[("scidocs", "mxbai")], "nomic+prefix": NEW_FILES[("scidocs", "nomic+prefix")]}
    sd_rows, sd_extra = [], {}
    json_key = {"minilm": "all-minilm:latest", "nomic": "nomic-embed-text:latest"}
    for emb, path in sd_paths.items():
        cells, extra = direction_row(path, "test", "test", 900, "draws")
        sd_extra[emb] = extra
        if emb in json_key:
            ref = scidocs_ref[json_key[emb]]
            for rule_key, tag in (("hit98", "old"), ("quality_bounded", "new")):
                config = ref["selected"][rule_key]
                column = CONFIGS.index(config)
                point = ref["operating_points"][config]
                idx = extra["old" if tag == "old" else "new"]
                check(f"scidocs / {emb} {rule_key}: selected floor equals scidocs_analysis.json", CONFIGS[idx] == config)
                check(f"scidocs / {emb} {rule_key}: eval hits / empty / newly empty equal scidocs_analysis.json",
                      (extra["hits"][column], extra["empty"][column], extra["newly_empty"][column]) ==
                      (point["evaluation_hits"], point["evaluation_empty"], point["evaluation_newly_empty"]))
                check(f"scidocs / {emb} {rule_key}: calibration hits / empty / newly empty / Δ equal scidocs_analysis.json",
                      (extra["cal_hits"][column], extra["cal_empty"][column], extra["cal_new_empty"][column]) ==
                      (point["calibration_hits"], point["calibration_empty"], point["calibration_newly_empty"])
                      and abs(extra["cal_delta"][column] - point["calibration_ndcg_delta"]) < 1e-12)
                if tag == "new":
                    d = point["evaluation_ndcg_delta"]
                    check(f"scidocs / {emb} bounded: nDCG mean and 95% interval equal scidocs_analysis.json",
                          abs(extra["mean"][column] - point["evaluation_ndcg"]) < 1e-12 and np.allclose(
                              extra["delta"], [d["mean"], *d["ci95"]], rtol=0, atol=1e-12))
            check(f"scidocs / {emb}: FiQA empty counts at every floor equal scidocs_analysis.json",
                  all(extra["fiqa"][c] == ref["extra"]["fiqa_rejected"][c] for c in CONFIGS))
            for rule, key in (("old", "hit98"), ("new", "quality_bounded")):
                check(f"scidocs / {emb} {rule}: selection shares equal scidocs_analysis.json", extra["shares"][rule] == ref["extra"]["shares"][key])
        sd_rows.append(["reference" if emb in json_key else "NEW", emb, *cells,
                        f"{extra['fiqa']['floor_0.50']}/300 ({extra['fiqa']['floor_0.50'] / 300:.2%})",
                        f"{extra['fiqa'][CONFIGS[extra['old']]]}/300 ({extra['fiqa'][CONFIGS[extra['old']]] / 300:.2%})",
                        f"{extra['fiqa'][CONFIGS[0]]}/300 ({extra['fiqa'][CONFIGS[0]] / 300:.2%})"])
    sd_head = ["", "Embedding", "Eval n", "Old f* (Hit@10 rule)", "New f* (quality-bounded)", "Eval nDCG@10 (no floor → new f*)",
               "Δ [95% CI]", "Eval Hit@10 count", "Eval empty count", "FiQA empty at new f*", "Calibration Δ", "Calibration newly empty",
               "Old eval Δ", "FiQA empty at default 0.50", "FiQA empty at old f*", "FiQA empty at no floor"]

    # ---------------------------------------------------------------- sweep meta and mxbai-specific caveats
    meta_paths = [MXBAI_MAIN["scifact"], NEW_FILES[("scifact", "pool")], MXBAI_MAIN["nfcorpus"], NEW_FILES[("nfcorpus", "pool")],
                  sd_paths["mxbai"], sd_paths["nomic"], sd_paths["nomic+prefix"], sd_paths["minilm"],
                  history_path("scifact", "nomic", "train"), history_path("scifact", "nomic")]
    meta = [sweep_meta(p) for p in meta_paths]
    meta_head = ["File", "Embedding", "Dataset / split", "Evaluation queries", "Calibration split (queries)", "Saved calibrated floor",
                 "keyword_min_terms", "nomic_prefixes", "`rerank` list", "refill lists", "kw2 lists", "plain baselines saved", "Generated"]

    notes = []
    # (1) the pool sweeps for mxbai were rerun with different code: compare their 100 calibration queries with the older mxbai test sweep
    for dataset in ("scifact",):
        old = load(MXBAI_MAIN[dataset])["rows"]["test"]
        calib = load(NEW_FILES[(dataset, "pool")])["rows"]["calib"]
        shared = [q for q in calib if q in old]
        same = {c: sum(calib[q][c] == old[q][c] for q in shared) for c in ("hybrid_no_floor", "floor_0.60", "floor_0.70")}
        notes.append(f"The 100 calibration queries of the SciFact train mxbai sweep ({len(shared)} found among the 300 test queries of the "
                     f"older mxbai test sweep) have identical lists in both sweeps for " +
                     ", ".join(f"{c}: {v}/{len(shared)}" for c, v in same.items()) +
                     "; the two sweeps come from different code versions (the train/dev pool sweeps are round-four-refill reruns).")
    nf_old = load(MXBAI_MAIN["nfcorpus"])["rows"]
    nf_new = load(NEW_FILES[("nfcorpus", "pool")])["rows"]
    notes.append(f"NFCorpus: the dev mxbai sweep has {len(set(nf_new['calib']) & set(nf_old['calib']))} calibration queries in common with the "
                 f"older mxbai test sweep (its calibration queries come from `train`, the older one's from `dev`), so no list-by-list comparison "
                 f"between the two files is possible; the dev sweep's saved calibrated floor is reproduced by the Hit@10 rule (see checks).")
    nomic_old = load(round4_path("scidocs", "nomic"))["rows"]
    nomic_r5 = RESULTS / "round5" / "sweep-scidocs-nomic-embed-text-latest-round4-refill.json"
    if nomic_r5.exists():
        r5 = load(nomic_r5)["rows"]
        same = sum(r5["test"][q]["hybrid_no_floor"] == nomic_old["test"][q]["hybrid_no_floor"] for q in nomic_old["test"])
        notes.append(f"Round-five nomic SciDocs sweep (`{rel(nomic_r5)}`, with negatives) against the round-four nomic SciDocs sweep: "
                     f"`hybrid_no_floor` lists identical for {same}/{len(nomic_old['test'])} evaluation queries.")
    ids = {name: set(load(p)["rows"]["offtopic"]) for name, p in (("mxbai SciDocs", sd_paths["mxbai"]), ("nomic+prefix SciDocs", sd_paths["nomic+prefix"]),
                                                              ("nomic SciDocs", sd_paths["nomic"]))}
    calib_ids = {name: set(load(p)["rows"]["calib"]) for name, p in sd_paths.items()}
    check("SciDocs calibration query IDs identical across the four embeddings", len({frozenset(v) for v in calib_ids.values()}) == 1)
    check("SciDocs FiQA query IDs identical across mxbai, nomic+prefix and nomic", len({frozenset(v) for v in ids.values()}) == 1)

    head = header(SCRIPT, sorted({p for _, s in settings for p in s.inputs} | {rel(p) for p in meta_paths}) +
                  [rel(ROUND4_MD), rel(ROBUST_MD), rel(SCIDOCS_JSON), "data/benchmarks/<dataset>/qrels/*.tsv"],
                  "Gap fills: mxbai and nomic-with-prefix next to the nomic / minilm reference rows")
    intro = (
        "Rows marked `reference` are recomputed here from the existing nomic / minilm sweeps with the same code, seeds and rules as the "
        "round-four / round-five outputs and are asserted equal to them (see Reproduction checks); rows marked `NEW` are the gap fills. "
        f"Seed {SEED}. Floor rules (round four): **Hit@10 rule** (`old`) = highest floor retaining at least 98% of the no-floor hybrid's "
        "calibration Hit@10; **quality-bounded rule** (`new`) = also at most 0.01 calibration nDCG@10 loss and at most two newly empty "
        f"answerable lists. Sections A and B use {DRAWS:,} random or bootstrap calibration samples of {SIZE} queries "
        "(`calibration_robustness.py`); section C is round four's direction table (10,000 paired resamples, calibration bootstrap of 5,000); "
        "section D is round four's SciDocs calibration table (`exp_scidocs.py`: 100 calibration queries, 900 evaluation queries). "
        "Pools: SciFact 809 train queries (evaluated on the fixed 300 test queries), NFCorpus 324 dev queries (evaluated on the fixed 323 "
        "test queries), SciDocs 1,000 test queries (each draw evaluates on the other 900).")
    parts = [head, intro,
             "## A. Random calibration samples of 100 distinct queries from the pool",
             "Share of draws choosing each floor:", table(share_head, share_rows["pool"]),
             "Evaluation nDCG@10 loss (no floor minus chosen floor) and FiQA rejection (empty-list share of the 300 FiQA queries):",
             table(stat_head, stat_rows["pool"]),
             "## B. Bootstrap of the saved 100 calibration queries (round-four selection stability)",
             table(share_head, share_rows["bootstrap"]), table(stat_head, stat_rows["bootstrap"]),
             "## C. Calibration → evaluation rows (round-four `calibration.md` format)",
             "`scifact train → test` and `nfcorpus dev → test` use the main test sweep's 100 calibration queries (mxbai: the older plain test "
             "sweeps); `scifact test → train` and `nfcorpus train → dev` use the new train / dev pool sweeps (their `calib` group and 809 / 324 "
             "evaluation queries).",
             table(dir_head, dir_rows), "Calibration bootstrap selection shares for the rows above:",
             table(["", "Calibration → evaluation", "Embedding", "Rule", *FLOORS], boot_rows),
             "## D. SciDocs: 100 calibration queries → 900 evaluation queries (round-four `exp_scidocs.py` calibration table)",
             table(sd_head, sd_rows),
             "Selection shares (5,000 calibration bootstraps), SciDocs:",
             table(["", "Embedding", "Rule", *FLOORS], [["reference" if e in json_key else "NEW", e, rule, *sd_extra[e]["shares"][rule]]
                                                       for e in sd_paths for rule in ("old", "new")]),
             "## Sweep metadata and mxbai-specific caveats",
             table(meta_head, meta), "\n".join(f"- {n}" for n in notes)]
    sample_keys = sorted(load(sd_paths["mxbai"])["rows"]["test"][next(iter(load(sd_paths["mxbai"])["rows"]["test"]))])
    parts.append(
        "- Missing configs: the `rerank` column above shows which sweeps carry a `rerank` list. The round-five mxbai sweeps and the nomic-prefix "
        "SciDocs sweep have none (they were run without the cross-encoder rerank), unlike the older mxbai test sweeps; none of the quantities "
        "here use it (they read `hybrid_no_floor` and `floor_*` lists only). "
        f"Lists saved in the mxbai SciDocs sweep: {', '.join(sample_keys)}.")
    parts.append(
        "- Config names: the mxbai files carry unsuffixed `floor_*` lists and no `kw2_*` lists (`keyword_min_terms` as in the table above). The "
        "nomic / minilm SciFact / NFCorpus reference sweeps are the `plain-kw2` files, which carry both unsuffixed `floor_*` and `kw2_*` lists; "
        "`calibration.py` and `calibration_robustness.py` read the unsuffixed `floor_*` lists of those files, as this script does, and this "
        "script reproduces their outputs exactly with that choice (reproduction checks). Note the `keyword_min_terms` column: the kw2 files "
        "record a different value there than the mxbai files.")
    parts.append("- File naming: round-four SciDocs sweeps carry `-plain-` in the name (raw text, no task prefix); the round-five mxbai SciDocs sweep "
                 "is named `...-mxbai-embed-large-latest-plain-round4-refill.json`, the prefix variant `...-nomic-embed-text-latest-plain-prefix-...`.")
    parts.append("## Reproduction checks\n\n" + f"{sum(ok for _, ok in CHECKS)} of {len(CHECKS)} checks passed "
                 f"({matched} reference-row statistic rows compared with calibration_robustness.md in sections A and B).\n\n" +
                 "\n".join(f"- {'PASS' if ok else 'FAIL'}: {what}" for what, ok in CHECKS))
    OUT.mkdir(exist_ok=True)
    (OUT / "gapfill.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT / "gapfill.md", f"checks {sum(ok for _, ok in CHECKS)}/{len(CHECKS)}")


if __name__ == "__main__":
    main()
