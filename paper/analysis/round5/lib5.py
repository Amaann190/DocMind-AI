"""Round-five helpers shared by negatives.py, classifier.py, cross_encoder_gate.py and conformal_floor.py.

Loads the round-five sweeps (`paper/results/round5/sweep-<dataset>-<embedder model>-latest-round4-refill.json`) into the
`gates_symmetric.Group` structures and provides gates (DocMind floor, max-similarity, any confidence score), their
operating points and summaries. Reads saved results only. Missing sweeps are skipped, so every script reruns unchanged
once the nomic sweeps appear.
"""

import argparse
import sys

import numpy as np
from scipy.stats import rankdata

from calibration_robustness import choose as choose_floors, metrics as list_metrics
from common5 import (
    table,
    COLLECTIONS, CUTOFF, EMBEDDERS, GRID, RESULTS, calibration_qrel_split, ci, draws, load, matched_threshold, pct,
    qrels, rel,
)
from evaluation import stats as wilson_stats
from gates_symmetric import (
    Group, calibrate_doc_grid, calibrate_ms, doc_point, eff, label, ms_point, qualifies,
)

R5 = RESULTS / "round5"
NEG_LABELS = {"offtopic": "FiQA", "neg_quora": "Quora", "neg_squad": "SQuAD"}


def round5_path(dataset, embedder):
    return R5 / f"sweep-{dataset}-{EMBEDDERS[embedder]}-latest-round4-refill.json"


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--embedders", default="minilm,nomic",
                        help="comma-separated embedders to analyse (default: minilm,nomic); missing sweeps are skipped")
    parser.add_argument("--collections", default=",".join(COLLECTIONS))
    return parser.parse_args()


def neg_label(key):
    if key in NEG_LABELS:
        return NEG_LABELS[key]
    return "Near-domain (" + key.removeprefix("neg_near_") + " queries)"


class Run5:
    """One collection x embedder: test, calibration and every negative group of the round-five sweep."""

    def __init__(self, dataset, embedder, test_subset=None):
        self.dataset, self.embedder = dataset, embedder
        self.name = f"{dataset} / {embedder}"
        self.path = round5_path(dataset, embedder)
        payload = load(self.path)
        self.payload = payload
        rows = payload["rows"]
        if test_subset is not None:  # restrict the evaluation queries (used only if a score is too slow to compute for all)
            keep = set(test_subset)
            rows["test"] = {q: rows["test"][q] for q in rows["test"] if q in keep}
            self.name += f" (evaluation sample of {len(rows['test'])})"
        self.rows = rows
        self.test = Group(rows["test"], qrels(dataset, "test"))
        self.calib = Group(rows["calib"], qrels(dataset, calibration_qrel_split(payload)))
        self.fiqa = Group(rows["offtopic"])
        self.neg_keys = ["offtopic"] + [k for k in rows if k.startswith("neg_")]
        self.negs = {k: (self.fiqa if k == "offtopic" else Group(rows[k])) for k in self.neg_keys}
        self.fiqa_train = Group(rows["fiqa_train"])
        self.test_idx, self.fiqa_idx = draws(self.test.n), draws(self.fiqa.n)
        self.saved_floor = payload["summary"]["calibrated_floor"]
        self.neg_idx = {k: (self.fiqa_idx if k == "offtopic" else draws(g.n)) for k, g in self.negs.items()}
        self.labels = [neg_label(k) for k in self.neg_keys]
        # Round-four selection rules on the 100 calibration queries (indices into FLOORS, 0 = no floor).
        hit, bounded = choose_floors(*list_metrics(rows["calib"], self.calib_grades), np.arange(self.calib.n))
        self.hit_floor = None if int(hit) == 0 else GRID[int(hit) - 1]
        self.bounded_floor = None if int(bounded) == 0 else GRID[int(bounded) - 1]
        assert self.hit_floor == self.saved_floor == calibrate_doc_grid(self)[0], (self.name, self.hit_floor, self.saved_floor)

    @property
    def calib_grades(self):
        return qrels(self.dataset, calibration_qrel_split(self.payload))


def load_runs(args, embedders=None, subsets=None):
    """Runs for the requested embedders and collections; missing sweep files are skipped with a note."""
    runs, skipped = [], []
    for embedder in (embedders or args.embedders.split(",")):
        for dataset in args.collections.split(","):
            if not round5_path(dataset, embedder).exists():
                skipped.append(f"{dataset} / {embedder}: {rel(round5_path(dataset, embedder))} not found, skipped")
                continue
            runs.append(Run5(dataset, embedder, (subsets or {}).get(dataset)))
    for note in skipped:
        print("SKIP", note, file=sys.stderr)
    return runs, skipped


# ----------------------------------------------------------------------------- gate objects

def docmind_gate(run, f, name):
    """DocMind floor gate at floor f (None = no floor, cutoff 0.3 only). Emptiness is exact; lists are the saved grid lists."""
    point = doc_point(run, f)
    return {"name": name, "param": label(f), "keep": point["ne"], "nd": point["nd"],
            "rej": {k: ~(g.kw | (g.m >= eff(f))) for k, g in run.negs.items()}, "near": point["near_rej"]}


def maxsim_gate(run, t, name):
    point = ms_point(run, t)
    return {"name": name, "param": "none" if t is None else f"{t:.4f}", "keep": point["ne"], "nd": point["nd"],
            "rej": {k: (np.zeros(g.n, bool) if t is None else g.m < t) for k, g in run.negs.items()}, "near": point["near_rej"]}


def score_gate(run, t, name, scorer):
    """Gate that returns the ungated chunk RRF list when the confidence score reaches t (the max-sim convention)."""
    keep = np.ones(run.test.n, bool) if t is None else scorer["test"] >= t
    rej = {k: (np.zeros(len(scorer["negs"][k]), bool) if t is None else scorer["negs"][k] < t) for k in run.neg_keys}
    near = scorer.get("near")
    near_rej = None if near is None else (np.zeros(len(near), bool) if t is None else near < t)
    return {"name": name, "param": "none" if t is None else f"{t:.4f}", "keep": keep, "nd": run.test.rrf * keep,
            "rej": rej, "near": near_rej}


def maxsim_scorer(run):
    return {"test": run.test.m, "calib": run.calib.m, "negs": {k: g.m for k, g in run.negs.items()}, "near": run.test.near_m}


# ----------------------------------------------------------------------------- calibration of a continuous score

def calibrate_score(cal_scores, cal_hit):
    """98% Hit@10 rule: highest observed calibration score t such that the calibration queries passing the gate
    (score >= t) still contain at least 98% of the ungated list's hits. Returns (t or None, reference hits, hits)."""
    ref = int(cal_hit.sum())
    finite = np.unique(cal_scores[np.isfinite(cal_scores)])
    for t in finite[::-1]:
        hits = int((cal_hit & (cal_scores >= t)).sum())
        if qualifies(hits, ref):
            return float(t), ref, hits
    return None, ref, ref


def auroc(positive, negative):
    """Rank-sum AUROC, larger = more answerable, ties count half (-inf scores allowed)."""
    positive, negative = np.asarray(positive, float), np.asarray(negative, float)
    n = len(positive)
    ranks = rankdata(np.concatenate((positive, negative)))
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(negative)))


# ----------------------------------------------------------------------------- summaries and formatting

def wilson_cell(k, n):
    lo, hi = wilson_stats.wilson(int(k), int(n))
    return f"{k}/{n} = {k / n:.1%} [{lo:.1%}, {hi:.1%}]"


def summarize(run, gate):
    """Counts, nDCG and paired bootstrap interval for one gate on the evaluation queries."""
    ungated = run.test.rrf
    out = {"kept": int(gate["keep"].sum()), "ndcg": float(gate["nd"].mean()), "ndcg_ungated": float(ungated.mean()),
           "delta": ci(gate["nd"] - ungated, run.test_idx),
           "rej": {k: (int(v.sum()), len(v)) for k, v in gate["rej"].items()}}
    out["near"] = None if gate["near"] is None else (int(gate["near"].sum()), len(gate["near"]))
    return out


def delta_cell(triple):
    mean, lo, hi = triple
    return f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def gate_row_cells(run, summary):
    """Cells: kept, nDCG gated, delta, rejection per negative group, near-topic."""
    cells = [wilson_cell(summary["kept"], run.test.n), f"{summary['ndcg']:.4f}", delta_cell(summary["delta"])]
    cells += [wilson_cell(*summary["rej"][k]) for k in run.neg_keys]
    cells.append("n/a" if summary["near"] is None else wilson_cell(*summary["near"]))
    return cells


def gate_headers(run):
    return ["Answerable kept", "nDCG@10 gated", "nDCG@10 Δ vs ungated RRF [CI]"] + [f"{l} rejected" for l in run.labels] + [
        "Near-topic rejected"]


def overlap_share(run, group_m, test_m=None):
    """Share of a group's max dense similarities above the median of the answerable test queries'."""
    median = float(np.median(run.test.m if test_m is None else test_m))
    return float((group_m > median).mean()), median


def scorer_sections(runs, scorers, name, thresholds):
    """Markdown sections: AUROC per group, held-out calibrated operating point, matched retention.

    ``scorers`` maps run name -> {"test","calib","negs","near"?}; ``thresholds`` maps run name -> (t or None, reference
    hits, calibration hits) from the 98% Hit@10 rule applied to that scorer's calibration scores.
    """
    parts = []
    rows = []
    for run in runs:
        s, ms = scorers[run.name], maxsim_scorer(run)
        for key, lab in zip(run.neg_keys, run.labels):
            rows.append([run.name, lab, len(s["negs"][key]), f"{auroc(s['test'], s['negs'][key]):.3f}",
                         f"{auroc(ms['test'], ms['negs'][key]):.3f}"])
        near = s.get("near")
        rows.append([run.name, "Near-topic (relevant documents removed)", run.test.n,
                     "n/a" if near is None else f"{auroc(s['test'], near):.3f}", f"{auroc(ms['test'], ms['near']):.3f}"])
    parts.append("## A. AUROC: answerable evaluation queries (positive) against each negative group")
    parts.append(table(["Run", "Negative group", "Negatives", f"AUROC {name}", "AUROC max dense similarity"], rows))

    cal_rows, point_blocks = [], []
    for run in runs:
        s = scorers[run.name]
        t, ref, got = thresholds[run.name]
        passing = "all" if t is None else int((s["calib"] >= t).sum())
        cal_rows.append([run.name, "none (gate off)" if t is None else f"{t:.4f}", f"{got} of {ref}", passing, run.calib.n])
        t_ms = calibrate_ms(run, True)[0]
        gates = [score_gate(run, t, f"{name} (calibrated, threshold {'none' if t is None else f'{t:.4f}'})", s),
                 docmind_gate(run, run.hit_floor, f"DocMind f* Hit@10 rule ({label(run.hit_floor)})"),
                 maxsim_gate(run, t_ms, f"Max-sim calibrated, grid ({'none' if t_ms is None else f'{t_ms:.2f}'})")]
        point_blocks.append(f"### {run.name}\n\n" + table(["Gate", *gate_headers(run)],
                            [[g["name"], *gate_row_cells(run, summarize(run, g))] for g in gates]))
    parts.append("## B. Held-out calibrated operating point (threshold from the 100 calibration queries, evaluated on the evaluation queries)")
    parts.append(table(["Run", "Threshold", "Calibration Hit@10 kept (ungated RRF reference)", "Calibration queries passing",
                        "Calibration queries"], cal_rows))
    parts.append("\n\n".join(point_blocks))

    parts.append("## C. Matched retention (descriptive; thresholds of the score gates set on the evaluation queries)")
    parts.append(
        f"The {name} and max-similarity thresholds are the highest observed evaluation-query values retaining at least as many answerable "
        "evaluation queries as DocMind keeps at its calibrated floor f* (Hit@10 rule) and at the default floor 0.50; DocMind rows are the "
        "actual floor lists.")
    for target_name, pick in (("DocMind f* (Hit@10 rule)", lambda r: r.hit_floor), ("DocMind default floor 0.50", lambda r: 0.50)):
        blocks = []
        for run in runs:
            s = scorers[run.name]
            doc = docmind_gate(run, pick(run), f"DocMind floor {label(pick(run))}")
            target = int(doc["keep"].sum())
            t_ms = matched_threshold(run.test.m, target)
            t_s = matched_threshold(s["test"], target)
            gates = [doc, maxsim_gate(run, t_ms, f"Max-sim matched ({t_ms:.4f})"),
                     score_gate(run, t_s, f"{name} matched ({t_s:.4f})", s)]
            blocks.append(f"### {run.name} (retention target {target} of {run.test.n})\n\n" + table(
                ["Gate", *gate_headers(run)], [[g["name"], *gate_row_cells(run, summarize(run, g))] for g in gates]))
        parts.append(f"#### Target: retention of {target_name}")
        parts.append("\n\n".join(blocks))
    return parts


__all__ = [name for name in dir() if not name.startswith("_")]
