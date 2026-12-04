"""LLM context-sufficiency gate (default qwen2.5:7b, nomic round-five sweeps), analysed like classifier.py / cross_encoder_gate.py.

Run from the repo root: python paper/analysis/round5/sufficiency_gate.py [--collections scifact,nfcorpus,scidocs] [--allow-partial]
    [--model qwen2.5:7b] [--results-dir paper/results/round5] [--out-dir paper/analysis/round5/out]
Reads the saved scores `<results-dir>/sufficiency-<dataset>-<model tag>.jsonl` (written by `evaluation/sufficiency.py`) and the
nomic sweeps; a collection is analysed only when its `.done.json` sidecar exists, otherwise it is reported as skipped.
Output: `<out-dir>/sufficiency_gate.md` for the default model, `<out-dir>/sufficiency_gate-<model tag>.md` for any other.
`--allow-partial` analyses whatever lines exist (testing only; writes a `.PARTIAL.md` file instead of the final one).
No model is called.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from common5 import COLLECTIONS, OUT, RESAMPLES, SEED, header, rel, table
from lib5 import R5, Run5, auroc, calibrate_score, draws, neg_label, scorer_sections

SCRIPT = "sufficiency_gate.py"
EMBEDDER = "nomic"
DEFAULT_MODEL = "qwen2.5:7b"
CLIP = 1e-12
NEAR_TOPIC = "near_topic"


def model_tag(model):
    """File-name tag of a chat model, as `evaluation.research.slug` (qwen2.5:7b -> qwen2.5-7b)."""
    return re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-")


def jsonl_path(dataset, model=DEFAULT_MODEL, results_dir=R5):
    return Path(results_dir) / f"sufficiency-{dataset}-{model_tag(model)}.jsonl"


def done_path(dataset, model=DEFAULT_MODEL, results_dir=R5):
    return Path(results_dir) / f"sufficiency-{dataset}-{model_tag(model)}.done.json"


def output_name(model=DEFAULT_MODEL, partial=False):
    """`sufficiency_gate.md` for the default model, `sufficiency_gate-<tag>.md` otherwise (`.PARTIAL.md` when partial)."""
    stem = "sufficiency_gate" + ("" if model == DEFAULT_MODEL else f"-{model_tag(model)}")
    return f"{stem}.PARTIAL.md" if partial else f"{stem}.md"


def read_records(path):
    """Records of one jsonl file (a torn last line from an interrupted write is ignored)."""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return records


def logodds(p):
    """log(p / (1 - p)) with p clipped to [1e-12, 1 - 1e-12]; no documents or no yes/no token (p None) -> -inf (rejected)."""
    if p is None:
        return -np.inf
    p = min(max(float(p), CLIP), 1 - CLIP)
    return float(np.log(p / (1 - p)))


def restrict_group(group, mask):
    """Keep only the masked queries of a `gates_symmetric.Group` (partial-file testing only)."""
    n = group.n
    for key, value in list(vars(group).items()):
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n:
            setattr(group, key, value[mask])
    group.n = int(mask.sum())


def rank_average_auroc(ms_pos, ms_neg, s_pos, s_neg):
    """AUROC of the mean of the two scores' pooled ranks (ranks over positives + negatives, ties averaged)."""
    n = len(ms_pos)
    ranks = (rankdata(np.concatenate((ms_pos, ms_neg))) + rankdata(np.concatenate((s_pos, s_neg)))) / 2
    return auroc(ranks[:n], ranks[n:])


class Analysis:
    """One collection: the nomic sweep run plus the sufficiency scores aligned to its query groups."""

    def __init__(self, dataset, records, partial):
        self.dataset, self.records, self.partial = dataset, records, partial
        self.run = Run5(dataset, EMBEDDER)
        run = self.run
        self.by_group = {}
        for rec in records:
            self.by_group.setdefault(rec["group"], {})[rec["id"]] = rec
        self.missing = {}
        wanted = {"test": list(run.rows["test"]), "calib": list(run.rows["calib"]),
                  **{k: list(run.rows[k]) for k in run.neg_keys if k != "offtopic"}, "offtopic": list(run.rows["offtopic"]),
                  NEAR_TOPIC: list(run.rows["test"])}
        for group, ids in wanted.items():
            have = self.by_group.get(group, {})
            self.missing[group] = sum(i not in have for i in ids)
        self.complete = not any(self.missing.values())
        self.ids = {}  # present ids per group, in sweep order
        for group, ids in wanted.items():
            self.ids[group] = [i for i in ids if i in self.by_group.get(group, {})]
        if partial:
            self._restrict()
        self.scores = {g: np.array([logodds(self.by_group[g][i]["p_yes"]) for i in ids], float) for g, ids in self.ids.items()}

    def _restrict(self):
        """Partial mode: shrink every group of the run to the queries that have a score (groups without any are dropped)."""
        run = self.run
        for group, obj in (("test", run.test), ("calib", run.calib)):
            restrict_group(obj, np.array([q in self.by_group.get(group, {}) for q in run.rows[group]], bool))
        keep = []
        for key in run.neg_keys:
            ids = self.ids[key]
            if not ids:
                continue
            keep.append(key)
            if key != "offtopic":
                restrict_group(run.negs[key], np.array([q in self.by_group[key] for q in run.rows[key]], bool))
        restrict_group(run.fiqa, np.array([q in self.by_group["offtopic"] for q in run.rows["offtopic"]], bool))
        run.neg_keys = keep
        run.negs = {k: run.negs[k] for k in keep}
        run.labels = [neg_label(k) for k in keep]
        run.test_idx = draws(run.test.n)
        run.fiqa_idx = draws(run.fiqa.n)
        run.neg_idx = {k: (run.fiqa_idx if k == "offtopic" else draws(g.n)) for k, g in run.negs.items()}

    def scorer(self):
        near = self.scores[NEAR_TOPIC]
        return {"test": self.scores["test"], "calib": self.scores["calib"], "negs": {k: self.scores[k] for k in self.run.neg_keys},
                "near": near if len(near) else None}

    def near_aligned(self):
        """Boolean mask over the (possibly restricted) test queries that also have a near-topic score."""
        test_ids = self.ids["test"]
        present = set(self.ids[NEAR_TOPIC])
        return np.array([q in present for q in test_ids], bool)


def latency_rows(analyses):
    rows = []
    for a in analyses:
        by = {}
        for rec in a.records:
            by.setdefault(rec["group"], []).append(rec)
        allrec = [r for g in by.values() for r in g]
        for label, recs in [*by.items(), ("all groups", allrec)]:
            called = [r["latency_ms"] for r in recs if r.get("n_docs")]
            empty = len(recs) - len(called)
            if not called:
                rows.append([a.dataset, label, len(recs), 0, empty, "n/a", "n/a", "n/a"])
                continue
            rows.append([a.dataset, label, len(recs), len(called), empty, f"{np.mean(called) / 1000:.2f}", f"{np.median(called) / 1000:.2f}",
                         f"{np.sum(called) / 60000:.1f}"])
    total = [r["latency_ms"] for a in analyses for r in a.records if r.get("n_docs")]
    return rows, total


def diagnostic_rows(analyses):
    rows = []
    for a in analyses:
        by = {}
        for rec in a.records:
            by.setdefault(rec["group"], []).append(rec)
        for group, recs in by.items():
            p = np.array([r["p_yes"] for r in recs if r["p_yes"] is not None], float)
            score = np.array([logodds(r["p_yes"]) for r in recs if r["p_yes"] is not None], float)
            sources = {}
            for r in recs:
                sources[r["source"]] = sources.get(r["source"], 0) + 1
            if len(p) == 0:
                rows.append([a.dataset, group, len(recs), 0, "n/a", "n/a", "n/a", "n/a", "n/a", "n/a", sources])
                continue
            clipped = int(((p < CLIP) | (p > 1 - CLIP)).sum())
            rows.append([a.dataset, group, len(recs), len(p), f"{np.median(p):.3g}", f"{(p >= 0.5).mean():.1%}",
                         f"{(p >= 0.99).mean():.1%}", f"{(p <= 0.01).mean():.1%}", clipped,
                         f"{len(np.unique(score))}/{len(score)}", ", ".join(f"{k}: {v}" for k, v in sorted(sources.items()))])
    return rows


def complement_rows(analyses):
    """Section D: test vs near_topic and vs every neg_near_* group, max-sim / sufficiency / rank average."""
    rows = []
    for a in analyses:
        run, s = a.run, a.scorer()
        if s["near"] is not None:
            mask = a.near_aligned()
            near_ms = run.test.near_m[mask]
            pos_ms, pos_s = run.test.m[mask], s["test"][mask]
            rows.append([a.dataset, "Near-topic (relevant documents removed)", int(mask.sum()),
                         f"{auroc(pos_ms, near_ms):.3f}", f"{auroc(pos_s, s['near']):.3f}",
                         f"{rank_average_auroc(pos_ms, near_ms, pos_s, s['near']):.3f}"])
        else:
            rows.append([a.dataset, "Near-topic (relevant documents removed)", 0, "n/a", "n/a", "n/a"])
        for key, lab in zip(run.neg_keys, run.labels):
            if not key.startswith("neg_near_"):
                continue
            ms_neg, s_neg = run.negs[key].m, s["negs"][key]
            rows.append([a.dataset, lab, len(s_neg), f"{auroc(run.test.m, ms_neg):.3f}", f"{auroc(s['test'], s_neg):.3f}",
                         f"{rank_average_auroc(run.test.m, ms_neg, s['test'], s_neg):.3f}"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--collections", default=",".join(COLLECTIONS))
    parser.add_argument("--allow-partial", action="store_true",
                        help="analyse incomplete jsonl files (testing only); writes sufficiency_gate.PARTIAL.md")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Sufficiency chat model whose saved scores are analysed")
    parser.add_argument("--results-dir", default=str(R5), help="Folder holding the sufficiency-<dataset>-<model tag>.jsonl files")
    parser.add_argument("--out-dir", default=str(OUT), help="Folder for the markdown output")
    args = parser.parse_args()
    model, results_dir, out_dir = args.model, Path(args.results_dir), Path(args.out_dir)
    analyses, skipped, inputs = [], [], []
    for dataset in args.collections.split(","):
        path, done = jsonl_path(dataset, model, results_dir), done_path(dataset, model, results_dir)
        if not path.exists():
            skipped.append(f"SKIP {dataset}: {rel(path)} not found")
            continue
        if not done.exists() and not args.allow_partial:
            skipped.append(f"SKIP {dataset}: {rel(path)} incomplete (no {rel(done)})")
            continue
        analysis = Analysis(dataset, read_records(path), args.allow_partial)
        if not analysis.complete and not args.allow_partial:
            skipped.append(f"SKIP {dataset}: {rel(path)} incomplete (missing queries per group: "
                           f"{ {g: n for g, n in analysis.missing.items() if n} })")
            continue
        analyses.append(analysis)
        inputs += [rel(path), rel(done) + (" (present)" if done.exists() else " (absent: partial run)"), rel(analysis.run.path)]
    for note in skipped:
        print(note, file=sys.stderr)
    partial = args.allow_partial and any(not a.complete or not done_path(a.dataset, model, results_dir).exists() for a in analyses)
    title = f"LLM context-sufficiency gate ({model}, nomic)" + (" [PARTIAL: testing only]" if partial else "")
    parts = [header(SCRIPT, [*inputs, "data/benchmarks/<dataset>/qrels/*.tsv"], title)]
    if partial:
        parts.append("**PARTIAL.** Run with `--allow-partial` on incomplete score files (no `.done.json`): every group is restricted to the "
                     "queries scored so far, groups with no scored query are dropped, and calibration/evaluation numbers must not be "
                     "reported. Rows scored per group: " + "; ".join(
                         f"{a.dataset}: " + ", ".join(f"{g} {len(ids)}/{len(ids) + a.missing[g]}" for g, ids in a.ids.items())
                         for a in analyses) + ".")
    parts.append(
        f"**Score.** For every query an LLM (`{model}` through Ollama, temperature 0, seed 0, one generated token, 120 words per "
        "document, produced by `evaluation/sufficiency.py`) was shown the **top-5 documents only** of the saved `refill_hybrid_no_floor` "
        "list (the other gates in this directory see the top-10 or the whole list) and asked whether they contain enough information to "
        "answer the question or to support or refute the claim. The saved `p_yes` = P(yes)/(P(yes)+P(no)) from the first-token "
        f"log-probabilities saturates near 0 and 1, so the **score is the log-odds** log(p/(1−p)) with p clipped to [{CLIP:g}, 1−{CLIP:g}]. "
        "A query whose list is empty (no model call, `p_yes` null) or whose first token was neither yes nor no scores −inf and is always "
        "rejected. Ties (from clipping or equal log-probabilities) count half in the AUROC. **Near-topic.** The saved `near_topic` group: "
        "the answerable test queries again with their judged documents removed from the ranking and the top five of the remainder shown "
        "to the model (fewer than five, or none, when the list runs out); the max-similarity reference is the sweep's own "
        "leave-relevant-out signal. **Threshold.** The 98% Hit@10 rule on the 100 calibration queries (ungated chunk RRF hits as "
        "reference): the highest calibration log-odds such that calibration queries at or above it keep 98% of those hits; no training, "
        "so no cross-fitting. **Gate.** Return the ungated chunk RRF list when the score reaches the threshold, else an empty list "
        f"(the max-similarity convention; the LLM only decides the gate). Bootstrap intervals: {RESAMPLES:,} paired query resamples, "
        f"seed {SEED}. Matched retention (section C) is descriptive.")
    if skipped:
        parts.append("\n".join(skipped))
    if not analyses:
        parts.append("No collection with a complete score file; nothing to analyse.")
    else:
        lat, total = latency_rows(analyses)
        parts.append("## Latency (Ollama call per query, from the saved `latency_ms`)")
        parts.append("Queries with no documents (no model call) are counted under 'No call'; mean and median are over queries with a call, "
                     "in seconds per query, total in minutes. The first query of each file includes model loading.")
        parts.append(table(["Collection", "Group", "Queries", "Model calls", "No call", "Mean s/query", "Median s/query", "Total min"], lat))
        if total:
            parts.append(f"All groups, all collections: {len(total)} model calls, mean {np.mean(total) / 1000:.2f} s, median "
                         f"{np.median(total) / 1000:.2f} s, total {np.sum(total) / 3.6e6:.2f} h.")
        parts.append("## Score diagnostics (saturation and ties)")
        parts.append("`p_yes` summaries per group over queries with a score; 'Clipped' = p outside [1e-12, 1−1e-12] before clipping; "
                     "'Distinct' = distinct log-odds values / scored queries.")
        parts.append(table(["Collection", "Group", "Queries", "Scored", "Median p_yes", "p ≥ 0.5", "p ≥ 0.99", "p ≤ 0.01", "Clipped",
                            "Distinct", "Sources"], diagnostic_rows(analyses)))
        runs = [a.run for a in analyses]
        scorers = {a.run.name: a.scorer() for a in analyses}
        thresholds = {}
        for a in analyses:
            thresholds[a.run.name] = calibrate_score(scorers[a.run.name]["calib"], a.run.calib.rrf_hit)
            print(a.run.name, "threshold", thresholds[a.run.name])
        parts += scorer_sections(runs, scorers, "sufficiency (log-odds)", thresholds)
        parts.append("## D. Complement check: max similarity, sufficiency and their rank average")
        parts.append("AUROC of the answerable evaluation queries (positive) against the hardest negatives. 'Rank average' = the mean of the two "
                     "scores' ranks pooled over positives and negatives of the comparison (ties averaged), then AUROC; no fitting, no threshold. "
                     "Near-topic uses the same queries on both sides (with and without their judged documents).")
        parts.append(table(["Collection", "Negative group", "Negatives", "AUROC max dense similarity", "AUROC sufficiency",
                            "AUROC rank average"], complement_rows(analyses)))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / output_name(model, args.allow_partial)
    out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
