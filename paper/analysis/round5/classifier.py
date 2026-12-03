"""Selective-QA style calibrated confidence: logistic regression on retrieval-score features (round-five sweeps).

Run from the repo root: python paper/analysis/round5/classifier.py [--embedders minilm,nomic]
Trains on the 100 calibration queries (positives) and the 300 `fiqa_train` queries (negatives) only; never on evaluation
queries or evaluation negatives.
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common5 import OUT, RESAMPLES, SEED, header, table
from lib5 import auroc, calibrate_score, load_runs, parse_args, rel, scorer_sections

SCRIPT = "classifier.py"
FEATURES = ["dense max", "dense top1 − top2 gap", "dense mean top-10", "dense NQC", "dense WIG", "BM25 max", "BM25 NQC", "BM25 WIG",
            "keyword evidence flag"]
C_GRID = np.logspace(-3, 3, 13)
FOLDS = 5
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def trace_features(trace):
    """Dense/BM25 top-10 trace -> (max, gap, mean, NQC, WIG); NQC and WIG as in round-four `qpp_features`."""
    scores = np.asarray(trace["top_scores"], float)
    mean = float(scores.mean())
    return {"max": float(scores[0]), "gap": float(scores[0] - scores[1]) if len(scores) >= 2 else 0.0, "mean": mean,
            "nqc": float(scores.std() / abs(mean)) if mean else 0.0, "wig": mean - trace["corpus_mean"]}


def features(row):
    dense, bm25 = trace_features(row["scores"]["dense"]), trace_features(row["scores"]["bm25"])
    assert abs(dense["max"] - row["scores"]["max_dense_similarity"]) < 1e-12
    return [dense["max"], dense["gap"], dense["mean"], dense["nqc"], dense["wig"], bm25["max"], bm25["nqc"], bm25["wig"],
            float(bool(row["scores"]["keyword_evidence"]))]


def matrix(rows):
    return np.array([features(r) for r in rows.values()], float)


def model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))  # default penalty is L2


def fit_run(run):
    """Fit on calib (+) and fiqa_train (-); return scorer dict, C, CV numbers, coefficients."""
    x_pos, x_neg = matrix(run.rows["calib"]), matrix(run.rows["fiqa_train"])
    x = np.vstack([x_pos, x_neg])
    y = np.concatenate([np.ones(len(x_pos)), np.zeros(len(x_neg))])
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    cv_loss = [float(-cross_val_score(model(c), x, y, cv=folds, scoring="neg_log_loss").mean()) for c in C_GRID]
    best = int(np.argmin(cv_loss))
    c = float(C_GRID[best])
    oof = cross_val_predict(model(c), x, y, cv=folds, method="decision_function")
    final = model(c).fit(x, y)
    scorer = {"test": final.decision_function(matrix(run.rows["test"])),
              "calib": oof[: len(x_pos)],  # cross-fitted: each calibration query scored by a model that never saw it
              "negs": {k: final.decision_function(matrix(run.rows[k])) for k in run.neg_keys},
              "near": None}
    coefs = final[-1].coef_[0]
    info = {"C": c, "cv_loss": cv_loss[best], "oof_auroc_train": auroc(oof[: len(x_pos)], oof[len(x_pos):]),
            "insample_calib_auroc": auroc(final.decision_function(x_pos), final.decision_function(x_neg)),
            "coefs": coefs, "intercept": float(final[-1].intercept_[0]), "n": len(y)}
    return scorer, info


def main():
    args = parse_args(__doc__)
    runs, skipped = load_runs(args)
    scorers, infos, thresholds = {}, {}, {}
    for run in runs:
        scorers[run.name], infos[run.name] = fit_run(run)
        thresholds[run.name] = calibrate_score(scorers[run.name]["calib"], run.calib.rrf_hit)
        print(run.name, "C", infos[run.name]["C"], "threshold", thresholds[run.name])
    inputs = [rel(r.path) for r in runs] + ["data/benchmarks/<dataset>/qrels/*.tsv"]
    parts = [header(SCRIPT, inputs, "Calibrated retrieval-confidence classifier (selective-QA style)")]
    parts.append(
        "**Model.** Logistic regression (scikit-learn, L2, standardised features) on nine retrieval-score features computed from the saved "
        f"top-10 traces: {', '.join(FEATURES)}. NQC = population std / |mean| of the top-10 scores; WIG = top-10 mean minus the saved "
        "all-chunk corpus mean (as round four's `qpp_features`); the keyword flag is the saved `keyword_evidence` of the real query. "
        "**Training data.** Positives = the run's 100 calibration queries (answerable); negatives = the 300 `fiqa_train` queries (BEIR FiQA "
        "train split, disjoint from the FiQA test queries used elsewhere; the FiQA negatives of the evaluation are therefore in-distribution "
        "for the classifier, while Quora, SQuAD and the near-domain groups are not). No evaluation query, FiQA test query or other negative group "
        f"enters training. C is chosen from 13 values in [1e-3, 1e3] by {FOLDS}-fold stratified CV log-loss on the 400 training queries "
        f"(seed {SEED}). **Score.** The logit (decision function); evaluation scores come from the model refitted on all 400 training queries. "
        f"**Threshold.** The same 98% Hit@10 rule as the max-similarity gate: the highest calibration score such that the calibration queries "
        "scoring at or above it still contain 98% of the ungated chunk RRF list's calibration hits. Calibration scores are "
        f"out-of-fold ({FOLDS}-fold cross-fitting with the chosen C, same folds): each calibration query is scored by a model trained "
        "without it, so the threshold is not fit on in-sample predictions. (C itself was chosen on the same folds; the refitted model "
        "uses 400 rather than 320 queries per fit, so evaluation scores are not exactly on the out-of-fold scale.) "
        "**Gate.** Return the ungated chunk RRF list when score ≥ threshold, else an empty list (the max-similarity convention). "
        f"Bootstrap intervals: {RESAMPLES:,} paired query resamples, seed {SEED}. "
        "**Near-topic.** The saved `near_topic` signals contain only the leave-relevant-out max dense similarity and keyword flag, not the "
        "top-10 traces the other features need, so the classifier cannot score near-topic queries: marked n/a (the max-similarity AUROC "
        "is shown for reference).")
    if skipped:
        parts.append("Skipped (file not found): " + "; ".join(skipped))

    fit_rows = []
    for run in runs:
        i = infos[run.name]
        fit_rows.append([run.name, i["n"], f"{i['C']:.4g}", f"{i['cv_loss']:.4f}", f"{i['oof_auroc_train']:.3f}",
                         f"{i['insample_calib_auroc']:.3f}"])
    parts.append("## Fit")
    parts.append(table(["Run", "Training queries", "C (CV)", "CV log-loss", "Out-of-fold AUROC, calibration (+) vs fiqa_train (−)",
                        "In-sample AUROC (same queries, for contrast)"], fit_rows))
    parts.append("Standardised coefficients of the final model (positive = more answerable; intercept last):")
    parts.append(table(["Run", *FEATURES, "intercept"], [[run.name, *(f"{c:+.2f}" for c in infos[run.name]["coefs"]),
                                                         f"{infos[run.name]['intercept']:+.2f}"] for run in runs]))
    parts += scorer_sections(runs, scorers, "classifier", thresholds)
    OUT.mkdir(exist_ok=True)
    (OUT / "classifier.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT / "classifier.md")


if __name__ == "__main__":
    main()
