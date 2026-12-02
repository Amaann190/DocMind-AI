"""Analyze saved round-four traces. Run from the repo root with python -m paper.analysis.round4.exp_gates."""

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from evaluation import beir
from evaluation.public import ndcg_at_k
from evaluation.research import CUTOFF, FLOORS, K

RESULTS = Path("paper/results")
SEED = 20261125
RESAMPLES = 10_000
PLAIN_BASELINES = ("bm25_plain", "dense_plain", "rrf_plain", "convex", "rerank")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def matched_threshold(scores, target):
    """Highest observed cutoff retaining at least target queries, with ties intact."""
    ordered = sorted(scores, reverse=True)
    return float(ordered[target - 1]) if target else math.nextafter(float(ordered[0]), math.inf)


def calibrated_threshold(scores, hits, reference_hits):
    required = (98 * int(reference_hits) + 99) // 100
    scores_on_hits = scores[hits]
    if required > len(scores_on_hits):
        return None
    return matched_threshold(scores_on_hits if required else scores, required)


def qpp_features(trace):
    scores = np.asarray(trace["top_scores"])
    mean = float(scores.mean())
    return {
        "max": float(scores[0]),
        "gap": float(scores[0] - scores[1]) if len(scores) >= 2 else 0.0,
        "nqc": float(scores.std() / abs(mean)) if mean else 0.0,
        "wig": mean - trace["corpus_mean"],
    }


def auroc(positive, negative):
    """Rank-sum AUROC. Larger scores predict answerability, and ties count half."""
    n = len(positive)
    ranks = rankdata(np.concatenate((positive, negative)))
    return float((ranks[:n].sum() - n * (n + 1) / 2) / (n * len(negative)))


def draws(n):
    return np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n), dtype=np.int32)


def estimate(values, indices):
    values = np.asarray(values, dtype=float)
    ci = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
    return {"mean": float(values.mean()), "ci95": ci.tolist()}


def pair(full, maximum, indices):
    return {
        "docmind": estimate(full, indices),
        "max_similarity": estimate(maximum, indices),
        "max_minus_docmind": estimate(maximum.astype(float) - full, indices),
    }


def relevance_values(rows, qrels, name):
    return np.array([ndcg_at_k(row[name], qrels[qid], K) for qid, row in rows.items()])


def retention(rows, name):
    return np.array([bool(row[name]) for row in rows.values()])


def max_scores(rows):
    return np.array([row["scores"]["max_dense_similarity"] for row in rows.values()])


def compare_run(payload, historical, qrels, calib_qrels):
    test, fiqa, calib = (payload["rows"][name] for name in ("test", "offtopic", "calib"))
    run_floor = payload["summary"]["calibrated_floor"]
    full_name = f"floor_{run_floor:.2f}" if run_floor is not None else "hybrid_no_floor"
    test_scores, fiqa_scores, calib_scores = map(max_scores, (test, fiqa, calib))
    ungated = "rrf_ungated"
    assert all(retention(rows, ungated).all() for rows in (test, fiqa, calib))
    ungated_test = relevance_values(test, qrels, ungated)
    near_scores = np.array([row["near_topic"]["max_dense_similarity"] if
                            row["near_topic"]["max_dense_similarity"] is not None else -np.inf
                            for row in test.values()])
    near_keyword = np.array([row["near_topic"]["keyword_evidence"] for row in test.values()])
    test_draws, fiqa_draws = draws(len(test)), draws(len(fiqa))

    def docmind_near_rejected(floor):
        minimum = CUTOFF if floor is None else max(CUTOFF, floor)
        return ~near_keyword & (near_scores < minimum)

    def operating_point(name, floor, threshold):
        test_kept = test_scores >= threshold
        return {
            "floor": floor,
            "threshold": threshold,
            "retained_test": {"docmind": int(retention(test, name).sum()), "max_similarity": int(test_kept.sum())},
            "fiqa_rejection": pair(~retention(fiqa, name), fiqa_scores < threshold, fiqa_draws),
            "ndcg@10": pair(relevance_values(test, qrels, name), ungated_test * test_kept, test_draws),
            "near_topic_rejection": pair(docmind_near_rejected(floor), near_scores < threshold, test_draws),
        }

    matched = {
        f"{floor:.2f}": operating_point(name, floor, matched_threshold(test_scores, retention(test, name).sum()))
        for floor in FLOORS for name in (f"floor_{floor:.2f}",)
    }
    hits = relevance_values(calib, calib_qrels, ungated) > 0
    references = {"ungated_rrf": hits.sum(), "docmind_hybrid_no_floor":
                  (relevance_values(calib, calib_qrels, "hybrid_no_floor") > 0).sum()}
    calibrated = {}
    for name, reference in references.items():
        threshold = calibrated_threshold(calib_scores, hits, reference)
        calibrated[name] = {
            "reference_calibration_hits": int(reference),
            "calibration_hits": int((hits & (calib_scores >= threshold)).sum()) if threshold is not None else None,
            "comparison": operating_point(full_name, run_floor, threshold) if threshold is not None else None,
        }
    sweep_scores = np.concatenate((test_scores, fiqa_scores, calib_scores, near_scores[np.isfinite(near_scores)]))
    thresholds = [*np.unique(sweep_scores), math.nextafter(float(sweep_scores.max()), math.inf)]
    sweep = []
    for threshold in thresholds:
        selected = test_scores >= threshold
        sweep.append({
            "threshold": float(threshold),
            "retained_test": int(selected.sum()),
            "ndcg@10": float((ungated_test * selected).mean()),
            "fiqa_rejection": float((fiqa_scores < threshold).mean()),
            "near_topic_rejection": float((near_scores < threshold).mean()),
        })

    target = retention(test, full_name).sum()
    qpp = {}
    for channel in ("dense", "bm25"):
        positives = [qpp_features(row["scores"][channel]) for row in test.values()]
        negatives = [qpp_features(row["scores"][channel]) for row in fiqa.values()]
        qpp[channel] = {}
        for feature in positives[0]:
            positive = np.array([row[feature] for row in positives])
            negative = np.array([row[feature] for row in negatives])
            threshold = matched_threshold(positive, target)
            qpp[channel][feature] = {
                "auroc": auroc(positive, negative),
                "threshold": threshold,
                "retained_test": int((positive >= threshold).sum()),
                "fiqa_rejection": float((negative < threshold).mean()),
            }

    baseline_values = {name: historical["summary"]["configurations"][name]["ndcg@10"]
                       for name in PLAIN_BASELINES}
    best_name = max(baseline_values, key=baseline_values.__getitem__)
    best_score = baseline_values[best_name]
    refill = {}
    for name in ("vector_only", "bm25_only", "hybrid_no_floor", full_name):
        if not payload["round4"]["refill"]:
            break
        original = relevance_values(test, qrels, name)
        refilled = relevance_values(test, qrels, f"refill_{name}")
        refill[name] = {
            "original": float(original.mean()),
            "refilled": float(refilled.mean()),
            "refill_minus_original": estimate(refilled - original, test_draws),
            "original_minus_best_plain": float(original.mean() - best_score),
            "refilled_minus_best_plain": float(refilled.mean() - best_score),
            "refilled_under_ten_docs": sum(len(row[f"refill_{name}"]) < K for row in test.values()),
        }

    return {
        "dataset": payload["dataset"],
        "embedding": payload["embedding"],
        "job_seconds": payload["seconds"],
        "index_seconds": payload["index_seconds"],
        "queries": {"test": len(test), "calib": len(calib), "fiqa": len(fiqa)},
        "calibration_split": payload["calibration_split"],
        "docmind_calibrated_floor": run_floor,
        "matched_retention": matched,
        "calibrated_max_similarity": calibrated,
        "max_similarity_sweep": sweep,
        "docmind_near_topic_sweep": {f"{floor:.2f}": float(docmind_near_rejected(floor).mean()) for floor in FLOORS},
        "qpp_at_docmind_retained_test": int(target),
        "qpp": qpp,
        "paper_plain_baselines": baseline_values,
        "paper_best_plain_baseline": best_name,
        "refill": refill,
    }


def main():
    runs = []
    for dataset in ("scifact", "nfcorpus"):
        folder = beir.ensure_beir(dataset)
        for model in ("nomic-embed-text", "all-minilm"):
            stem = f"sweep-{dataset}-{model}-latest"
            historical = read(RESULTS / f"{stem}-plain-kw2.json")
            payload = read(RESULTS / "round4" / f"{stem}-round4-refill.json")
            for kind in ("test", "calib", "offtopic"):
                queries = {qid: row["query"] for qid, row in payload["rows"][kind].items()}
                assert queries == {qid: row["query"] for qid, row in historical["rows"][kind].items()}, (stem, kind)
            qrels = beir.load_split(folder, "test")[1]
            calib_qrels = beir.load_split(folder, payload["calibration_split"])[1]
            run = compare_run(payload, historical, qrels, calib_qrels)
            names = ("vector_only", "bm25_only", "hybrid_no_floor", *(f"floor_{floor:.2f}" for floor in FLOORS))
            run["rankings_different_from_paper"] = {
                kind: {name: sum(row[name] != historical["rows"][kind][qid][name] for qid, row in rows.items())
                       for name in names if name in next(iter(historical["rows"][kind].values()))}
                for kind, rows in payload["rows"].items()
            }
            runs.append(run)
    report = {
        "bootstrap": {"paired_percentile_resamples": RESAMPLES, "seed": SEED, "thresholds_fixed": True},
        "matching": "Highest cutoff retaining at least the target count; ties may retain additional queries.",
        "calibration": "Highest cutoff retaining 98% of reference calibration Hit@10; primary reference is ungated chunk RRF.",
        "qpp": "Positive class is answerable. NQC is population std / abs(top-10 mean), zero at zero mean. "
               "WIG-style uses mean top-10 minus the exact all-chunk score mean, including BM25+ nonmatches.",
        "refill": "Continue the initial ranking. If exhausted, append candidates from a full dense pool, "
                  "with the same scoring and evidence rules and the initial documents in their original order.",
        "near_topic": "Remove all positively judged documents' chunks from the top 200 dense and all "
                      "BM25 matching candidates. Remaining documents may still partly answer the question.",
        "runs": runs,
    }
    output = RESULTS / "round4" / "gate-analysis.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
