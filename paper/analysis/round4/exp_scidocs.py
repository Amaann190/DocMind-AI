"""Analyze the two SciDocs sweeps with python -m paper.analysis.round4.exp_scidocs."""

import json
import re
from pathlib import Path

import numpy as np

from evaluation import beir, research
from paper.analysis.round4.calibration import CONFIGS, SEED, choose, frequencies, metrics
from paper.analysis.round4.exp_gates import (
    PLAIN_BASELINES,
    auroc,
    calibrated_threshold,
    draws,
    estimate,
    matched_threshold,
    max_scores,
    pair,
    qpp_features,
    read,
    relevance_values,
    retention,
)
from paper.analysis.round4.exp_report import BASELINES, EMBEDDINGS, comparison, interval, table

RESULTS = Path("paper/results/round4")
OUTPUT = Path(__file__).resolve().parent / "out" / "scidocs_results.md"
ANALYSIS = OUTPUT.with_name("scidocs_analysis.json")
LOGS = {"all-minilm:latest": "scidocs-all-minilm.log", "nomic-embed-text:latest": "scidocs-nomic-embed-text.log"}
RULES = {"hit98": "98% Hit@10", "quality_bounded": "Quality-bounded", "default": "Default"}


def extra(payload, qrels, calib, test, fiqa, hit_floor, cal_ndcg, cal_hits, cal_empty):
    """Hit@10, depth, plain baselines, FiQA ceiling, selection shares, runtimes."""
    summary = payload["summary"]["configurations"]
    lists = ("vector_only", "bm25_only", "hybrid_no_floor", CONFIGS[hit_floor], *PLAIN_BASELINES,
             "refill_vector_only", "refill_hybrid_no_floor", f"refill_{CONFIGS[hit_floor]}")
    table = {}
    for name in dict.fromkeys(lists):
        values = relevance_values(test, qrels, name)
        if name in summary:
            assert abs(values.mean() - summary[name]["ndcg@10"]) < 1e-9, name
        table[name] = {"ndcg": float(values.mean()), "hits": int((values > 0).sum()),
                       "depth": float(np.mean([len(row[name]) for row in test.values()]))}
    best = max(PLAIN_BASELINES, key=lambda name: table[name]["ndcg"])
    fiqa_rejected = {name: int((~retention(fiqa, name)).sum()) for name in CONFIGS}
    ceiling = max(fiqa_rejected, key=fiqa_rejected.get)
    indices = np.random.default_rng(SEED).integers(len(calib), size=(5000, len(calib)))
    picks = choose(cal_ndcg, cal_hits, cal_empty, indices)
    log = (RESULTS / LOGS[payload["embedding"]]).read_text(encoding="utf-8", errors="replace")
    seconds = {key: float(re.search(pattern, log).group(1)) for key, pattern in (
        ("index", r"indexed in (\d+)s"), ("test_queries", r"test: \d+ queries in ([\d.]+)s"),
        ("fiqa_queries", r"offtopic: \d+ queries in ([\d.]+)s"), ("calib_queries", r"calib: \d+ queries in ([\d.]+)s"),
        ("plain_candidates", r"plain candidates ([\d.]+)s"), ("plain_rerank", r"plain rankings \+ rerank ([\d.]+)s"))}
    return {"table": table, "best_plain": best, "fiqa_rejected": fiqa_rejected, "fiqa_ceiling": ceiling,
            "bm25_fiqa_rejected": int((~retention(fiqa, "bm25_only")).sum()),
            "shares": {rule: frequencies(pick) for rule, pick in zip(("hit98", "quality_bounded"), picks, strict=True)},
            "seconds": seconds, "disjoint": not set(calib) & set(test)}


def analyze(payload, qrels):
    test, fiqa, calib = (payload["rows"][group] for group in ("test", "offtopic", "calib"))
    test_ndcg, test_hits, test_empty = metrics(test, qrels)
    cal_ndcg, cal_hits, cal_empty = metrics(calib, qrels)
    hit_floor, bounded_floor = choose(cal_ndcg, cal_hits, cal_empty, np.arange(len(calib)))
    assert payload["summary"]["calibrated_floor"] == (research.FLOORS[hit_floor - 1] if hit_floor else None)
    test_draws, fiqa_draws = draws(len(test)), draws(len(fiqa))
    test_sim, fiqa_sim, cal_sim = map(max_scores, (test, fiqa, calib))
    near_sim = np.array([row["near_topic"]["max_dense_similarity"] for row in test.values()], dtype=float)
    near_sim = np.where(np.isnan(near_sim), -np.inf, near_sim)
    near_keyword = np.array([row["near_topic"]["keyword_evidence"] for row in test.values()])
    rrf_ndcg = relevance_values(test, qrels, "rrf_ungated")

    def gate_comparison(i, threshold):
        name = CONFIGS[i]
        floor = research.FLOORS[i - 1] if i else None
        minimum = max(research.CUTOFF, floor or research.CUTOFF)
        maxsim_kept = test_sim >= threshold
        fiqa_rejected = ~retention(fiqa, name)
        near_rejected = ~near_keyword & (near_sim < minimum)
        return {
            "floor": floor,
            "threshold": threshold,
            "retained": [int((~test_empty[:, i]).sum()), int(maxsim_kept.sum())],
            "ndcg": pair(test_ndcg[:, i], rrf_ndcg * maxsim_kept, test_draws),
            "fiqa_rejection": pair(fiqa_rejected, fiqa_sim < threshold, fiqa_draws),
            "near_topic_rejection": pair(near_rejected, near_sim < threshold, test_draws),
            "fiqa_rejected_counts": [int(fiqa_rejected.sum()), int((fiqa_sim < threshold).sum())],
            "near_topic_rejected_counts": [int(near_rejected.sum()), int((near_sim < threshold).sum())],
        }

    operating_points = {}
    for i, name in enumerate(CONFIGS):
        kept = int((~test_empty[:, i]).sum())
        operating_points[name] = {
            "calibration_hits": int(cal_hits[:, i].sum()),
            "calibration_ndcg_delta": float((cal_ndcg[:, i] - cal_ndcg[:, 0]).mean()),
            "calibration_empty": int(cal_empty[:, i].sum()),
            "calibration_newly_empty": int((cal_empty[:, i] & ~cal_empty[:, 0]).sum()),
            "evaluation_hits": int(test_hits[:, i].sum()),
            "evaluation_empty": int(test_empty[:, i].sum()),
            "evaluation_newly_empty": int((test_empty[:, i] & ~test_empty[:, 0]).sum()),
            "evaluation_ndcg": float(test_ndcg[:, i].mean()),
            "evaluation_ndcg_delta": estimate(test_ndcg[:, i] - test_ndcg[:, 0], test_draws),
            "matched": gate_comparison(i, matched_threshold(test_sim, kept)),
        }

    selected = {"hit98": CONFIGS[hit_floor], "quality_bounded": CONFIGS[bounded_floor], "default": "floor_0.50"}
    qpp = {}
    for channel in ("dense", "bm25"):
        positives = [qpp_features(row["scores"][channel]) for row in test.values()]
        negatives = [qpp_features(row["scores"][channel]) for row in fiqa.values()]
        qpp[channel] = {}
        for feature in positives[0]:
            positive = np.array([row[feature] for row in positives])
            negative = np.array([row[feature] for row in negatives])
            matched = {}
            for name in dict.fromkeys(selected.values()):
                threshold = matched_threshold(positive, operating_points[name]["matched"]["retained"][0])
                matched[name] = {"threshold": threshold, "retained": int((positive >= threshold).sum()),
                                 "fiqa_rejected": int((negative < threshold).sum())}
            qpp[channel][feature] = {"auroc": auroc(positive, negative), "matched": matched}

    rrf_cal_hits = relevance_values(calib, qrels, "rrf_ungated") > 0
    threshold = calibrated_threshold(cal_sim, rrf_cal_hits, rrf_cal_hits.sum())
    dense = relevance_values(test, qrels, "vector_only")
    refill_dense = relevance_values(test, qrels, "refill_vector_only")
    refill_hybrid = relevance_values(test, qrels, "refill_hybrid_no_floor")
    configs = payload["summary"]["configurations"]
    baselines = {name: configs[name]["ndcg@10"] for name in PLAIN_BASELINES}
    cal_gate = rrf_cal_hits & (cal_sim >= threshold)
    rrf_test_hits = rrf_ndcg > 0
    return {
        "extra": extra(payload, qrels, calib, test, fiqa, hit_floor, cal_ndcg, cal_hits, cal_empty),
        "calibrated_gate_eval_hits": [int(rrf_test_hits.sum()), int((rrf_test_hits & (test_sim >= threshold)).sum())],
        "matched_eval_hits": {name: [int(test_hits[:, i].sum()), int((rrf_test_hits & (test_sim >= op["matched"]["threshold"])).sum())]
                              for i, (name, op) in enumerate(operating_points.items())},
        "calibrated_threshold": threshold, "calibrated_gate_calib_hits": int(cal_gate.sum()),
        "embedding": payload["embedding"],
        "seconds": payload["seconds"],
        "index_seconds": payload["index_seconds"],
        "convex_alpha": payload["plain"]["alpha"],
        "reranker": payload["plain"]["reranker"],
        "docmind_ndcg": {name: info["ndcg@10"] for name, info in configs.items() if name not in PLAIN_BASELINES},
        "plain_ndcg": baselines,
        "hybrid_minus_dense": estimate(test_ndcg[:, 0] - dense, test_draws),
        "refill_hybrid_minus_dense": estimate(refill_hybrid - refill_dense, test_draws),
        "selected": selected,
        "operating_points": operating_points,
        "max_similarity_calibrated_on_ungated_rrf": {
            "calibration_hits": int((rrf_cal_hits & (cal_sim >= threshold)).sum()),
            "reference_hits": int(rrf_cal_hits.sum()),
            "comparison": gate_comparison(hit_floor, threshold),
        },
        "qpp": qpp,
    }


def floor_label(point):
    floor = point["floor"]
    return "No floor" if floor is None else f"{floor:.2f}"


def rejection(count, total):
    return f"{count}/{total} ({count / total:.2%})"


def render(report):
    sizes = report["queries"]
    n, n_cal, n_fiqa = (sizes[group] for group in ("evaluation", "calibration", "fiqa"))
    runs = report["runs"]
    labels = [EMBEDDINGS[run["embedding"]] for run in runs]
    timings, calibration, default, matched, near, predictors = [], [], [], [], [], []
    for label, run in zip(labels, runs, strict=True):
        timings.append([label, f"{run['index_seconds']:.1f}", f"{run['seconds']:.1f}", run["convex_alpha"]])
        points = run["operating_points"]
        base = points[CONFIGS[0]]
        for rule, config in run["selected"].items():
            selected = points[config]
            point = selected["matched"]
            row = [label, RULES[rule], floor_label(point)]
            fiqa = rejection(point["fiqa_rejected_counts"][0], n_fiqa)
            if rule == "default":
                default.append([label, floor_label(point), fiqa])
            else:
                calibration.append([
                    *row, f"{base['calibration_hits']} → {selected['calibration_hits']}",
                    f"{selected['calibration_ndcg_delta']:+.4f}",
                    f"{selected['calibration_empty']} ({selected['calibration_newly_empty']})",
                    f"{base['evaluation_hits']} → {selected['evaluation_hits']}",
                    f"{selected['evaluation_ndcg']:.4f}", interval(selected["evaluation_ndcg_delta"], difference=True),
                    f"{selected['evaluation_empty']} ({selected['evaluation_newly_empty']})", fiqa,
                ])
            kept = " / ".join(str(count) for count in point["retained"])
            op = [*row, f"{point['threshold']:.8f}", kept]
            matched.append([*op, *comparison(point, "fiqa_rejection", True), *comparison(point, "ndcg")])
            near.append([*op, *[rejection(count, n) for count in point["near_topic_rejected_counts"]],
                         interval(point["near_topic_rejection"]["max_minus_docmind"], True, True)])

        rules_by_config = {config: " / ".join(RULES[rule] for rule, value in run["selected"].items() if value == config)
                           for config in run["selected"].values()}
        for channel, features in run["qpp"].items():
            for feature, values in features.items():
                for config, gate in values["matched"].items():
                    target = points[config]["matched"]["retained"][0]
                    predictors.append([
                        label, channel, feature, f"{values['auroc']:.4f}", rules_by_config[config],
                        f"{gate['threshold']:.8f}", f"{target} / {gate['retained']}",
                        rejection(gate["fiqa_rejected"], n_fiqa),
                    ])

    variants = [("vector_only", "Dense"), ("bm25_only", "BM25"), (CONFIGS[0], "Hybrid, no floor"),
                *((config, f"Full, floor {config.removeprefix('floor_')}") for config in CONFIGS[1:])]
    ranking = [[label, *[f"{run['docmind_ndcg'][config]:.4f}" for run in runs],
                *[f"{run['docmind_ndcg'][f'refill_{config}']:.4f}" for run in runs]] for config, label in variants]
    ranking.append(["Hybrid − dense (95% CI)", *[interval(run["hybrid_minus_dense"], difference=True) for run in runs],
                    *[interval(run["refill_hybrid_minus_dense"], difference=True) for run in runs]])
    plain = [[BASELINES[config], *[f"{run['plain_ndcg'][config]:.4f}" for run in runs]] for config in PLAIN_BASELINES]
    op_headers = ["Embedding", "Operating point", "DocMind floor", "Max-sim threshold", "Eval kept (DocMind / max-sim)"]
    reranker = runs[0]["reranker"]
    return "\n\n".join([
        "# SciDocs round-four results",
        f"The SciDocs test split supplied {n_cal} calibration queries sampled with seed 20261125 and {n} held-out "
        f"evaluation queries. Both runs used raw text and the paper's same {n_fiqa} FiQA "
        "questions. The report uses empty retrieval lists as the rejection criterion. "
        "Intervals are 95% paired percentile bootstrap intervals from 10,000 query resamples with thresholds fixed. "
        "[Analysis data and full operating points](scidocs_analysis.json)",
        table(["Embedding", "Index (s)", "Sweep (s)", "Calibrated convex alpha"], timings),
        "## (a) Retrieval nDCG@10",
        f"Convex fusion tunes alpha on the 100 calibration queries. The `{reranker}` cross-encoder reranks the "
        "top 50 plain RRF candidates.",
        table(["DocMind retrieval", *labels, *[f"{label} refilled" for label in labels]], ranking),
        table(["Plain baseline", *labels], plain),
        "## (b) Calibration on 100 queries and transfer to the 900-query evaluation set",
        "Both rules select the highest floor retaining at least 98% of the no-floor hybrid's calibration Hit@10. "
        "The quality-bounded rule also allows a calibration nDCG@10 loss of at most 0.01 and at most two newly "
        "empty answerable lists. If no floor qualifies, the rule uses the no-floor hybrid. nDCG changes are relative "
        "to that hybrid. Empty counts show the total followed by the number newly empty in parentheses.",
        table(["Embedding", "Rule", "f*", "Calib hits", "Calib nDCG Δ", "Calib empty (new)", "Eval hits",
               "Eval nDCG", "Eval nDCG Δ [95% CI]", "Eval empty (new)", "FiQA rejection"], calibration),
        "## (c) FiQA rejection at the default floor",
        table(["Embedding", "Floor", "FiQA rejection"], default),
        "## (d) Max-sim versus DocMind at matched evaluation retention",
        f"Max-sim returns the ungated chunk RRF ranking when the highest dense cosine reaches the threshold. "
        f"The threshold is the highest one retaining at least as many of the {n} evaluation queries as the "
        "corresponding DocMind floor. Ties are retained. Differences are max-sim minus DocMind.",
        table([*op_headers, "FiQA DocMind %", "FiQA max-sim %", "FiQA Δ pp", "nDCG DocMind", "nDCG max-sim", "nDCG Δ"], matched),
        "## (e) Near-topic rejection at the same operating points",
        f"For each of the {n} evaluation queries, remove chunks from positively judged documents from the top 200 "
        "dense candidates and all BM25 candidates. The remaining documents may still be relevant.",
        table([*op_headers, "DocMind rejection", "Max-sim rejection", "Δ pp [95% CI]"], near),
        "## Query performance predictors",
        "AUROC compares evaluation queries with FiQA. Thresholds match evaluation retention at each selected "
        "DocMind operating point. Bigger predictor values indicate greater predicted answerability.",
        table(["Embedding", "Channel", "Predictor", "AUROC", "Operating point", "Threshold",
               "Eval kept (target / actual)", "FiQA rejection"], predictors),
    ]) + "\n"


def render_extra(report):
    out = ["## Supplement: Hit@10, depth, FiQA ceiling, calibrated max-sim, selection shares, runtimes"]
    n = report["queries"]["evaluation"]
    for run in report["runs"]:
        label, e = EMBEDDINGS[run["embedding"]], run["extra"]
        f = run["selected"]["hit98"]
        t = e["table"]
        rows = [[name, f"{v['ndcg']:.4f}", f"{v['hits']}/{n} ({v['hits'] / n:.1%})", f"{v['depth']:.2f}"] for name, v in t.items()]
        hyb, rhyb, best = t["hybrid_no_floor"]["ndcg"], t["refill_hybrid_no_floor"]["ndcg"], e["best_plain"]
        c = run["max_similarity_calibrated_on_ungated_rrf"]["comparison"]
        out += [f"### {label}", table(["List", "nDCG@10", "Hit@10", "Mean depth"], rows),
                f"Hybrid minus best plain baseline ({best}, {t[best]['ndcg']:.4f}): {hyb - t[best]['ndcg']:+.4f}; "
                f"refilled hybrid {rhyb:.4f}, gap {rhyb - t[best]['ndcg']:+.4f}. "
                f"Hybrid minus dense: {interval(run['hybrid_minus_dense'], difference=True)}.",
                f"FiQA rejection: no floor {e['fiqa_rejected']['hybrid_no_floor']}/300, floor_0.50 {e['fiqa_rejected']['floor_0.50']}/300, "
                f"{f} {e['fiqa_rejected'][f]}/300, ceiling {e['fiqa_rejected'][e['fiqa_ceiling']]}/300 at {e['fiqa_ceiling']}, "
                f"DocMind BM25 alone {e['bm25_fiqa_rejected']}/300.",
                f"Eval Hit@10 at {f} (DocMind, ungated RRF kept by max-sim at matched threshold): {run['matched_eval_hits'][f]}.",
                f"Selection shares over floors none, 0.35 ... 0.70: old {e['shares']['hit98']}; bounded {e['shares']['quality_bounded']}.",
                f"Calibrated max-sim threshold {run['calibrated_threshold']:.6f}, calib hits {run['calibrated_gate_calib_hits']}; "
                f"eval Hit@10 of ungated RRF / kept by gate: {run['calibrated_gate_eval_hits']}.",
                f"Calibrated max-sim gate: kept DocMind/max-sim {c['retained']}, FiQA rejection DocMind "
                f"{interval(c['fiqa_rejection']['docmind'], True)} vs max-sim {interval(c['fiqa_rejection']['max_similarity'], True)}, "
                f"nDCG DocMind {interval(c['ndcg']['docmind'])} vs max-sim {interval(c['ndcg']['max_similarity'])} "
                f"(delta {interval(c['ndcg']['max_minus_docmind'], difference=True)}); near-topic rejection DocMind "
                f"{c['near_topic_rejected_counts'][0]}/{n} vs max-sim {c['near_topic_rejected_counts'][1]}/{n}.",
                f"Seconds: {e['seconds']}. Calib/eval disjoint: {e['disjoint']}."]
    return "\n\n".join(out) + "\n"


def main():
    queries, qrels = beir.load_split(beir.DEFAULT_DIR / "scidocs", "test")
    calib = beir.sample(queries, 100, research.SCIDOCS_CALIBRATION_SEED)
    test = {qid: query for qid, query in queries.items() if qid not in calib}
    fiqa = {qid: row["query"] for qid, row in read(RESULTS.parent / "sweep-scifact-nomic-embed-text-latest.json")
            ["rows"]["offtopic"].items()}
    assert (len(test), len(calib), len(fiqa)) == (900, 100, 300)
    runs = []
    for model in ("all-minilm:latest", "nomic-embed-text:latest"):
        stem = research.sweep_output_name("scidocs", model, plain=True).removesuffix(".json")
        payload = read(RESULTS / f"{stem}-round4-refill.json")
        assert not payload["nomic_prefixes"] and payload["round4"]["refill"]
        assert payload["calibration_seed"] == research.SCIDOCS_CALIBRATION_SEED
        for name, group in (("test", test), ("calib", calib), ("offtopic", fiqa)):
            assert {qid: row["query"] for qid, row in payload["rows"][name].items()} == group, (model, name)
        runs.append(analyze(payload, qrels))
    report = {
        "queries": {"evaluation": len(test), "calibration": len(calib), "fiqa": len(fiqa)},
        "bootstrap": "10,000 paired percentile resamples with thresholds fixed, seed 20261125.",
        "matching": "Highest max-sim cutoff retaining at least as many evaluation queries. Ties are retained.",
        "near_topic": "Remove all positively judged chunks from the top 200 dense and all BM25 candidates. "
                      "Remaining documents may still be relevant.",
        "runs": runs,
    }
    path = ANALYSIS
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(render(report) + "\n" + render_extra(report), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
