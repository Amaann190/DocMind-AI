"""Render the round-four tables from exp_gates output."""

from pathlib import Path

from paper.analysis.round4.exp_gates import RESULTS, read

OUTPUT = Path("paper/analysis/round4/out/exp_results.md")
GATES = ("docmind", "max_similarity", "max_minus_docmind")
EMBEDDINGS = {"nomic-embed-text:latest": "nomic", "all-minilm:latest": "MiniLM"}
BASELINES = {"bm25_plain": "BM25", "dense_plain": "Dense", "rrf_plain": "RRF", "convex": "Convex", "rerank": "Rerank"}


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (headers, ["---"] * len(headers), *rows))


def interval(stats, percent=False, difference=False):
    scale = 100 if percent else 1
    precision = 2 if percent else 4
    sign = "+" if difference else ""
    mean, low, high = (format(scale * x, f"{sign}.{precision}f") for x in (stats["mean"], *stats["ci95"]))
    return f"{mean} [{low}, {high}]"


def comparison(point, metric, percent=False):
    return [interval(point[metric][gate], percent, gate == GATES[-1]) for gate in GATES]


def render(report):
    jobs, matched, calibrated, predictors, refills, near = [], [], [], [], [], []
    for run in report["runs"]:
        label = f"{run['dataset']} / {EMBEDDINGS[run['embedding']]}"
        sizes = run["queries"]
        n = sizes["test"]
        floor = f"{run['docmind_calibrated_floor']:.2f}" if run["docmind_calibrated_floor"] is not None else "None"
        jobs.append([label, n, f"{sizes['calib']} {run['calibration_split']}", sizes["fiqa"], floor,
                     f"{run['index_seconds']:.1f}", f"{run['job_seconds']:.1f}"])
        for f, point in run["matched_retention"].items():
            kept = point["retained_test"]
            op = [label, f"**{f}**" if f == floor else f, f"{point['threshold']:.9g}",
                  f"{kept['docmind']}/{n} · {kept['max_similarity']}/{n}"]
            matched.append([*op, *comparison(point, "fiqa_rejection", True), *comparison(point, "ndcg@10")])
            near.append([*op, *comparison(point, "near_topic_rejection", True)])

        for reference, cal in run["calibrated_max_similarity"].items():
            point = cal["comparison"]
            name = {"ungated_rrf": "Ungated RRF", "docmind_hybrid_no_floor": "DocMind no floor"}[reference]
            if point is None:
                calibrated.append([label, name, f"— / {cal['reference_calibration_hits']}", *(["—"] * 8)])
                continue
            kept = point["retained_test"]
            calibrated.append([label, name, f"{cal['calibration_hits']} / {cal['reference_calibration_hits']}",
                               f"{point['threshold']:.9g}", f"{kept['docmind']}/{n} · {kept['max_similarity']}/{n}",
                               *comparison(point, "fiqa_rejection", True), *comparison(point, "ndcg@10")])

        for channel, features in run["qpp"].items():
            for feature, values in features.items():
                target = run["qpp_at_docmind_retained_test"]
                predictors.append([label, channel, feature, f"{values['auroc']:.4f}",
                                   f"{values['threshold']:.9g}", f"{target}/{n} · {values['retained_test']}/{n}",
                                   f"{100 * values['fiqa_rejection']:.2f}"])

        best = run["paper_best_plain_baseline"]
        best_label = f"{BASELINES[best]} ({run['paper_plain_baselines'][best]:.4f})"
        for name, values in run["refill"].items():
            retriever = {"vector_only": "Dense", "bm25_only": "BM25", "hybrid_no_floor": "Hybrid"}.get(name, f"Full ({floor})")
            refills.append([label, retriever, best_label, f"{values['original']:.4f}", f"{values['refilled']:.4f}",
                            interval(values["refill_minus_original"], difference=True),
                            f"{values['original_minus_best_plain']:+.4f}", f"{values['refilled_minus_best_plain']:+.4f}",
                            values["refilled_under_ten_docs"]])

    metrics = ["FiQA DocMind %", "FiQA max-sim %", "FiQA Δ pp", "nDCG DocMind", "nDCG max-sim", "nDCG Δ"]
    operating_point = ["Corpus / embedding", "Floor", "Max-sim t", "Test kept (DocMind · max-sim)"]
    return "\n\n".join([
        "# Round 4 retrieval experiments",
        "The sweeps use answerable test queries, 100 held-out calibration queries per corpus, and the paper's same "
        "300 FiQA queries. The stored query IDs and texts were checked against the historical sweeps. "
        "FiQA rejection is an empty-list rate. [Full score-threshold sweeps and analysis data](../../../results/round4/gate-analysis.json)",
        table(["Corpus / embedding", "Test n", "Calibration n and split", "FiQA n", "DocMind f*", "Index s", "Total s"], jobs),
        "The resumed NFCorpus jobs used CPython 3.13.15 with the existing virtualenv's installed packages. "
        "Round 4 non-refilled rankings are from these score-capture runs. Some rankings differ from the archived paper runs. "
        "The analysis data lists the number of changed rankings per configuration and query group.",
        "## 2. Max-similarity gate",
        "The max-similarity gate keeps the ungated DocMind chunk RRF list when the highest dense cosine is at least t. "
        "At each floor, t is the highest threshold that retains at least as many answerable test queries as DocMind. "
        "Ties can increase retention. The calibrated DocMind floors are bold. Intervals in brackets are 95% percentile "
        "bootstrap intervals from 10,000 paired query resamples, seed 20261125, holding thresholds fixed. Δ is max-sim minus DocMind.",
        table([*operating_point, *metrics], matched),
        "### Held-out calibration",
        "For each reference, choose the highest t whose calibration Hit@10 count is at least 98% of the reference count. "
        "The primary reference is ungated RRF. The DocMind no-floor reference shows what happens when both gates use "
        "the paper's DocMind reference count. Each test result is compared with DocMind at its own f*.",
        table(["Corpus / embedding", "Calibration reference", "Hit@10 (kept / reference)", "Max-sim t",
               "Test kept (DocMind · max-sim)", *metrics], calibrated),
        "## 3. Score-based query performance predictors",
        "Larger values predict answerability for each score. AUROC uses the answerable test queries as positives and "
        "FiQA as negatives. Gap is s₁ − s₂. NQC is the population standard deviation of the top ten scores divided by "
        "the absolute mean (zero if the mean is zero). WIG uses the top-ten mean minus the all-chunk mean, computed "
        "per query including BM25+ nonmatches. Thresholds use the same retention rule as above at DocMind f*.",
        table(["Corpus / embedding", "Channel", "Predictor", "AUROC", "Threshold", "Test kept (target · actual)", "FiQA rejection %"], predictors),
        "## 4. Document refill",
        "Refill continues the original ranking and appends candidates from the full dense pool if a hybrid exhausts "
        "its initial list. It stops at ten distinct documents or candidate exhaustion. The same cutoff, keyword rule "
        "and floor apply. Gaps are DocMind minus the best plain baseline from the paper's ranking table. "
        "Differences use the paired query bootstrap described above.",
        table(["Corpus / embedding", "DocMind", "Best plain", "nDCG original", "nDCG refill", "Refill Δ [95% CI]",
               "Gap original", "Gap refill", "Refill lists under 10"], refills),
        "## 5. Near-topic rejection after removing relevant documents",
        "For each answerable test query, remove chunks from positively judged documents in the top 200 dense candidates "
        "and all BM25 candidates sharing a query term. The remaining documents may still partly answer the query. "
        "The DocMind column gives its floor sweep, and max-sim is shown at every matched-retention threshold from task 2. "
        "The analysis data contains the full max-sim threshold sweep.",
        table([*operating_point, "DocMind rejection %", "Max-sim rejection %", "Δ pp"], near),
    ]) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(render(read(RESULTS / "round4" / "gate-analysis.json")), encoding="utf-8")
    print(OUTPUT)
