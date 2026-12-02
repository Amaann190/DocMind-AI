"""Audit ranking and abstract claims from saved per-query results."""

import re

import numpy as np

from calibration import BASE, OUT, RESULTS, ROOT, SEED, bootstrap_means, load, ndcg, qrels, saved_rows, sweep
from squad_runs import counts, corrected_runs

PLAIN = ("bm25_plain", "dense_plain", "rrf_plain", "convex", "rerank")
RANKERS = (BASE, "vector_only", "bm25_only", *PLAIN)
LABEL = {"scifact": "SciFact", "nfcorpus": "NFCorpus"}
PAPER_SOURCE = ROOT.parent / "DocMind_AI_Results_Paper.tex"


def bootstrap(delta):
    resamples = bootstrap_means(delta)
    lo, hi = np.percentile(resamples, [2.5, 97.5])
    tail = min(np.count_nonzero(resamples <= 0), np.count_nonzero(resamples >= 0))
    return lo, hi, min(1.0, 2 * (tail + 1) / (len(resamples) + 1))


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def rank_data():
    metrics = {}
    for dataset, heldout, test_size, held_size in (("scifact", "train", 300, 809), ("nfcorpus", "dev", 323, 324)):
        for split, size, embeddings in (
            ("test", test_size, ("nomic", "minilm", "mxbai")),
            (heldout, held_size, ("nomic", "minilm")),
        ):
            grades = qrels(dataset, split)
            for emb in embeddings:
                path = sweep(dataset, split, emb)
                saved = load(path)
                rows = saved_rows(path, saved, "test", size, RANKERS, grades)
                score = {name: ndcg(rows, grades, name) for name in RANKERS}
                for name, v in score.items():
                    np.testing.assert_allclose(v, saved["summary"]["per_query_ndcg"][name], rtol=0, atol=1e-13)
                info = metrics[dataset, split, emb] = dict(rows=rows, scores=score)
                info["gain"] = score[BASE] - score["vector_only"]
                info["best"] = best = max(PLAIN, key=lambda name: score[name].mean())
                info["gap"] = (score[best] - score[BASE]).mean()
                info["length"] = depths = np.array([len(row[BASE]) for row in rows.values()])
                capped = {qid: {best: row[best][:depth]} for (qid, row), depth in zip(rows.items(), depths, strict=True)}
                info["capped_gap"] = (ndcg(capped, grades, best) - score[BASE]).mean()
                info["ci"] = bootstrap(info["gain"])
    adjusted = holm(np.array([info["ci"][2] for info in metrics.values()]))
    for info, p in zip(metrics.values(), adjusted, strict=True):
        info["holm_p"] = p
    return metrics


def readable(tex):
    tex = re.sub(r"\\model\{([^}]+)\}", r"\1", tex)
    tex = tex.replace(r"Table~\ref{tab:ranking}", "Table [ranking]")
    return tex.replace(r"\%", "%").replace("$", "").replace("~", " ").replace("--", "–")


def source_sentences():
    source = PAPER_SOURCE.read_text(encoding="utf-8")
    abstract = source.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0].strip()
    ranking = source.split(r"\subsection{Ranking on Public Benchmarks}", 1)[1].split(r"\subsection{", 1)[0]
    fusion, baselines = re.findall(r"\\textit\{[^}]+\} ([^\n]+)", ranking)
    blocks = {}
    for name, raw in (("Fusion", fusion), ("Baselines", baselines), ("Abstract", abstract)):
        blocks[name] = [readable(s) for s in re.split(r"(?<=[.!?]) (?=[A-Z])", raw)]
    assert tuple(map(len, blocks.values())) == (6, 9, 7)
    return blocks


def audit():
    metrics = rank_data()
    sentences = source_sentences()
    lines = [
        "# Number audit", "",
        "Scope is the two paragraphs under Ranking on Public Benchmarks and the abstract. The "
        "quoted sentences display the source TeX as prose. Point estimates use the saved rankings "
        "and unrounded graded nDCG@10, displayed to 12 decimal places. Recomputed intervals use 10,000 paired query bootstrap "
        f"resamples with seed {SEED}, so interval endpoints and p-values may differ from the paper. "
        "The six-row depth comparison fixes the best plain baseline before truncating its list.",
    ]

    def entry(block, index, numbers, recomputed, wording):
        lines.extend([
            "", f"### {block} sentence {index + 1}", "",
            f"> {sentences[block][index]}", "",
            f"- **Paper numbers** — {numbers}",
            f"- **Recomputed** — {recomputed}",
            f"- **Corrected wording** — {wording}",
        ])

    def span(values, digits=12, sign=False):
        values = list(values)
        spec = f"{'+' if sign else ''}.{digits}f"
        return f"{min(values):{spec}} to {max(values):{spec}}"

    def gains(emb):
        return [info["gain"].mean() for (_, _, name), info in metrics.items() if name == emb]

    def best_p(emb):
        return min(info["holm_p"] for (_, _, name), info in metrics.items() if name == emb)

    minilm, nomic, mxbai = map(gains, ("minilm", "nomic", "mxbai"))
    minilm_ps = {info["holm_p"] for (_, _, emb), info in metrics.items() if emb == "minilm"}
    minilm_p = span(minilm_ps, 6) if len(minilm_ps) > 1 else f"{min(minilm_ps):.6f}"
    entry(
        "Fusion", 0, "MiniLM +0.035 to +0.054, adjusted p=0.002 across ten rows. "
        "Nomic +0.010 to +0.018, minimum adjusted p=0.055. Mxbai +0.005 and −0.000.",
        f"MiniLM {span(minilm, sign=True)}, Holm p {minilm_p}. "
        f"Nomic {span(nomic, sign=True)}, minimum Holm p={best_p('nomic'):.9f}. "
        f"Mxbai {mxbai[0]:+.12f} and {mxbai[1]:+.12f}.",
        f"Hybrid improved on DocMind dense with MiniLM by {span(minilm, 3, True)} nDCG@10 "
        f"(Holm-adjusted p={min(minilm_ps):.3f} for all four rows). The Nomic gains were "
        f"{span(nomic, 3, True)} (minimum adjusted p={best_p('nomic'):.3f}). With Mxbai, the "
        f"differences were {mxbai[0]:+.4f} on SciFact and {mxbai[1]:+.4f} on NFCorpus.",
    )

    contrasts = {}
    for dataset in LABEL:
        ref = metrics[dataset, "test", "nomic"]
        for emb in ("minilm", "mxbai"):
            other = metrics[dataset, "test", emb]
            assert list(ref["rows"]) == list(other["rows"])
            delta = other["gain"] - ref["gain"]
            contrasts[dataset, emb] = (delta.mean(), *bootstrap(delta)[:2])
    entry(
        "Fusion", 1, "MiniLM minus Nomic gain +0.043 [0.019, 0.066] on SciFact and "
        "+0.028 [0.015, 0.043] on NFCorpus. No detected Mxbai–Nomic difference.",
        " ".join(
            f"{LABEL[dataset]} {emb} minus Nomic {delta:+.12f} [{lo:+.9f}, {hi:+.9f}]."
            for (dataset, emb), (delta, lo, hi) in contrasts.items()
        ),
        "On test queries, the hybrid gain with MiniLM exceeded the Nomic gain by " +
        " and ".join(
            f"{delta:.3f} [{lo:.3f}, {hi:.3f}] on {LABEL[dataset]}"
            for (dataset, emb), (delta, lo, hi) in contrasts.items() if emb == "minilm"
        ) + ". The Mxbai–Nomic intervals included zero on both datasets.",
    )

    test_texts = {r["query"] for r in metrics["scifact", "test", "nomic"]["rows"].values()}
    duplicate_changes = []
    for emb in ("nomic", "minilm"):
        info = metrics["scifact", "train", emb]
        keep = [row["query"] not in test_texts for row in info["rows"].values()]
        removed = len(keep) - sum(keep)
        for name, values in info["scores"].items():
            duplicate_changes.append((abs(values[keep].mean() - values.mean()), emb, name))
    max_change, max_emb, max_ranker = max(duplicate_changes)
    entry(
        "Fusion", 5, "Two repeated claims, maximum change 0.001.",
        f"{removed} train queries have text present in test. Maximum absolute change across the "
        f"eight ranking configurations was {max_change:.12f} ({max_emb}, {max_ranker}).",
        f"Removing the {removed} SciFact train claims that also occur in test changes held-out "
        f"ranking scores by up to {max_change:.4f} nDCG@10.",
    )

    test = {key: info for key, info in metrics.items() if key[1] == "test"}
    dev = [metrics["nfcorpus", "dev", emb]["gap"] for emb in ("nomic", "minilm")]
    held_nomic = metrics["scifact", "train", "nomic"]
    held_minilm = metrics["scifact", "train", "minilm"]
    test_range = [v["gap"] for v in test.values()]
    entry(
        "Baselines", 0, "Test deficits 0.012 to 0.029. NFCorpus dev 0.023 and 0.028. "
        "SciFact train Nomic highest, MiniLM 0.018 behind re-ranking.",
        f"Test deficits {span(test_range)}. NFCorpus dev Nomic {dev[0]:.12f}, MiniLM {dev[1]:.12f}. "
        f"On SciFact train, Nomic hybrid led its best plain baseline by {-held_nomic['gap']:.12f}. "
        f"MiniLM trailed re-ranking by {held_minilm['gap']:.12f}. See the row-level table below.",
        f"The hybrid trailed the best plain baseline by {span(test_range, 3)} nDCG@10 on the test splits. "
        f"On NFCorpus dev, the deficits were {dev[0]:.3f} with Nomic and {dev[1]:.3f} with MiniLM. "
        f"On SciFact train, the hybrid led the best baseline by {-held_nomic['gap']:.3f} with Nomic "
        f"and trailed re-ranking by {held_minilm['gap']:.3f} with MiniLM.",
    )

    bm = {}
    for dataset in LABEL:
        info = test[dataset, "test", "nomic"]
        empty = np.array([not row["bm25_only"] for row in info["rows"].values()])
        gap = info["scores"]["bm25_plain"] - info["scores"]["bm25_only"]
        bm[dataset] = gap.mean(), *bootstrap(gap)[:2], empty.sum(), empty.mean(), gap[empty].sum() / gap.sum()
        for emb in ("minilm", "mxbai"):
            other = test[dataset, "test", emb]
            assert list(info["rows"]) == list(other["rows"])
            np.testing.assert_array_equal(gap, other["scores"]["bm25_plain"] - other["scores"]["bm25_only"])
    delta, lo, hi, n_empty, empty_rate, share = bm["scifact"]
    entry(
        "Baselines", 4, "Deficit 0.125 [0.089, 0.162]. Empty results 35 claims (11.7%), "
        "accounting for half the deficit.",
        f"Deficit {delta:.12f} [{lo:.9f}, {hi:.9f}]. {n_empty}/300 empty ({empty_rate:.9%}). "
        f"Empty lists account for {share:.9%} of the aggregate deficit, and the rest account for {1-share:.9%}.",
        f"On SciFact test, DocMind BM25 trailed whole-document BM25 by {delta:.3f} nDCG@10 "
        f"[{lo:.3f}, {hi:.3f}]. The {n_empty} empty lists ({empty_rate:.1%}) accounted for "
        f"{share:.1%} of the deficit.",
    )
    delta, _, _, n_empty, _, share = bm["nfcorpus"]
    entry(
        "Baselines", 5, "Deficit 0.022, with 15% from empty lists.",
        f"Deficit {delta:.12f}. The {n_empty} empty lists account for {share:.9%} of the deficit.",
        f"On NFCorpus test, the deficit was {delta:.3f} nDCG@10, with {share:.0%} from empty lists.",
    )

    shortage = [(v["length"] < 10).mean() for v in test.values()]
    mean_depth = [v["length"].mean() for (_, _, emb), v in test.items() if emb != "minilm"]
    assert all(len(row[name]) == 10 for info in test.values() for row in info["rows"].values() for name in PLAIN[1:])
    bm_lengths = [len(row["bm25_plain"]) for row in test["nfcorpus", "test", "nomic"]["rows"].values()]
    short_bm, empty_bm = sum(n < 10 for n in bm_lengths), bm_lengths.count(0)
    entry(
        "Baselines", 6, "Hybrid has fewer than ten documents for 78–87% of queries. "
        "Mean depth 8.0–8.4 with Nomic and Mxbai. Plain BM25 short for 80/323 and empty for 25 on NFCorpus.",
        f"Across the six test rows, hybrid short-list rates range from {min(shortage):.9%} to "
        f"{max(shortage):.9%} and mean Nomic/Mxbai depth ranges from {span(mean_depth)}. "
        f"Plain dense, RRF, convex and reranking always return ten. Plain BM25 short/empty: {short_bm}/{empty_bm} of 323.",
        f"On the test splits, the hybrid returned fewer than ten documents for "
        f"{min(shortage):.0%} to {max(shortage):.0%} of queries after collapsing chunks without refilling "
        f"(mean {span(mean_depth, 1)} documents with Nomic and Mxbai). Plain dense, RRF, convex and "
        f"re-ranking returned ten on every query. On NFCorpus, plain BM25 returned fewer than ten "
        f"for {short_bm} of 323 queries, including {empty_bm} empty lists.",
    )

    def gaps(dataset, capped=False):
        return [v["capped_gap" if capped else "gap"] for (ds, _, _), v in test.items() if ds == dataset]

    nf, nf_short = gaps("nfcorpus"), gaps("nfcorpus", True)
    sf, sf_short = gaps("scifact"), gaps("scifact", True)
    entry(
        "Baselines", 7, "NFCorpus 0.022–0.029 to 0.004–0.006, SciFact 0.012–0.020 to 0.009–0.015.",
        f"NFCorpus {span(nf)} before and {span(nf_short)} after. SciFact {span(sf)} before "
        f"and {span(sf_short)} after.",
        f"Truncating each test row's best plain baseline to the hybrid's per-query depth reduced the "
        f"NFCorpus deficits from {span(nf, 3).replace(' to ', '–')} to {span(nf_short, 3).replace(' to ', '–')} "
        f"and the SciFact deficits from {span(sf, 3).replace(' to ', '–')} to {span(sf_short, 3).replace(' to ', '–')}.",
    )

    held_gaps = [v["gap"] for v in metrics.values()]
    positive_gaps = [gap for gap in held_gaps if gap > 0]
    assert sum(gap < 0 for gap in held_gaps) == 1
    nf_share = [1 - s/f for f, s in zip(nf, nf_short, strict=True)]
    sf_share = [1 - s/f for f, s in zip(sf, sf_short, strict=True)]
    entry(
        "Baselines", 8, "The paper describes the share removed as most of the NFCorpus gap and little of the SciFact gap.",
        f"Depth matching closes {min(nf_share):.9%} to {max(nf_share):.9%} of the NFCorpus test gap "
        f"and {min(sf_share):.9%} to {max(sf_share):.9%} of the SciFact test gap.",
        f"Matching result depth removed {min(nf_share):.0%} to {max(nf_share):.0%} of the NFCorpus test "
        f"deficit and {min(sf_share):.0%} to {max(sf_share):.0%} of the SciFact test deficit.",
    )
    entry(
        "Abstract", 2, "Hybrid trails the best of five baselines by 0.01–0.03. "
        "NFCorpus shortfall is mostly due to depth. Hybrid beats dense only with MiniLM.",
        f"Hybrid trailed in 9/10 rows by {span(positive_gaps)} and led by {-held_nomic['gap']:.12f} "
        f"on SciFact train with Nomic. Depth matching closes {min(nf_share):.9%} to {max(nf_share):.9%} "
        f"of the NFCorpus test gap and {min(sf_share):.9%} to {max(sf_share):.9%} of the SciFact test gap. "
        "Only MiniLM rows showed a statistically detectable gain over DocMind dense after Holm adjustment.",
        "Across SciFact and NFCorpus, the hybrid trailed the best of five textbook baselines in nine of ten "
        f"rows by {span(positive_gaps, 3)} nDCG@10 and led by {-held_nomic['gap']:.3f} on SciFact train with "
        "Nomic. Matching result depth accounted for most of the NFCorpus test gap. Gains over "
        "DocMind dense survived Holm correction only with MiniLM.",
    )

    off_rates, test_deltas, cal_deltas, dev_deltas = {}, {}, {}, {}
    for dataset, cal_split in (("scifact", "train"), ("nfcorpus", "dev")):
        path = sweep(dataset, "test", "nomic")
        data = load(path)
        old = f"floor_{data['summary']['calibrated_floor']:.2f}"
        off_rates[dataset] = [sum(not row[name] for row in data["rows"]["offtopic"].values())
                              for name in ("floor_0.50", old)]
        rows = data["rows"]["test"]
        grades = qrels(dataset, "test")
        test_deltas[dataset] = (ndcg(rows, grades, old) - ndcg(rows, grades, BASE)).mean()
    for emb in ("nomic", "minilm"):
        data = load(sweep("nfcorpus", "dev", emb))
        old = f"floor_{data['summary']['calibrated_floor']:.2f}"
        for group, split, target in (("calib", "train", cal_deltas), ("test", "dev", dev_deltas)):
            rows = data["rows"][group]
            grades = qrels("nfcorpus", split)
            target[emb] = (ndcg(rows, grades, old) - ndcg(rows, grades, BASE)).mean()
    sf_off, nf_off = off_rates["scifact"], off_rates["nfcorpus"]
    entry(
        "Abstract", 3, "Default floor rejects 4% and 11% of 300 FiQA queries.",
        f"SciFact {sf_off[0]}/300 ({sf_off[0]/300:.9%}). NFCorpus {nf_off[0]}/300 ({nf_off[0]/300:.9%}).",
        f"With Nomic, the default floor set on in-house questions emptied {sf_off[0]/300:.1%} of 300 "
        f"off-topic FiQA result lists on SciFact and {nf_off[0]/300:.1%} on NFCorpus.",
    )
    entry(
        "Abstract", 4, "100 calibration queries, 60% and 51% rejection, test changes within 0.005, "
        "and a 0.04 loss on NFCorpus dev.",
        f"SciFact {sf_off[1]}/300 ({sf_off[1]/300:.9%}), test Δ {test_deltas['scifact']:+.12f}. "
        f"NFCorpus {nf_off[1]}/300 ({nf_off[1]/300:.9%}), test Δ {test_deltas['nfcorpus']:+.12f}. "
        f"NFCorpus train calibration sample Δ {cal_deltas['nomic']:+.12f} (Nomic) and "
        f"{cal_deltas['minilm']:+.12f} (MiniLM), dev Δ {dev_deltas['nomic']:+.12f} and "
        f"{dev_deltas['minilm']:+.12f}, respectively. Nomic task prefixes changed f* "
        + " and ".join(
            f"from {load(sweep(ds, 'test', 'nomic'))['summary']['calibrated_floor']:.2f} to "
            f"{load(sweep(ds, 'test', 'nomic+pfx'))['summary']['calibrated_floor']:.2f} on {LABEL[ds]}"
            for ds in LABEL
        ) + ".",
        f"Floors calibrated on 100 queries raised Nomic's FiQA empty-list rates to {sf_off[1]/300:.0%} "
        f"and {nf_off[1]/300:.0%}, with test nDCG@10 changes of {test_deltas['scifact']:+.4f} on SciFact "
        f"and {test_deltas['nfcorpus']:+.4f} on NFCorpus. Calibrating on NFCorpus train instead lowered "
        f"Nomic's nDCG@10 by {-cal_deltas['nomic']:.3f} on that sample and by {-dev_deltas['nomic']:.3f} "
        "on dev. Floor selection also varied by sample and by task prefixes.",
    )

    call_audit = []
    for model in ("llama3-latest", "qwen2.5-7b"):
        data = load(RESULTS / f"endtoend-{model}.json")
        gates = data["gates"]
        for key in ("no_floor", "floor_0.50", "floor_0.60"):
            records = gates[key]["records"]
            assert len(records) == 200
            skipped = [r for r in records if not r["model_called"]]
            assert all(r["kind"] == "fiqa" for r in skipped)
            fiqa = [r for r in records if r["kind"] == "fiqa"]
            assert len(fiqa) == 100
            # The saved non-strict FiQA refusals all open with this explicit decline.
            assert all(r["refused"] or r["answer"].startswith("I could not find") for r in fiqa)
            call_audit.append((len(skipped), sum(r["refused"] for r in fiqa)))
    entry(
        "Abstract", 5, "59 of 200 calls avoided, all off-topic, two 7–8B models declined every condition.",
        f"Calls avoided out of 200 by gate (none/0.50/0.60): "
        f"{'/'.join(str(n) for n, _ in call_audit[:3])} for Llama 3 8B and "
        f"{'/'.join(str(n) for n, _ in call_audit[3:])} for Qwen 7B. "
        f"Prescribed FiQA refusal counts were {'/'.join(str(n) for _, n in call_audit[:3])} "
        f"and {'/'.join(str(n) for _, n in call_audit[3:])}. The remaining Llama responses "
        "explicitly declined in other wording.",
        f"For each of two 7–8B models, the calibrated floor skipped {call_audit[2][0]} of 200 calls. "
        "Every FiQA query received a decline in all three conditions, either from the gate or from the model.",
    )

    runs, _ = corrected_runs()
    summary = {model: counts(data["original"]) for model, data in runs.items()}
    abstentions = [n for _, n, _ in summary.values()]
    llama_a, llama_u, _ = summary["llama3.1-8b"]
    qwen_a, qwen_u, _ = summary["qwen2.5-7b"]
    entry(
        "Abstract", 6, "200 questions, eight models, refusal rate 0–68%, "
        "Llama 3.1 8B better on answerable and Qwen 7B better on abstention.",
        f"Eight original runs cover 109 answerable and 91 unanswerable questions each. Strict abstention "
        f"{min(abstentions)}/91 to {max(abstentions)}/91 ({max(abstentions)/91:.9%} maximum). "
        f"Llama 3.1 8B vs Qwen 7B: {llama_a}/109 vs {qwen_a}/109 correct answers "
        f"({(llama_a-qwen_a)/109*100:+.9f} points), {llama_u}/91 vs {qwen_u}/91 correct "
        f"abstentions ({(llama_u-qwen_u)/91*100:+.9f} points).",
        f"On 200 SQuAD 2.0 questions with corrected labels, eight models used DocMind's refusal for "
        f"{min(abstentions)}–{max(abstentions)} of 91 unanswerable questions (0–{max(abstentions)/91:.0%}). "
        f"Llama 3.1 8B answered {llama_a}/109 answerable questions correctly to Qwen 7B's "
        f"{qwen_a}/109, and Qwen 7B abstained on {qwen_u}/91 unanswerable questions to "
        f"Llama 3.1 8B's {llama_u}/91.",
    )

    lines += [
        "", "## Ranking figures by row", "",
        "Gap is best plain baseline minus hybrid. The last column is the share of hybrid lists shorter than ten.", "",
        "| Queries | Embedder | Hybrid | Best plain | Best plain nDCG | Gap | Depth-matched gap | "
        "Hybrid − DocMind dense | Holm p | Mean depth | Below 10 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (dataset, split, emb), info in metrics.items():
        score, best, depth = info["scores"], info["best"], info["length"]
        lines.append(
            f"| {LABEL[dataset]} {split} | {emb} | {score[BASE].mean():.12f} | {best} | "
            f"{score[best].mean():.12f} | {info['gap']:+.12f} | {info['capped_gap']:+.12f} | "
            f"{info['gain'].mean():+.12f} | {info['holm_p']:.9f} | {depth.mean():.9f} | {(depth < 10).mean():.9%} |"
        )
    (OUT / "number_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    audit()
