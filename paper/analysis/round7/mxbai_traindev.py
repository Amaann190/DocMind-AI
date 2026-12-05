"""Round seven, small item: mxbai-embed-large train / dev rows for Table I from the existing round-five sweeps (no new runs).

Run from the repo root: see the command at the top of out/mxbai_traindev.md (`python paper/analysis/round7/mxbai_traindev.py`).
Reads the round-five mxbai SciFact-train and NFCorpus-dev sweeps (the pool sweeps of the calibration-direction experiments) and, as a
reproduction check, the existing nomic / minilm train and dev sweeps behind the current Table I rows. No model is called.
"""

import sys

from common7 import DOCMIND_COLS, OUT7, PLAIN_COLS, R5, Numbers, header7, history_path, load, rel, table, table1_data

SCRIPT = "mxbai_traindev.py"
MD = "mxbai_traindev.md"
MX = "mxbai-embed-large-latest-plain"
NEW = {("SciFact train", "scifact"): R5 / f"sweep-scifact-train-{MX}-round4-refill.json",
       ("NFCorpus dev", "nfcorpus"): R5 / f"sweep-nfcorpus-dev-{MX}-round4-refill.json"}
KIND = {"scifact": "train", "nfcorpus": "dev"}


def row_cells(emb, d):
    m = d["means"]
    hd = d["hybrid_minus_dense"]
    cells = [emb, d["n"]] + [f"{m[k]:.3f}" for _, k in DOCMIND_COLS] + [f"{hd['diff']:+.4f} [{hd['low']:+.4f}, {hd['high']:+.4f}]"]
    cells += [f"{m[k]:.3f}" if k in m else "missing (not run)" for _, k in PLAIN_COLS]
    return cells


def main():
    nums = Numbers("mxbai", MD)
    parts_inputs = [rel(p) for p in NEW.values()]
    ref = {}
    for (name, ds), _ in NEW.items():
        for emb in ("nomic", "minilm"):
            ref[(name, emb)] = history_path(ds, emb, KIND[ds])
    parts_inputs += [rel(p) for p in ref.values()]
    parts = [header7(SCRIPT, parts_inputs, "mxbai-embed-large train / dev rows for Table I (existing round-five sweeps), round seven")]
    parts.append("Table I columns as in the paper: nDCG@10 of DocMind dense / BM25 / hybrid (channels without the floor: saved `vector_only`, `bm25_only`, "
                 "`hybrid_no_floor` lists), Δ hybrid − dense with the sweeps' own unadjusted 95% paired bootstrap (`evaluation.stats.paired_bootstrap`, "
                 "seed 7; asserted equal to the saved `paired` entry), and the plain baselines BM25, dense, RRF, convex (alpha tuned on the 100 calibration "
                 "queries) and cross-encoder rerank. Every per-query nDCG@10 is recomputed from the saved lists and asserted equal to the saved "
                 "`per_query_ndcg`. The mxbai sweeps are the same files used for the mxbai calibration rows (`round5/out/gapfill.md`).")
    out_rows = []
    new_data = {}
    for (name, ds), path in NEW.items():
        payload = load(path)
        assert payload["dataset"] == ds and payload["split"] == KIND[ds], path
        d = table1_data(payload, path)
        new_data[name] = (d, payload)
        out_rows.append((name, "mxbai", d, payload))
    parts.append("## 1. New rows (mxbai)")
    rows = []
    for name, (d, payload) in new_data.items():
        rows.append([name, *row_cells("mxbai", d)])
        m = d["means"]
        nums.add("mxbai Table I", f"{name} mxbai: n; DocMind dense / BM25 / hybrid nDCG@10", f"{d['n']}; " + " / ".join(f"{m[k]:.4f}" for _, k in DOCMIND_COLS), "1")
        hd = d["hybrid_minus_dense"]
        nums.add("mxbai Table I", f"{name} mxbai: hybrid minus dense Δ [95% CI]", f"{hd['diff']:+.4f} [{hd['low']:+.4f}, {hd['high']:+.4f}]", "1")
        nums.add("mxbai Table I", f"{name} mxbai: plain BM25 / dense / RRF / convex nDCG@10 (rerank missing)",
                 " / ".join(f"{m[k]:.4f}" for k in ("bm25_plain", "dense_plain", "rrf_plain", "convex")), "1")
        b = d["best_plain"]
        nums.add("mxbai Table I", f"{name} mxbai: best of the four available plain baselines = {b} ({m[b]:.4f}); hybrid minus best / dense minus best",
                 f"{d['hybrid_minus_best']['diff']:+.4f} [{d['hybrid_minus_best']['low']:+.4f}, {d['hybrid_minus_best']['high']:+.4f}] / "
                 f"{d['dense_minus_best']['diff']:+.4f} [{d['dense_minus_best']['low']:+.4f}, {d['dense_minus_best']['high']:+.4f}]", "1")
    parts.append(table(["Queries", "Emb.", "n", "DocMind dense", "DocMind BM25", "DocMind hybrid", "Δ hybrid − dense [95% CI]", "Plain BM25", "Plain dense",
                        "Plain RRF", "Plain convex", "Plain rerank"], rows))
    parts.append("### What is missing")
    rerankers = "; ".join(f"{n}: saved plain.reranker = {load(path)['plain'].get('reranker')}, rerank list stored: {'rerank' in load(path)['summary']['per_query_ndcg']}"
                          for (n, _), path in NEW.items())
    parts.append("The **Rerank column cannot be filled** for the new mxbai train / dev rows: the round-five mxbai SciFact-train and NFCorpus-dev sweeps were "
                 "run without the cross-encoder (" + rerankers + "), and the older mxbai sweeps that do carry `rerank` cover only the SciFact and NFCorpus "
                 "test queries, not the 809 train / 324 dev queries. Filling it would need a new cross-encoder pass (CPU) over these sweeps' top-50 RRF "
                 "candidates, which this task does not run. Consequence: \"best plain baseline\" for these two rows is the best of BM25 / dense / RRF / "
                 "convex, and the row-best bold in Table I could change if a rerank value were added (for nomic on SciFact train the rerank value was "
                 "0.715, not the best; for minilm it was the best).")
    parts.append("Best plain baseline per new row (descriptive; chosen after seeing the evaluation numbers):")
    rows = []
    for name, (d, _) in new_data.items():
        b = d["best_plain"]
        hb = d["hybrid_minus_best"]
        rows.append([name, dict((k, n) for n, k in PLAIN_COLS)[b], f"{d['means'][b]:.4f}", f"{d['means']['hybrid_no_floor'] - d['means'][b]:+.4f}",
                     f"{hb['diff']:+.4f} [{hb['low']:+.4f}, {hb['high']:+.4f}]"])
    parts.append(table(["Queries", "Best available plain baseline", "nDCG@10", "Hybrid − best (point)", "Hybrid − best [95% CI]"], rows))

    parts.append("## 2. Reproduction rows (existing nomic / minilm train / dev rows of Table I, same function)")
    parts.append("The same code applied to the existing sweeps behind the paper's Table I rows; compare with the paper's rows (SciFact train: nomic 0.710 / "
                 "0.580 / 0.728, +0.018 [0.004, 0.033]; minilm 0.662 / 0.580 / 0.697, +0.035 [0.021, 0.050]; NFCorpus dev: nomic 0.302 / 0.250 / 0.313 "
                 "+0.010; minilm 0.267 / 0.250 / 0.303, +0.036).")
    rows = []
    for (name, emb), path in ref.items():
        d = table1_data(load(path), path)
        rows.append([name, *row_cells(emb, d)])
    parts.append(table(["Queries", "Emb.", "n", "DocMind dense", "DocMind BM25", "DocMind hybrid", "Δ hybrid − dense [95% CI]", "Plain BM25", "Plain dense",
                        "Plain RRF", "Plain convex", "Plain rerank"], rows))
    nums.write()
    OUT7.mkdir(exist_ok=True)
    (OUT7 / MD).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT7 / MD)


if __name__ == "__main__":
    sys.exit(main())
