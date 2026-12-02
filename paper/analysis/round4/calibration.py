"""Offline floor selection and resampling using saved rankings and local BEIR qrels."""

import csv
import json
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[2]
ROOT = PAPER.parent
RESULTS = PAPER / "results"
OUT = Path(__file__).resolve().parent / "out"
sys.path.insert(0, str(ROOT))
from evaluation.public import ndcg_at_k

SEED = 20261125
BASE = "hybrid_no_floor"
FLOORS = ("none", "0.35", "0.40", "0.45", "0.50", "0.55", "0.60", "0.65", "0.70")
CONFIGS = (BASE, *(f"floor_{floor}" for floor in FLOORS[1:]))
EMBEDDINGS = {
    "nomic": "nomic-embed-text-latest",
    "minilm": "all-minilm-latest",
    "mxbai": "mxbai-embed-large-latest",
    "nomic+pfx": "nomic-embed-text-latest",
}
DIRECTIONS = (
    ("scifact", "train", "test", 300, tuple(EMBEDDINGS)),
    ("nfcorpus", "dev", "test", 323, tuple(EMBEDDINGS)),
    ("scifact", "test", "train", 809, ("nomic", "minilm")),
    ("nfcorpus", "train", "dev", 324, ("nomic", "minilm")),
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sweep(dataset, split, embedding):
    stem = dataset if split == "test" else f"{dataset}-{split}"
    variant = {"nomic+pfx": "prefix", "mxbai": "plain"}.get(embedding, "plain-kw2")
    return RESULTS / f"sweep-{stem}-{EMBEDDINGS[embedding]}-{variant}.json"


@cache
def qrels(dataset, split):
    path = ROOT / "data" / "benchmarks" / dataset / "qrels" / f"{split}.tsv"
    grades = defaultdict(dict)
    with path.open(encoding="utf-8") as source:
        rows = csv.reader(source, delimiter="\t")
        next(rows)
        for query, doc, grade in rows:
            if int(grade) > 0:
                grades[query][doc] = int(grade)
    return dict(grades)


def saved_rows(path, data, group, count, configs, grades=None):
    rows = data.get("rows", {}).get(group, {})
    if len(rows) != count:
        detail = ""
        if grades is not None and len(grades) == count:
            detail = f"; missing query IDs {sorted(grades.keys() - rows.keys())}"
        raise ValueError(f"{path.name} rows.{group}: expected {count} queries, found {len(rows)}{detail}")
    missing = [(qid, config) for qid, row in rows.items() for config in configs if config not in row]
    if missing:
        raise ValueError(f"{path.name} rows.{group}: missing (query ID, ranking) {missing}")
    if grades is not None and (unjudged := rows.keys() - grades.keys()):
        raise ValueError(f"{path.name} rows.{group}: missing qrels for {sorted(unjudged)}")
    return rows


def ndcg(rows, grades, config):
    return np.array([ndcg_at_k(row[config], grades[qid], 10) for qid, row in rows.items()])


def metrics(rows, grades):
    scores = np.column_stack([ndcg(rows, grades, config) for config in CONFIGS])
    # All qrels loaded here have positive grades, so positive nDCG is equivalent to a hit.
    empty = np.array([[not row[config] for config in CONFIGS] for row in rows.values()])
    return scores, scores > 0, empty


def choose(scores, hits, empty, indices):
    size = indices.shape[-1]
    hit_counts = hits[indices].sum(axis=-2)
    qualified = 100 * hit_counts >= 98 * hit_counts[..., :1]
    paired_delta = scores - scores[:, :1]
    newly_empty = empty & ~empty[:, :1]
    bounded = (paired_delta[indices].sum(axis=-2) >= -0.01 * size - 1e-12) & (
        newly_empty[indices].sum(axis=-2) <= 2
    )
    order = np.arange(len(CONFIGS))
    return (qualified * order).max(axis=-1), (qualified * bounded * order).max(axis=-1)


def bootstrap_means(delta, draws=10_000):
    rng = np.random.default_rng(SEED)
    return np.concatenate([
        delta[rng.integers(len(delta), size=(size, len(delta)))].mean(axis=1)
        for size in [1000] * (draws // 1000) + ([draws % 1000] if draws % 1000 else [])
    ])


def frequencies(picks):
    counts = np.bincount(picks, minlength=len(FLOORS))
    assert counts.sum() == 5000
    return [f"{count / 5000:.2%}" for count in counts]


def analyze():
    main = [
        "# Quality-bounded calibration", "",
        "The highest tested floor must retain at least 98% of baseline calibration hits, lose at most "
        "0.01 mean calibration nDCG@10, and turn at most two previously nonempty answerable lists "
        "into empty lists. If no floor qualifies, use the no-floor hybrid.",
        "",
        "Rankings come from the saved sweeps and relevance grades from local BEIR qrels. "
        "Each calibration sample has 100 queries. Evaluation differences are floor minus no floor. "
        "Intervals use 10,000 paired query bootstrap resamples with the selected floor held fixed. "
        "Selection stability uses 5,000 calibration bootstrap resamples of 100 draws with replacement. "
        f"The seed is {SEED}.", "",
        "| Calibration → evaluation | Embedding | Eval n | Old f* | New f* | "
        "Eval nDCG@10 | Δ [95% CI] | Eval Hit@10 count | Eval empty count | "
        "FiQA empty at new f* | Calibration Δ | Calibration newly empty | Old eval Δ |",
        "|---|---|---:|---:|---:|---|---|---|---|---|---:|---:|---:|",
    ]
    stability = [
        "| Calibration → evaluation | Embedding | Rule | " + " | ".join(FLOORS) + " |",
        "|---|---|---|" + "---:|" * len(FLOORS),
    ]
    skipped = []
    for dataset, cal_split, eval_split, size, embeddings in DIRECTIONS:
        direction = f"{dataset} {cal_split} → {eval_split}"
        for embedding in embeddings:
            path = sweep(dataset, eval_split, embedding)
            try:
                data = load(path)
                scores, hits, empty = {}, {}, {}
                for group, split, n in (("calib", cal_split, 100), ("test", eval_split, size)):
                    grades = qrels(dataset, split)
                    rows = saved_rows(path, data, group, n, CONFIGS, grades)
                    scores[group], hits[group], empty[group] = metrics(rows, grades)
                off = saved_rows(path, data, "offtopic", 300, CONFIGS)
            except (FileNotFoundError, ValueError) as error:
                skipped.append(f"- {direction}, {embedding} — {error}")
                continue
            cal = scores["calib"], hits["calib"], empty["calib"]
            old, new = choose(*cal, np.arange(100))
            assert (None if not old else float(FLOORS[old])) == data["summary"]["calibrated_floor"]
            for column, config in enumerate(CONFIGS):
                np.testing.assert_allclose(
                    scores["test"][:, column], data["summary"]["per_query_ndcg"][config], rtol=0, atol=1e-13,
                )
            indices = np.random.default_rng(SEED).integers(100, size=(5000, 100))
            for rule, picks in zip(("old", "new"), choose(*cal, indices), strict=True):
                stability.append(f"| {direction} | {embedding} | {rule} | " + " | ".join(frequencies(picks)) + " |")
            mean = scores["test"].mean(axis=0)
            delta = scores["test"][:, new] - scores["test"][:, 0]
            lo, hi = np.percentile(bootstrap_means(delta), [2.5, 97.5])
            eval_hits, eval_empty = hits["test"].sum(axis=0), empty["test"].sum(axis=0)
            cal_delta = (cal[0][:, new] - cal[0][:, 0]).mean()
            cal_new_empty = np.count_nonzero(cal[2][:, new] & ~cal[2][:, 0])
            rejected = sum(not row[CONFIGS[new]] for row in off.values())
            main.append(
                f"| {direction} | {embedding} | {size} | {FLOORS[old]} | {FLOORS[new]} | "
                f"{mean[0]:.6f} → {mean[new]:.6f} | {delta.mean():+.6f} [{lo:+.6f}, {hi:+.6f}] | "
                f"{eval_hits[0]} → {eval_hits[new]} | {eval_empty[0]} → {eval_empty[new]} | "
                f"{rejected}/300 ({rejected / 300:.2%}) | {cal_delta:+.6f} | {cal_new_empty} | "
                f"{mean[old]-mean[0]:+.6f} |"
            )

    draws_table = [
        "| Embedding | Old rule losing >0.01 on test | New rule losing >0.01 on test |",
        "|---|---:|---:|",
    ]
    draw_stability = ["| Embedding | Rule | " + " | ".join(FLOORS) + " |", "|---|---|" + "---:|" * len(FLOORS)]
    for embedding in ("nomic", "minilm"):
        try:
            splits = {}
            for split, size in (("train", 809), ("test", 300)):
                path = sweep("scifact", split, embedding)
                grades = qrels("scifact", split)
                rows = saved_rows(path, load(path), "test", size, CONFIGS, grades)
                splits[split] = metrics(dict(sorted(rows.items())), grades)
        except (FileNotFoundError, ValueError) as error:
            skipped.append(f"- SciFact 809-query draws, {embedding} — {error}")
            continue
        rng = np.random.default_rng(SEED)
        indices = np.stack([rng.choice(809, 100, replace=False) for _ in range(5000)])
        assert all(len(set(row)) == 100 for row in indices)
        test_scores = splits["test"][0]
        test_delta = (test_scores - test_scores[:, :1]).mean(axis=0)
        losses = []
        for rule, picks in zip(("old", "new"), choose(*splits["train"], indices), strict=True):
            count = np.count_nonzero(test_delta[picks] < -0.01)
            losses.append(f"{count}/5000 ({count / 5000:.2%})")
            draw_stability.append(f"| {embedding} | {rule} | " + " | ".join(frequencies(picks)) + " |")
        draws_table.append(f"| {embedding} | " + " | ".join(losses) + " |")

    lines = main + ["", "## Calibration bootstrap selection shares", ""] + stability + [
        "", "## SciFact training draws", "",
        "Both rules used the same 5,000 samples of 100 distinct query IDs from the 809 training queries. "
        "The sampling pool was ordered by query ID. The loss threshold was applied to the mean "
        "paired difference on the fixed 300-query test split.",
        "",
    ] + draws_table + ["", *draw_stability, "", "## Coverage", ""]
    lines += skipped or ["All 12 calibration rows and both 809-query analyses had the required inputs."]
    lines += [
        "", "The 809-query analysis follows the paper's Nomic and MiniLM comparison. "
        "No 809-query SciFact train sweep was saved for Mxbai or Nomic with task prefixes. "
        "Their 100-query calibration samples were available for the table above.",
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    analyze()
