"""Shared helpers for the round-five offline analyses (reads saved sweeps and qrels only)."""

import csv
import json
import math
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
ROOT = PAPER.parent
RESULTS = PAPER / "results"
R4 = RESULTS / "round4"
OUT = HERE / "out"
sys.path.insert(0, str(ROOT))
from evaluation.public import ndcg_at_k  # noqa: E402

SEED = 20261125
RESAMPLES = 10_000
CUTOFF = 0.3
GRID = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
FLOORS = ("none", *(f"{g:.2f}" for g in GRID))
CONFIGS = ("hybrid_no_floor", *(f"floor_{g:.2f}" for g in GRID))
COLLECTIONS = ("scifact", "nfcorpus", "scidocs")
EMBEDDERS = {"nomic": "nomic-embed-text", "minilm": "all-minilm"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def round4_path(dataset, embedder):
    plain = "-plain" if dataset == "scidocs" else ""
    return R4 / f"sweep-{dataset}-{EMBEDDERS[embedder]}-latest{plain}-round4-refill.json"


def history_path(dataset, embedder, kind=""):
    """Historical (paper) sweep; kind '' = main test sweep, 'train'/'dev' = the extra split sweeps."""
    stem = dataset if not kind else f"{dataset}-{kind}"
    return RESULTS / f"sweep-{stem}-{EMBEDDERS[embedder]}-latest-plain-kw2.json"


def calibration_qrel_split(payload):
    split = payload["calibration_split"]
    return "test" if split.startswith("test") else split


def draws(n, resamples=RESAMPLES):
    return np.random.default_rng(SEED).integers(n, size=(resamples, n), dtype=np.int32)


def ci(values, indices):
    """Mean and 95% percentile interval of the resampled mean (round-four style)."""
    values = np.asarray(values, dtype=float)
    lo, hi = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def matched_threshold(scores, target):
    """Highest observed cutoff retaining at least ``target`` queries, ties intact (round-four rule)."""
    ordered = sorted(scores, reverse=True)
    return float(ordered[target - 1]) if target else math.nextafter(float(ordered[0]), math.inf)


def pct(count, total):
    return f"{count}/{total} ({count / total:.1%})"


def fmt_ci(triple, digits=4, signed=False, scale=1.0):
    mean, lo, hi = (value * scale for value in triple)
    sign = "+" if signed else ""
    return f"{mean:{sign}.{digits}f} [{lo:{sign}.{digits}f}, {hi:{sign}.{digits}f}]"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def header(script, inputs, title):
    lines = [f"# {title}", "", f"Produced by `paper/analysis/round5/{script}`. Every number below is computed by that script.", "",
             "Input files:"]
    lines += [f"- `{path}`" for path in inputs]
    return "\n".join(lines) + "\n"


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()
