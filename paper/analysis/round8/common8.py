"""Shared helpers of the round-eight offline analyses (saved results only; no model call, no network).

Reuses the round-five / six / seven analysis code by path insertion (`common7` pulls in `lib5`, `common5`, `gates_symmetric`, `sufficiency_gate`,
`endtoend6`). Holds the round-eight paths, the number registry (every script registers the numbers the paper may copy with
`Numbers.add`; `summary8.py` turns the registries into SUMMARY.md) and the exact-test helpers.
"""

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path.insert(0, str(ANALYSIS / "round7"))

import numpy as np  # noqa: E402

import common7  # noqa: E402,F401  (puts round5 / round6 on the path)
from common5 import SEED, calibration_qrel_split, ci, draws, ndcg_at_k  # noqa: E402,F401
from common7 import (  # noqa: E402,F401
    CHAT_MODELS, GRID, R5, R6, R7, RESULTS, ROOT, Run7, analysis_with_run, fiqa_sweep_path, fmt_p, holm, lib5, load, mcnemar, patch_round5_path, qrels,
    rel, stats, table, wilson_cell,
)

OUT8 = HERE / "out"
R8 = RESULTS / "round8"
E7_MODELS = ("llama3:latest", "qwen2.5:7b", "llama3.2:3b", "qwen2.5:1.5b", "llama3.2:1b")
E7_TAGS = {"llama3:latest": "llama3-latest", "qwen2.5:7b": "qwen2.5-7b", "llama3.2:3b": "llama3.2-3b", "qwen2.5:1.5b": "qwen2.5-1.5b",
           "llama3.2:1b": "llama3.2-1b"}
COLLECTIONS = ("scifact", "nfcorpus", "scidocs", "fiqa")
PY = '"/c/Program Files/LibreOffice/program/python.exe"'
RUN_PREFIX = ('export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" '
              'OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8')
PENDING = "PENDING"


def run_command(script):
    """One command (from the repo root) that reruns ``script``."""
    return f"{RUN_PREFIX}; {PY} paper/analysis/round8/{script}"


def header8(script, inputs, title, extra=""):
    lines = [f"# {title}", "", f"Produced by `paper/analysis/round8/{script}`. Every number below is computed by that script from saved results.",
             "", "Rerun from the repository root (Git Bash):", "", "```", run_command(script) + (f" {extra}" if extra else ""), "```", "",
             "Input files:"]
    lines += [f"- `{p}`" for p in inputs]
    return "\n".join(lines) + "\n"


class Numbers:
    """Registry of paper numbers: (topic, label, value text, source md, section)."""

    def __init__(self, script, md, default_source=""):
        self.script, self.md, self.default_source, self.items = script, md, default_source, []

    def add(self, topic, label, value, section, source=""):
        self.items.append({"topic": topic, "label": label, "value": str(value), "md": self.md, "section": section, "source": source or self.default_source})

    def write(self):
        OUT8.mkdir(exist_ok=True)
        (OUT8 / f"numbers_{self.script}.json").write_text(json.dumps(self.items, indent=1, ensure_ascii=False), encoding="utf-8")


def write_md(name, parts):
    OUT8.mkdir(exist_ok=True)
    (OUT8 / name).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT8 / name)


def pct(k, n):
    return f"{k}/{n} ({k / n:.1%})" if n else f"{k}/0"


def exact_two_sided(blocked, other=0):
    """Exact two-sided McNemar p from discordant counts (independent of `stats`; used by the self-checks)."""
    n = blocked + other
    if n == 0:
        return 1.0
    k = min(blocked, other)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def holm_family(pvalues, family):
    """Holm step-down adjusted p-values over a pre-registered family size (missing tests count as p = 1 only through the family size)."""
    return holm(pvalues, family)


__all__ = [n for n in dir() if not n.startswith("_")]
