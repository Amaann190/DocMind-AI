"""Shared helpers of the round-seven offline analyses (saved results only; no model and no network).

Reuses the round-five / round-six analysis code (`lib5`, `common5`, `sufficiency_gate`, `endtoend6`) by path insertion. Also holds the
number registry: every script registers the numbers the paper copies (`Numbers.add`) and `summary7.py` turns the registries into SUMMARY.md.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
for sub in ("round5", "round6"):
    sys.path.insert(0, str(ANALYSIS / sub))

import numpy as np  # noqa: E402

import lib5  # noqa: E402
from common5 import (  # noqa: E402
    CONFIGS, EMBEDDERS, GRID, RESAMPLES, RESULTS, ROOT, SEED, calibration_qrel_split, ci, draws, history_path, load, qrels, rel, table,
)
from endtoend6 import holm, mcnemar  # noqa: E402
from evaluation import stats  # noqa: E402
from gates_symmetric import Group, calibrate_doc_grid  # noqa: E402

OUT7 = HERE / "out"
R5 = RESULTS / "round5"
R6 = RESULTS / "round6"
R7 = RESULTS / "round7"
CHAT_MODELS = ("llama3:latest", "qwen2.5:7b", "llama3.2:3b")
MODEL_TAGS = {"llama3:latest": "llama3-latest", "qwen2.5:7b": "qwen2.5-7b", "llama3.2:3b": "llama3.2-3b"}
ALPHA = 0.05
PY = '"/c/Program Files/LibreOffice/program/python.exe"'
RUN_PREFIX = ('export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" '
              'OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8')


def run_command(script):
    """One command (from the repo root) that reruns ``script``."""
    return f"{RUN_PREFIX}; {PY} paper/analysis/round7/{script}"


def header7(script, inputs, title, extra=""):
    lines = [f"# {title}", "", f"Produced by `paper/analysis/round7/{script}`. Every number below is computed by that script from saved results.",
             "", "Rerun from the repository root (Git Bash):", "", "```", run_command(script) + (f" {extra}" if extra else ""), "```", "",
             "Input files:"]
    lines += [f"- `{p}`" for p in inputs]
    return "\n".join(lines) + "\n"


def wilson_cell(k, n):
    lo, hi = stats.wilson(int(k), int(n))
    return f"{k}/{n} = {k / n:.1%} [{lo:.1%}, {hi:.1%}]"


def fmt_p(p):
    return f"{p:.4f}" if p >= 0.0001 else "<0.0001"


def mcnemar_row(first, second):
    """McNemar on {id: bool} flags: (only first, only second, n paired, exact p)."""
    return mcnemar(first, second)


class Numbers:
    """Registry of paper numbers: (topic, label, value text, source md, section)."""

    def __init__(self, script, md):
        self.script, self.md, self.items = script, md, []

    def add(self, topic, label, value, section):
        self.items.append({"topic": topic, "label": label, "value": str(value), "md": self.md, "section": section})

    def write(self):
        OUT7.mkdir(exist_ok=True)
        (OUT7 / f"numbers_{self.script}.json").write_text(json.dumps(self.items, indent=1, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------- run objects for sweeps outside round5/

class Run7(lib5.Run5):
    """`lib5.Run5` for an arbitrary sweep path (FiQA as the main collection): no `fiqa_train` group is required, the off-topic
    group keeps its saved key `offtopic` but is labelled by what it holds."""

    def __init__(self, dataset, embedder, path, offtopic_label):
        from calibration_robustness import choose as choose_floors, metrics as list_metrics
        self.dataset, self.embedder = dataset, embedder
        self.name = f"{dataset} / {embedder}"
        self.path = Path(path)
        payload = load(self.path)
        self.payload = payload
        rows = payload["rows"]
        self.rows = rows
        self.test = Group(rows["test"], qrels(dataset, "test"))
        self.calib = Group(rows["calib"], qrels(dataset, calibration_qrel_split(payload)))
        self.fiqa = Group(rows["offtopic"])  # the sweep's off-topic group (SciFact claims for the FiQA collection)
        self.neg_keys = ["offtopic"] + [k for k in rows if k.startswith("neg_")]
        self.negs = {k: (self.fiqa if k == "offtopic" else Group(rows[k])) for k in self.neg_keys}
        self.test_idx, self.fiqa_idx = draws(self.test.n), draws(self.fiqa.n)
        self.saved_floor = payload["summary"]["calibrated_floor"]
        self.neg_idx = {k: (self.fiqa_idx if k == "offtopic" else draws(g.n)) for k, g in self.negs.items()}
        self.labels = [offtopic_label if k == "offtopic" else lib5.neg_label(k) for k in self.neg_keys]
        hit, bounded = choose_floors(*list_metrics(rows["calib"], self.calib_grades), np.arange(self.calib.n))
        self.hit_floor = None if int(hit) == 0 else GRID[int(hit) - 1]
        self.bounded_floor = None if int(bounded) == 0 else GRID[int(bounded) - 1]
        assert self.hit_floor == self.saved_floor == calibrate_doc_grid(self)[0], (self.name, self.hit_floor, self.saved_floor)


def patch_round5_path(path_fn):
    """Make `lib5.Run5` (used by `sufficiency_gate.Analysis`) read sweeps through ``path_fn(dataset, embedder)``."""
    lib5.round5_path = path_fn


def fiqa_sweep_path(embedder, plain=False):
    return R7 / f"sweep-fiqa-{EMBEDDERS[embedder]}-latest{'-plain' if plain else ''}-round4-refill.json"


def md_rows(text):
    """All markdown table rows of ``text`` as (heading stack, cells)."""
    heading, out = [], []
    for line in text.splitlines():
        m = re.match(r"^(#+) (.*)", line)
        if m:
            level = len(m.group(1))
            heading = heading[:level - 1] + [m.group(2)]
        elif line.startswith("| ") and not line.startswith("|---"):
            out.append((list(heading), [c.strip() for c in line.strip().strip("|").split("|")]))
    return out


# ----------------------------------------------------------------------------- sufficiency analysis around an injected run

def analysis_with_run(dataset, records, run):
    """`sufficiency_gate.Analysis` for a run that is not a round-five sweep (same alignment and checks, no partial mode)."""
    from sufficiency_gate import NEAR_TOPIC, Analysis, logodds
    a = Analysis.__new__(Analysis)
    a.dataset, a.records, a.partial = dataset, records, False
    a.run = run
    a.by_group = {}
    for rec in records:
        a.by_group.setdefault(rec["group"], {})[rec["id"]] = rec
    wanted = {"test": list(run.rows["test"]), "calib": list(run.rows["calib"]),
              **{k: list(run.rows[k]) for k in run.neg_keys if k != "offtopic"}, "offtopic": list(run.rows["offtopic"]),
              NEAR_TOPIC: list(run.rows["test"])}
    a.missing = {g: sum(i not in a.by_group.get(g, {}) for i in ids) for g, ids in wanted.items()}
    a.complete = not any(a.missing.values())
    a.ids = {g: [i for i in ids if i in a.by_group.get(g, {})] for g, ids in wanted.items()}
    a.scores = {g: np.array([logodds(a.by_group[g][i]["p_yes"]) for i in ids], float) for g, ids in a.ids.items()}
    return a


def sufficiency_parts(analyses, label="sufficiency (log-odds)"):
    """Markdown parts (latency, diagnostics, sections A-D as in `round5/sufficiency_gate.py`) and a structured result per analysis.

    The result holds the 98% Hit@10-rule threshold on the 100 calibration queries, the calibrated gate's counts (kept, nDCG delta,
    rejection per negative group, near-topic) and the AUROCs against every negative group.
    """
    from sufficiency_gate import complement_rows, diagnostic_rows, latency_rows
    parts = []
    lat, total = latency_rows(analyses)
    parts.append("## Latency (Ollama call per query, from the saved `latency_ms`)")
    parts.append("Queries with no documents (no model call) are counted under 'No call'; mean and median are over queries with a call, in seconds per "
                 "query, total in minutes. The first query of each file includes model loading; means include pauses of the shared laptop.")
    parts.append(table(["Collection", "Group", "Queries", "Model calls", "No call", "Mean s/query", "Median s/query", "Total min"], lat))
    if total:
        parts.append(f"All groups: {len(total)} model calls, mean {np.mean(total) / 1000:.2f} s, median {np.median(total) / 1000:.2f} s, "
                     f"total {np.sum(total) / 3.6e6:.2f} h.")
    parts.append("## Score diagnostics (saturation and ties)")
    parts.append(table(["Collection", "Group", "Queries", "Scored", "Median p_yes", "p >= 0.5", "p >= 0.99", "p <= 0.01", "Clipped", "Distinct", "Sources"],
                       diagnostic_rows(analyses)))
    runs = [a.run for a in analyses]
    scorers = {a.run.name: a.scorer() for a in analyses}
    thresholds = {a.run.name: lib5.calibrate_score(scorers[a.run.name]["calib"], a.run.calib.rrf_hit) for a in analyses}
    parts += lib5.scorer_sections(runs, scorers, label, thresholds)
    parts.append("## D. Complement check: max similarity, sufficiency and their rank average")
    parts.append("AUROC of the answerable evaluation queries (positive) against the hardest negatives; 'rank average' = mean of the two scores' pooled ranks, "
                 "then AUROC (no fitting, no threshold). Near-topic uses the same queries on both sides.")
    parts.append(table(["Collection", "Negative group", "Negatives", "AUROC max dense similarity", "AUROC sufficiency", "AUROC rank average"],
                       complement_rows(analyses)))
    info = {}
    for a in analyses:
        run, s = a.run, scorers[a.run.name]
        t = thresholds[run.name][0]
        gate = lib5.score_gate(run, t, label, s)
        summary = lib5.summarize(run, gate)
        info[a.dataset] = {"threshold": t, "ref": thresholds[run.name][1], "got": thresholds[run.name][2], "summary": summary, "run": run,
                           "auroc": {lab: lib5.auroc(s["test"], s["negs"][k]) for k, lab in zip(run.neg_keys, run.labels)},
                           "auroc_near": lib5.auroc(s["test"], s["near"]) if s["near"] is not None else None,
                           "median_p_test": float(np.median([a.by_group["test"][i]["p_yes"] for i in a.ids["test"] if a.by_group["test"][i]["p_yes"] is not None])),
                           "scorer": s}
    return parts, info


# ----------------------------------------------------------------------------- earlier gate rows (parsed from the committed md outputs)

def md_tables(text):
    """[(heading stack, header cells, [row cells])] of every markdown table in ``text``."""
    lines, heading, tables, i = text.splitlines(), [], [], 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^(#+) (.*)", line)
        if m:
            heading = heading[:len(m.group(1)) - 1] + [m.group(2)]
        elif line.startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|---"):
            cells = lambda s: [c.strip() for c in s.strip().strip("|").split("|")]  # noqa: E731
            header, rows, i = cells(line), [], i + 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(cells(lines[i]))
                i += 1
            tables.append((list(heading), header, rows))
            continue
        i += 1
    return tables


def parse_kn(cell):
    """(k, n) from 'k/n = 12.3% [..]' or 'k/n (12.3%)'; None for n/a."""
    m = re.match(r"^(\d+)/(\d+)", cell)
    return (int(m.group(1)), int(m.group(2))) if m else None


def gate_rows_from_text(source, text):
    """Rows (source, section, run, gate, kept (k, n), near-topic (k, n)) of the tables of ``text`` that have 'Answerable kept' and
    'Near-topic rejected' columns (the round-five lib5 format)."""
    rows = []
    for heading, header, body in md_tables(text):
        if "Answerable kept" not in header or "Near-topic rejected" not in header:
            continue
        section = next((h for h in reversed(heading) if re.match(r"^(\d\.|[A-D]\.)", h)), heading[0] if heading else "")
        run = next((h for h in reversed(heading) if "/" in h and ("nomic" in h or "minilm" in h)), "")
        run = re.sub(r" \(retention.*", "", run)
        for cells in body:
            rows.append((source, section, run, cells[0], parse_kn(cells[header.index("Answerable kept")]),
                         parse_kn(cells[header.index("Near-topic rejected")])))
    return rows


def earlier_gate_rows():
    """Rows of every calibrated / matched gate in the round-5 / round-6 outputs with an 'Answerable kept' and a 'Near-topic rejected'
    column, plus the near-topic columns of `gates_symmetric.md` (no retention column there: kept None)."""
    base = ANALYSIS / "round5" / "out"
    files = [("round5/out/negatives.md", base / "negatives.md"), ("round5/out/classifier.md", base / "classifier.md"),
             ("round5/out/cross_encoder_gate.md", base / "cross_encoder_gate.md"), ("round5/out/sufficiency_gate.md", base / "sufficiency_gate.md"),
             ("round6/out/sufficiency_gate-llama3.1-8b.md", ANALYSIS / "round6" / "out" / "sufficiency_gate-llama3.1-8b.md")]
    rows = []
    for name, path in files:
        rows += gate_rows_from_text(name, path.read_text(encoding="utf-8"))
    gs = (base / "gates_symmetric.md").read_text(encoding="utf-8")
    for heading, header, body in md_tables(gs):
        if "Near-topic rejected DocMind" not in header:
            continue
        section = next((h for h in heading if re.match(r"^\d\.", h)), heading[0] if heading else "")
        for cells in body:
            for col, gate in (("Near-topic rejected DocMind", "DocMind floor"), ("Near-topic rejected max-sim", "max-sim")):
                rows.append(("round5/out/gates_symmetric.md", section, cells[0], f"{gate} ({cells[1]})", None, parse_kn(cells[header.index(col)])))
    return rows


# ----------------------------------------------------------------------------- Table I rows (nDCG@10 of DocMind channels and plain baselines)

DOCMIND_COLS = (("Dense", "vector_only"), ("BM25", "bm25_only"), ("Hybrid", "hybrid_no_floor"))
PLAIN_COLS = (("BM25", "bm25_plain"), ("Dense", "dense_plain"), ("RRF", "rrf_plain"), ("Convex", "convex"), ("Rerank", "rerank"))


def table1_data(payload, path):
    """Per-query nDCG@10 of every list in a sweep payload (recomputed from the saved lists and asserted equal to the saved
    `per_query_ndcg`), the Table I means, the paired bootstrap of hybrid - DocMind dense exactly as the sweep saved it
    (`evaluation.stats.paired_bootstrap`, seed 7; asserted equal to the saved `paired` entry) and further paired contrasts."""
    from common5 import ndcg_at_k
    rows, summary = payload["rows"]["test"], payload["summary"]
    grades = qrels(payload["dataset"], payload.get("split", "test"))
    per = {}
    for key in [k for _, k in DOCMIND_COLS + PLAIN_COLS]:
        saved = summary["per_query_ndcg"].get(key)
        if saved is None:
            continue
        recomputed = np.array([ndcg_at_k(r[key], grades[q], 10) for q, r in rows.items()])
        np.testing.assert_allclose(recomputed, np.array(saved), rtol=0, atol=1e-12)
        per[key] = recomputed
    means = {k: float(v.mean()) for k, v in per.items()}
    pb = stats.paired_bootstrap(list(per["hybrid_no_floor"]), list(per["vector_only"]))
    saved_pb = summary["paired"]["hybrid_no_floor vs vector_only"]
    assert abs(pb["diff"] - saved_pb["diff"]) < 1e-12 and abs(pb["low"] - saved_pb["low"]) < 1e-12 and abs(pb["high"] - saved_pb["high"]) < 1e-12
    plain = {k: v for k, v in means.items() if k in [p for _, p in PLAIN_COLS]}
    best = max(plain, key=plain.get) if plain else None
    out = {"n": len(rows), "means": means, "per": per, "hybrid_minus_dense": pb, "best_plain": best, "path": rel(path),
           "alpha": (payload.get("plain") or {}).get("alpha")}
    if best is not None:
        out["hybrid_minus_best"] = stats.paired_bootstrap(list(per["hybrid_no_floor"]), list(per[best]))
        out["dense_minus_best"] = stats.paired_bootstrap(list(per["vector_only"]), list(per[best]))
    return out
