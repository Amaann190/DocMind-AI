"""Calibration-sample robustness of the floor-selection rules (offline, saved sweeps only).

Run from the repo root: python paper/analysis/round5/calibration_robustness.py
"""

import re

import numpy as np

from common5 import (
    COLLECTIONS, CONFIGS, EMBEDDERS, FLOORS, OUT, R4, RESULTS, ROOT, SEED, header, history_path, load, ndcg_at_k, qrels,
    rel, round4_path, table,
)

SCRIPT = "calibration_robustness.py"
DRAWS = 5000
SIZE = 100
ROUND4_MD = ROOT / "paper" / "analysis" / "round4" / "out" / "calibration.md"


def metrics(rows, grades):
    scores = np.column_stack([np.array([ndcg_at_k(r[c], grades[q], 10) for q, r in rows.items()]) for c in CONFIGS])
    empty = np.array([[not r[c] for c in CONFIGS] for r in rows.values()])
    return scores, scores > 0, empty


def choose(scores, hits, empty, indices):
    """Round-four rules. Returns (Hit@10 rule picks, quality-bounded rule picks) as indices into FLOORS."""
    size = indices.shape[-1]
    counts = hits[indices].sum(axis=-2)
    qualified = 100 * counts >= 98 * counts[..., :1]
    delta = scores - scores[:, :1]
    newly_empty = empty & ~empty[:, :1]
    bounded = (delta[indices].sum(axis=-2) >= -0.01 * size - 1e-12) & (newly_empty[indices].sum(axis=-2) <= 2)
    order = np.arange(len(CONFIGS))
    return (qualified * order).max(axis=-1), (qualified * bounded * order).max(axis=-1)


def shares(picks):
    counts = np.bincount(picks, minlength=len(FLOORS))
    return [f"{count / len(picks):.2%}" for count in counts]


class Setting:
    """One collection x embedder: calibration pool, evaluation set and the saved fixed calibration sample."""

    def __init__(self, dataset, embedder):
        self.dataset, self.embedder, self.name = dataset, embedder, f"{dataset} / {embedder}"
        if dataset == "scidocs":
            path = round4_path(dataset, embedder)
            payload = load(path)
            rows = payload["rows"]
            grades = qrels("scidocs", "test")
            pool_rows = dict(sorted({**rows["test"], **rows["calib"]}.items()))
            self.fixed_calib = metrics(rows["calib"], grades)
            self.fixed_eval = metrics(rows["test"], grades)
            self.pool = metrics(pool_rows, grades)
            self.pool_kind = "complement"
            self.fiqa = rows["offtopic"]
            self.inputs = [rel(path)]
            self.pool_desc = f"{len(pool_rows)} test queries (900 evaluation + 100 saved calibration); each draw's evaluation set is the other {len(pool_rows) - SIZE}"
        else:
            eval_split, pool_split = ("test", {"scifact": "train", "nfcorpus": "dev"}[dataset])
            main_path = history_path(dataset, embedder)
            pool_path = history_path(dataset, embedder, pool_split)
            main, pool = load(main_path), load(pool_path)
            self.fixed_calib = metrics(main["rows"]["calib"], qrels(dataset, main["calibration_split"]))
            self.fixed_eval = metrics(main["rows"]["test"], qrels(dataset, eval_split))
            pool_rows = dict(sorted(pool["rows"]["test"].items()))
            self.pool = metrics(pool_rows, qrels(dataset, pool_split))
            self.pool_kind = "fixed"
            self.fiqa = main["rows"]["offtopic"]
            self.inputs = [rel(main_path), rel(pool_path)]
            self.pool_desc = (f"{len(pool_rows)} {pool_split} queries; evaluation set fixed at the {self.fixed_eval[0].shape[0]} "
                              f"{eval_split} queries")
        self.fiqa_reject = np.array([sum(not r[c] for r in self.fiqa.values()) / len(self.fiqa) for c in CONFIGS])


def evaluate(setting, design):
    """Return {rule: dict} of pick shares and evaluation-loss / FiQA statistics for one sampling design."""
    rng = np.random.default_rng(SEED)
    if design == "bootstrap":  # round-four stability design: resample the fixed 100 calibration queries with replacement
        cal = setting.fixed_calib
        indices = rng.integers(SIZE, size=(DRAWS, SIZE))
        eval_delta = (setting.fixed_eval[0] - setting.fixed_eval[0][:, :1]).mean(axis=0)
        loss = np.broadcast_to(-eval_delta, (DRAWS, len(CONFIGS)))
    else:  # distinct random draws from the pool
        cal = setting.pool
        n = cal[0].shape[0]
        indices = np.stack([rng.choice(n, SIZE, replace=False) for _ in range(DRAWS)])
        assert all(len(set(row)) == SIZE for row in indices)
        if setting.pool_kind == "fixed":
            eval_delta = (setting.fixed_eval[0] - setting.fixed_eval[0][:, :1]).mean(axis=0)
            loss = np.broadcast_to(-eval_delta, (DRAWS, len(CONFIGS)))
        else:
            delta = cal[0] - cal[0][:, :1]
            loss = -(delta.sum(axis=0)[None, :] - delta[indices].sum(axis=1)) / (n - SIZE)
    picks = dict(zip(("Hit@10", "Quality-bounded"), choose(*cal, indices), strict=True))
    stats = {}
    for rule, pick in picks.items():
        chosen_loss = loss[np.arange(DRAWS), pick]
        fiqa = setting.fiqa_reject[pick]
        stats[rule] = {
            "shares": shares(pick),
            "count_loss": int((chosen_loss > 0.01).sum()),
            "loss": (float(np.median(chosen_loss)), *np.percentile(chosen_loss, [5, 95]), float(chosen_loss.mean())),
            "fiqa": (float(np.median(fiqa)), *np.percentile(fiqa, [5, 95]), float(fiqa.mean())),
            "picks": pick,
        }
    return stats


def parse_round4():
    text = ROUND4_MD.read_text(encoding="utf-8")
    boot_text, draw_text = text.split("## SciFact training draws")
    boot = {}
    for line in boot_text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 12 and cells[2] in ("old", "new") and cells[0].startswith(("scifact train", "nfcorpus dev")):
            boot[(cells[0].split()[0], cells[1], cells[2])] = cells[3:]
    draw_counts, draw_shares = {}, {}
    for line in draw_text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0] in EMBEDDERS and "/5000" in cells[1]:
            draw_counts[cells[0]] = cells[1:]
        if len(cells) == 11 and cells[0] in EMBEDDERS and cells[1] in ("old", "new"):
            draw_shares[(cells[0], cells[1])] = cells[2:]
    return boot, draw_counts, draw_shares


def fmt_stats(name, design, rule, s):
    lo = s["loss"]
    fq = s["fiqa"]
    return (
        [name, design, rule, *s["shares"]],
        [name, design, rule, f"{lo[0]:.4f}", f"{lo[1]:.4f} to {lo[2]:.4f}", f"{lo[3]:.4f}",
         f"{s['count_loss']}/{DRAWS} ({s['count_loss'] / DRAWS:.1%})", f"{fq[0]:.1%}", f"{fq[1]:.1%} to {fq[2]:.1%}",
         f"{fq[3]:.1%}"],
    )


def main():
    settings = [Setting(d, e) for d in COLLECTIONS for e in EMBEDDERS]
    results = {(s.name, design): evaluate(s, design) for s in settings for design in ("pool", "bootstrap")}
    share_head = ["Run", "Design", "Rule", *FLOORS]
    stat_head = ["Run", "Design", "Rule", "Median eval loss", "5th to 95th percentile", "Mean", "Draws with loss > 0.01",
                 "FiQA rejection median", "FiQA 5th to 95th", "FiQA mean"]
    sections = []
    for design, title, text in (
        ("pool", "A. Random calibration samples of 100 distinct queries from the pool",
         "SciFact: 809 train queries, evaluated on the fixed 300 test queries (the round-four 'training draws' design). "
         "NFCorpus: 324 dev queries, evaluated on the fixed 323 test queries (the NFCorpus dev-to-test direction; there is no "
         "saved larger NFCorpus pool). SciDocs: the 1,000 test queries (round four saved 100 as calibration sample and 900 as "
         "evaluation); each draw takes 100 of the 1,000 as calibration queries and evaluates on the remaining 900, because "
         "round four has no other SciDocs pool. Draws use `default_rng(20261125)` and `rng.choice(pool, 100, replace=False)` "
         "in sequence over a pool sorted by query ID, as round four's SciFact training draws."),
        ("bootstrap", "B. Round-four selection stability: bootstrap of the saved 100 calibration queries",
         "5,000 resamples with replacement of the run's saved 100 calibration queries "
         "(`default_rng(20261125).integers(100, (5000, 100))`), evaluated on the run's fixed evaluation set "
         "(SciFact 300 test, NFCorpus 323 test, SciDocs 900). This is the design behind round four's selection-share table."),
    ):
        share_rows, stat_rows = [], []
        for s in settings:
            for rule in ("Hit@10", "Quality-bounded"):
                a, b = fmt_stats(s.name, "pool" if design == "pool" else "bootstrap", rule, results[(s.name, design)][rule])
                share_rows.append(a)
                stat_rows.append(b)
        sections += [f"## {title}", text, "Share of draws choosing each floor:", table(share_head, share_rows),
                     "Evaluation nDCG@10 loss (no floor minus chosen floor; positive means the floor hurts) and FiQA rejection "
                     "(share of the 300 FiQA queries with an empty list) at the chosen floor:", table(stat_head, stat_rows)]

    # Reproduction check against round four's calibration.md
    boot_ref, count_ref, share_ref = parse_round4()
    checks, mismatches = [], 0
    for s in settings:
        if s.dataset == "scidocs":
            continue
        for rule, tag in (("Hit@10", "old"), ("Quality-bounded", "new")):
            mine = results[(s.name, "bootstrap")][rule]["shares"]
            ref = boot_ref.get((s.dataset, s.embedder, tag))
            ok = ref == mine
            mismatches += not ok
            checks.append([s.name, "bootstrap shares (round-four stability table)", tag, "match" if ok else f"MISMATCH {ref} vs {mine}"])
    for s in settings:
        if s.dataset != "scifact":
            continue
        for k, (rule, tag) in enumerate((("Hit@10", "old"), ("Quality-bounded", "new"))):
            r = results[(s.name, "pool")][rule]
            mine_count = f"{r['count_loss']}/{DRAWS} ({r['count_loss'] / DRAWS:.2%})"
            ok_c = count_ref[s.embedder][k] == mine_count
            ok_s = share_ref[(s.embedder, tag)] == r["shares"]
            mismatches += (not ok_c) + (not ok_s)
            checks.append([s.name, "809-query draws: share with test loss > 0.01", tag,
                           f"{mine_count} " + ("matches round four" if ok_c else f"MISMATCH (round four {count_ref[s.embedder][k]})")])
            checks.append([s.name, "809-query draws: floor shares", tag, "match" if ok_s else f"MISMATCH {share_ref[(s.embedder, tag)]} vs {r['shares']}"])
    sections += ["## C. Reproduction of round-four calibration.md",
                 f"Parsed from `{rel(ROUND4_MD)}` and compared cell by cell with this script's numbers for SciFact and NFCorpus "
                 f"(identical sampling code and seed; SciDocs has no round-four counterpart). Mismatches: {mismatches}.",
                 table(["Run", "Quantity", "Rule (round-four name)", "Result"], checks)]

    inputs = sorted({p for s in settings for p in s.inputs}) + [rel(ROUND4_MD), "data/benchmarks/<dataset>/qrels/*.tsv"]
    head = header(SCRIPT, inputs, "Calibration-sample robustness of the floor-selection rules")
    intro = (
        f"{DRAWS:,} calibration samples of {SIZE} queries per run and design, seed {SEED}. Rules (round four): **Hit@10 rule** = highest "
        "floor whose calibration Hit@10 is at least 98% of the no-floor hybrid's; **quality-bounded rule** = highest floor that also keeps "
        "the calibration mean nDCG@10 loss at most 0.01 and turns at most 2 answerable lists newly empty. If no floor qualifies the "
        "no-floor hybrid is used (column `none`). Loss is evaluation nDCG@10 of the no-floor hybrid minus that of the chosen floor, "
        "mean over evaluation queries; rankings are the saved `hybrid_no_floor` and `floor_*` lists. SciFact and NFCorpus use the "
        "historical paper sweeps (as round four's calibration.py, the only saved sweeps with the 809-query SciFact and 324-query NFCorpus "
        "pools; their `floor_*` lists are the app's 1-term rule); SciDocs uses the round-four sweep. Pools by collection: "
        + "; ".join(f"{s.name}: {s.pool_desc}" for s in settings if s.embedder == "nomic") + ".")
    (OUT).mkdir(exist_ok=True)
    (OUT / "calibration_robustness.md").write_text(head + "\n" + intro + "\n\n" + "\n\n".join(sections) + "\n", encoding="utf-8")
    print(OUT / "calibration_robustness.md", "mismatches:", mismatches)


if __name__ == "__main__":
    main()
