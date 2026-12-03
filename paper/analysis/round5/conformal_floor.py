"""Conformal risk control for the evidence floor (Angelopoulos et al., ICLR 2024), offline, saved sweeps only.

Run from the repo root: python paper/analysis/round5/conformal_floor.py
Same settings, pools, 5,000-draw resampling and seed as calibration_robustness.py (which this script imports and checks against).
The sweeps involved are the round-four sweeps (SciDocs) and the historical paper sweeps (SciFact/NFCorpus pools), exactly as there;
the round-five sweeps are not needed. `--embedders` selects embedders (default both; the files are the existing ones).
"""

import argparse

import numpy as np

from calibration_robustness import DRAWS, SIZE, Setting, choose, evaluate
from common5 import COLLECTIONS, EMBEDDERS, FLOORS, OUT, SEED, header, table

SCRIPT = "conformal_floor.py"
ALPHAS = (0.02, 0.05)
RULES = ("Hit@10 rule", "Quality-bounded rule", "CRC alpha=0.02", "CRC alpha=0.05")


def hit_loss(hits):
    """Per query and config: 1 if the no-floor hybrid had a Hit@10 and this config does not (0 for the no-floor config)."""
    return (hits[:, :1] & ~hits).astype(float)


def crc_pick(loss, indices, alpha):
    """Largest config index (0 = no floor) with n/(n+1) * mean loss + 1/(n+1) <= alpha; the no-floor config has loss 0."""
    n = indices.shape[-1]
    risk = loss[indices].mean(axis=-2)
    ok = (n / (n + 1)) * risk + 1 / (n + 1) <= alpha + 1e-12
    ok[..., 0] = True
    return (ok * np.arange(loss.shape[1])).max(axis=-1)


def draw_indices(setting, design):
    rng = np.random.default_rng(SEED)
    if design == "bootstrap":
        return rng.integers(SIZE, size=(DRAWS, SIZE))
    n = setting.pool[0].shape[0]
    return np.stack([rng.choice(n, SIZE, replace=False) for _ in range(DRAWS)])


def run_setting(setting, design):
    """Picks and evaluation losses (nDCG@10 and Hit@10) for the two round-four rules and the two CRC levels."""
    indices = draw_indices(setting, design)
    cal = setting.fixed_calib if design == "bootstrap" else setting.pool
    existing = evaluate(setting, design)
    ref_hit, ref_bounded = choose(*cal, indices)
    assert (existing["Hit@10"]["picks"] == ref_hit).all() and (existing["Quality-bounded"]["picks"] == ref_bounded).all()
    cal_loss = hit_loss(cal[1])
    picks = {"Hit@10 rule": ref_hit, "Quality-bounded rule": ref_bounded}
    for alpha in ALPHAS:
        picks[f"CRC alpha={alpha:.2f}"] = crc_pick(cal_loss, indices, alpha)
    ev_scores, ev_hits = setting.fixed_eval[0], setting.fixed_eval[1]
    if design == "bootstrap" or setting.pool_kind == "fixed":
        ndcg_loss = np.broadcast_to(-(ev_scores - ev_scores[:, :1]).mean(axis=0), (DRAWS, len(FLOORS)))
        hit_ev = np.broadcast_to(hit_loss(ev_hits).mean(axis=0), (DRAWS, len(FLOORS)))
    else:  # SciDocs pool design: evaluate on the pool queries left out of each draw
        n = cal[0].shape[0]
        delta = cal[0] - cal[0][:, :1]
        ndcg_loss = -(delta.sum(axis=0)[None, :] - delta[indices].sum(axis=1)) / (n - SIZE)
        hit_ev = (cal_loss.sum(axis=0)[None, :] - cal_loss[indices].sum(axis=1)) / (n - SIZE)
    out = {}
    rows = np.arange(DRAWS)
    for rule, pick in picks.items():
        nl, hl, fq = ndcg_loss[rows, pick], hit_ev[rows, pick], setting.fiqa_reject[pick]
        out[rule] = {"shares": np.bincount(pick, minlength=len(FLOORS)) / DRAWS, "nd": nl, "hit": hl, "fiqa": fq}
    # Monotonicity of the loss in f over the calibration pool (CRC assumes a monotone loss).
    violations = int((np.diff(cal_loss, axis=1) < -1e-12).any(axis=1).sum())
    return out, violations, cal[0].shape[0]


def percentile_triple(values):
    return float(np.median(values)), *np.percentile(values, [5, 95]), float(np.mean(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedders", default="minilm,nomic")
    parser.add_argument("--collections", default=",".join(COLLECTIONS))
    args = parser.parse_args()
    settings = []
    for e in args.embedders.split(","):
        for d in args.collections.split(","):
            try:
                settings.append(Setting(d, e))
            except FileNotFoundError as error:
                print("SKIP", d, e, error)
    share_head = ["Run", "Rule", *FLOORS]
    stat_head = ["Run", "Rule", "Eval nDCG@10 loss median", "5th to 95th", "Share of draws > 0.01", "Eval Hit@10 loss mean",
                 "Hit@10 loss 5th to 95th", "Share of draws with Hit@10 loss > 0.02", "> 0.05", "FiQA rejection median",
                 "FiQA 5th to 95th", "FiQA mean"]
    sections, headline = [], []
    results = {}
    for design in ("pool", "bootstrap"):
        share_rows, stat_rows = [], []
        for s in settings:
            res, violations, n = run_setting(s, design)
            results[(s.name, design)] = (res, violations, n)
            for rule in RULES:
                r = res[rule]
                share_rows.append([s.name, rule, *(f"{x:.2%}" for x in r["shares"])])
                nd, hl, fq = percentile_triple(r["nd"]), percentile_triple(r["hit"]), percentile_triple(r["fiqa"])
                stat_rows.append([s.name, rule, f"{nd[0]:.4f}", f"{nd[1]:.4f} to {nd[2]:.4f}", f"{(r['nd'] > 0.01).mean():.1%}",
                                  f"{hl[3]:.4f}", f"{hl[1]:.4f} to {hl[2]:.4f}", f"{(r['hit'] > 0.02 + 1e-12).mean():.1%}",
                                  f"{(r['hit'] > 0.05 + 1e-12).mean():.1%}", f"{fq[0]:.1%}", f"{fq[1]:.1%} to {fq[2]:.1%}",
                                  f"{fq[3]:.1%}"])
        title = ("A. Random calibration samples of 100 distinct queries from the pool" if design == "pool" else
                 "B. Bootstrap of the saved 100 calibration queries")
        text = ("Pools and evaluation sets exactly as in `calibration_robustness.py` design A (SciFact: 809 train queries, evaluated on the "
                "fixed 300 test queries; NFCorpus: 324 dev queries, evaluated on the fixed 323 test queries; SciDocs: the 1,000 test queries, "
                "each draw evaluated on the other 900)." if design == "pool" else
                "Exactly as `calibration_robustness.py` design B: 5,000 resamples with replacement of the saved 100 calibration queries, evaluated "
                "on the run's fixed evaluation set (not an exchangeable test draw, so the CRC guarantee does not apply; descriptive).")
        sections += [f"## {title}", text, "Share of draws choosing each floor (`none` = no floor, the loss of which is 0 by definition):",
                     table(share_head, share_rows),
                     "Evaluation losses and FiQA rejection at the chosen floor. nDCG@10 loss = no-floor hybrid minus chosen floor, mean over "
                     "evaluation queries; Hit@10 loss = share of evaluation queries where the no-floor hybrid had a Hit@10 and the chosen floor's "
                     "list does not (the CRC loss, averaged over evaluation queries); FiQA rejection = share of the 300 FiQA queries with an empty list:",
                     table(stat_head, stat_rows)]
        if design == "pool":
            for s in settings:
                res = results[(s.name, "pool")][0]
                headline.append([s.name, *(f"{res[r]['hit'].mean():.4f}" for r in RULES[2:]),
                                 *(f"{np.median(res[r]['nd']):.4f}" for r in RULES)])

    mono = [[s.name, f"{results[(s.name, 'pool')][1]} of {results[(s.name, 'pool')][2]}"] for s in settings]
    inputs = sorted({p for s in settings for p in s.inputs})
    intro = (
        f"**Conformal risk control.** For each floor f on the grid {{0.35, ..., 0.70}} the loss of a calibration query is 1 if the no-floor hybrid "
        "(`hybrid_no_floor`) had a Hit@10 (nDCG@10 > 0) and the list under floor f does not (an emptied list counts as dropped), else 0; "
        f"the loss of the no-floor config is 0. With n = {SIZE} calibration queries and empirical risk R̂(f), the rule picks the largest grid f with "
        "(n/(n+1))·R̂(f) + 1/(n+1) ≤ α, and falls back to no floor if none qualifies (Angelopoulos et al., ICLR 2024). With n = 100 this is "
        "(k + 1)/101 ≤ α, i.e. at most k = 1 lost Hit@10 for α = 0.02 and at most k = 4 for α = 0.05. If calibration and test queries are "
        "exchangeable and the loss is monotone in f, the expected test Hit@10 loss is at most α. Draws are the 5,000 calibration samples "
        f"of `calibration_robustness.py` (seed {SEED}, same index construction; the script asserts that the two round-four rules' picks equal "
        "that script's). The Hit@10 loss columns check coverage: the mean realised evaluation loss against α, and the share of draws exceeding α. "
        "The exchangeability condition holds only approximately in design A (SciFact and NFCorpus calibrate on train/dev and evaluate on test "
        "queries; SciDocs draws and evaluation queries come from the same 1,000-query pool). The two existing rules are shown alongside.")
    mono_text = ("Monotonicity check: calibration pool queries whose loss decreases somewhere as f rises (non-monotone loss; CRC requires "
                 "monotone loss):")
    summary = table(["Run", "Mean eval Hit@10 loss, CRC α=0.02", "Mean eval Hit@10 loss, CRC α=0.05",
                     *(f"Median eval nDCG@10 loss, {r}" for r in RULES)], headline)
    OUT.mkdir(exist_ok=True)
    text = header(SCRIPT, inputs + ["paper/analysis/round5/calibration_robustness.py (imported)"], "Conformal risk control for the evidence floor")
    text += "\n" + intro + "\n\n## Summary (design A)\n\n" + summary + "\n\n" + "\n\n".join(sections) + "\n\n## Monotonicity\n\n" + mono_text + "\n\n" + table(
        ["Run", "Pool queries with non-monotone loss"], mono) + "\n"
    (OUT / "conformal_floor.md").write_text(text, encoding="utf-8")
    print(OUT / "conformal_floor.md")


if __name__ == "__main__":
    main()
