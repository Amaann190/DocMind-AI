"""Rejection of every negative group under the DocMind floor and max-similarity gates (round-five sweeps).

Run from the repo root: python paper/analysis/round5/negatives.py [--embedders minilm,nomic]
"""

import numpy as np

from common5 import CONFIGS, CUTOFF, GRID, OUT, RESAMPLES, SEED, header, table
from gates_symmetric import calibrate_ms, emulate
from lib5 import (
    docmind_gate, gate_headers, gate_row_cells, label, load_runs, maxsim_gate, overlap_share, parse_args, summarize, rel,
)

SCRIPT = "negatives.py"


def verify(run):
    """Emulated emptiness (keyword flag read from floor_0.70, max dense similarity) against all saved lists."""
    pairs = bad = binding = 0
    groups = {"test": run.test, "calib": run.calib, "fiqa_train": run.fiqa_train, **run.negs}
    for group in groups.values():
        mismatch = emulate(group) != ~group.E
        pairs += mismatch.size
        bad += int(mismatch.sum())
        binding += int((group.m[:, None] < np.array([CUTOFF, *GRID])[None, :]).sum())
    return pairs, bad, binding


def main():
    args = parse_args(__doc__)
    runs, skipped = load_runs(args)
    inputs = [rel(r.path) for r in runs] + ["data/benchmarks/<dataset>/qrels/*.tsv"]
    parts = [header(SCRIPT, inputs, "Rejection of negative query groups")]
    parts.append(
        f"Rejection = empty result list (DocMind floor) or gate closed (max-similarity gate). Wilson 95% intervals. Each negative group "
        f"holds 300 queries (FiQA is the `offtopic` group of the sweep). Near-topic = the answerable evaluation queries with their judged "
        f"documents' chunks removed (`near_topic` signals; DocMind rejects when no keyword evidence remains and the remaining max dense "
        f"similarity is below max({CUTOFF}, floor); max-sim rejects below its threshold). The near-domain groups are test queries of the "
        "other two collections run against this collection's index; they are not checked for answerability, so some may be answerable "
        "in the target corpus (see the overlap indicator in section 3). "
        "Gates: DocMind at the default floor 0.50; DocMind at the calibrated floor f* of the Hit@10 rule and of the quality-bounded rule "
        "(round-four rules on the 100 calibration queries, `none` = cutoff 0.3 only); the max-similarity gate calibrated with the same "
        "98% Hit@10 rule (reference: ungated chunk RRF), on the grid {0.35,..,0.70} and continuous in [0.35, 0.70] "
        "(thresholds = calibration max-sim values; `none` = gate off, nothing rejected). "
        f"nDCG@10 delta intervals: {RESAMPLES:,} paired query resamples, percentile 95%, seed {SEED}, thresholds fixed; DocMind lists are the "
        "saved grid lists (exact), the max-sim gate returns the ungated RRF list.")
    if skipped:
        parts.append("Skipped (file not found): " + "; ".join(skipped))

    verification, totals = [], [0, 0, 0]
    for run in runs:
        pairs, bad, binding = verify(run)
        verification.append([run.name, pairs, binding, bad])
        totals = [a + b for a, b in zip(totals, (pairs, bad, binding))]
    parts.append("## 1. Check: emulated floor decision against the saved lists")
    parts.append(
        "For every group of every sweep (test, calibration, FiQA, the four new negative groups and the FiQA training group) emptiness at "
        "the cutoff-only config and at the eight floors is predicted from the saved max dense similarity and the keyword flag "
        "(`gates_symmetric.emulate`) and compared with the saved lists.")
    parts.append(table(["Run", "Query × config pairs", "Binding pairs (max-sim below threshold)", "Mismatches"], verification))

    parts.append("## 2. Rejection per negative group and answerable kept")
    for run in runs:
        gates = [docmind_gate(run, 0.50, "DocMind default 0.50"),
                 docmind_gate(run, run.hit_floor, f"DocMind f* Hit@10 rule ({label(run.hit_floor)})"),
                 docmind_gate(run, run.bounded_floor, f"DocMind f* quality-bounded rule ({label(run.bounded_floor)})")]
        for grid, tag in ((True, "grid"), (False, "continuous")):
            t = calibrate_ms(run, grid)[0]
            gates.append(maxsim_gate(run, t, f"Max-sim calibrated, {tag} ({'none' if t is None else f'{t:.4f}'})"))
        rows = [[g["name"], *gate_row_cells(run, summarize(run, g))] for g in gates]
        parts.append(f"### {run.name}")
        parts.append(table(["Gate", *gate_headers(run)], rows))

    parts.append("## 3. Descriptive overlap: max dense similarity of each negative group against the answerable test queries")
    parts.append(
        "Share of the group's queries whose max dense similarity (saved `max_dense_similarity`, full query) exceeds the median of the "
        "answerable evaluation queries'. A share near 50% means the group looks as confident to the dense retriever as the answerable "
        "queries; it is an overlap indicator, not a measure of answerability. Near-topic uses the leave-relevant-out max similarity "
        "(`-inf` where no candidate remains).")
    for run in runs:
        _, median = overlap_share(run, run.test.m)
        rows = []
        for key, lab in zip(run.neg_keys, run.labels):
            g = run.negs[key]
            share, _ = overlap_share(run, g.m)
            rows.append([lab, g.n, f"{np.median(g.m):.3f}", f"{share:.1%}", f"{(g.m >= 0.50).mean():.1%}"])
        share, _ = overlap_share(run, run.test.near_m)
        finite = run.test.near_m[np.isfinite(run.test.near_m)]
        rows.append(["Near-topic (leave-relevant-out)", run.test.n, f"{np.median(finite):.3f}", f"{share:.1%}",
                     f"{(run.test.near_m >= 0.50).mean():.1%}"])
        rows.append(["Answerable evaluation queries", run.test.n, f"{median:.3f}", f"{(run.test.m > median).mean():.1%}",
                     f"{(run.test.m >= 0.50).mean():.1%}"])
        parts.append(f"### {run.name}")
        parts.append(table(["Group", "Queries", "Median max dense similarity", "Share above answerable median",
                            "Share with max-sim ≥ 0.50"], rows))

    OUT.mkdir(exist_ok=True)
    (OUT / "negatives.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT / "negatives.md", "runs:", [r.name for r in runs])


if __name__ == "__main__":
    main()
