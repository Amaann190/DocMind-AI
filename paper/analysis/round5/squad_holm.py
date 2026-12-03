"""Holm-adjusted bootstrap tests for the 11 SQuAD size-and-family comparisons under four graders.

Run from the repo root: python paper/analysis/round5/squad_holm.py

Every model has three runs: the original run plus the repeats ``answers-<model>-full-r<N>.json`` found in
``paper/results/`` and ``paper/results/round5/`` (round5 wins on a name clash). Graders:

1. strict (primary, locked rule; see ``judge_r5.strict_grade``): the saved rule flag, except on the nine questions with a
   corrected label. There the original run uses the adjudicated-labels file; a round-four repeat run keeps
   ``REPEAT_GRADES``; any other repeat reuses the original grade when its response equals the original response and otherwise
   takes the GPT judge's binary verdict.
2. GPT judge (``judge_sol.jsonl`` for original responses, ``judge_sol_r5.jsonl`` for the others), same rubric.
3. llama3.1:8b judge (``judge_llama.jsonl`` and ``judge_llama_r5.jsonl``); reported as pending while labels are missing.
4. original labels, rule only: the saved ``correct`` flag of every item and the original answerability labels (sensitivity).

A model's score per question is the mean over its runs; the article-clustered bootstrap then resamples the 35 articles.
"""

import sys

import numpy as np

from common5 import OUT, SEED, header, rel, table
from judge_r5 import (GOOD, ITEMS, LLAMA, R4_OUT, SOL, Judge, corrected_label_table, load_runs, r4, strict_grade)

SCRIPT = "squad_holm.py"
PAIRS = (
    (2, 1, "total"), (3, 2, "total"), (3, 0, "total"), (5, 4, "total"), (6, 5, "total"),
    (5, 2, "answerable"), (5, 2, "abstention"), (6, 3, "answerable"), (6, 3, "abstention"),
    (6, 3, "total"), (6, 7, "abstention"),
)
MODELS = r4.MODELS
RESAMPLES = 10_000
RUNS = ("original", "r1", "r2")
GRADERS = (
    ("strict", "Strict (primary)"),
    ("gpt", "GPT judge"),
    ("llama", "llama3.1:8b judge"),
    ("rule", "Original labels, rule only (sensitivity)"),
)


def counts(grades, unans):
    answer = sum(v for q, v in grades.items() if not unans[q])
    abstain = sum(v for q, v in grades.items() if unans[q])
    return answer, abstain, answer + abstain


def holm(pvalues):
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def bootstrap(values, a, b, endpoint, qids, unans, cluster_of, sampled):
    """Point estimate, percentile CI and two-sided bootstrap p for model a minus model b; ``values[m]`` is a per-question array."""
    keep = np.array([endpoint == "total" or unans[q] == (endpoint == "abstention") for q in qids])
    cluster = np.array([cluster_of[q] for q in qids])[keep]
    diff = (values[a] - values[b])[keep]
    denom = np.bincount(cluster, minlength=35)[sampled].sum(axis=1)
    num = np.bincount(cluster, weights=diff, minlength=35)[sampled].sum(axis=1)
    dist = 100 * num / denom
    lo, hi = np.percentile(dist, [2.5, 97.5])
    p = min(1.0, 2 * (min(int((dist <= 0).sum()), int((dist >= 0).sum())) + 1) / (len(dist) + 1))
    return 100 * diff.mean(), lo, hi, p


def kappa(a, b):
    a, b = np.array(a, bool), np.array(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return po, (po - pe) / (1 - pe)


def fmt_p(p):
    return f"{p:.4f}" if p >= 0.0001 else "<0.0001"


def main():
    runs = load_runs()
    corrected, original_grades = corrected_label_table()
    gpt, llama = Judge("judge_sol.jsonl", "judge_sol_r5.jsonl"), Judge("judge_llama.jsonl", "judge_llama_r5.jsonl")
    for model in MODELS:
        assert tuple(runs[model]) == RUNS, (model, tuple(runs[model]))

    # ---- per-item grades under each grader: {grader: {model: {run: {qid: bool}}}} and answerability labels ----
    qids = list(runs[MODELS[0]]["original"]["rows"])
    example = runs[MODELS[0]]["original"]["rows"]
    titles = sorted({r["title"] for r in example.values()})
    assert len(titles) == 35
    cluster_of = {q: titles.index(example[q]["title"]) for q in qids}
    unans = {"rule": {q: bool(example[q]["unanswerable"]) for q in qids}}
    unans["strict"] = unans["gpt"] = unans["llama"] = {q: unans["rule"][q] and q not in corrected for q in qids}
    assert sum(unans["strict"].values()) == 91 and sum(unans["rule"].values()) == 100
    grades = {g: {m: {} for m in MODELS} for g, _ in GRADERS}
    missing = {"strict": 0, "gpt": 0, "llama": 0}
    verdict_graded = []
    for model in MODELS:
        original_run = runs[model]["original"]
        for label, run in runs[model].items():
            assert {q: (r["unanswerable"], r["title"], r["question"], tuple(r["answers"])) for q, r in run["rows"].items()} == \
                {q: (r["unanswerable"], r["title"], r["question"], tuple(r["answers"])) for q, r in example.items()}
            for g in grades:
                grades[g][model][label] = {}
            for qid, row in run["rows"].items():
                grades["rule"][model][label][qid] = bool(row["correct"])
                for name, judge in (("gpt", gpt), ("llama", llama)):
                    verdict = judge.get(run["chat_model"], qid, row["answer"])
                    if verdict is None:
                        missing[name] += 1
                    grades[name][model][label][qid] = verdict in GOOD
                strict = strict_grade(model, label, qid, run, original_run, corrected, original_grades, gpt)
                if strict is None:
                    missing["strict"] += 1
                    strict = False
                grades["strict"][model][label][qid] = strict
                if (qid in corrected and label != "original" and not run["round4_repeat"]
                        and row["answer"] != original_run["rows"][qid]["answer"]):
                    verdict_graded.append((model, label, qid))
    if missing["strict"] or missing["gpt"]:
        sys.exit(f"GPT judge labels incomplete ({missing['gpt']} items without a label): run judge_r5.py sol first")
    llama_pending = missing["llama"]
    # Cross-check the strict grades against the round-four reference loader for the runs it covers.
    reference, _ = r4.corrected_runs()
    for model, by_run in reference.items():
        for label, records in by_run.items():
            assert grades["strict"][model][label] == {q: r["correct"] for q, r in records.items()}, (model, label)
            assert {q: r["unanswerable"] for q, r in records.items()} == unans["strict"]
    for model in MODELS:
        assert counts(grades["strict"][model]["original"], unans["strict"])[:2] == r4.EXPECTED[MODELS.index(model)]

    active = [g for g, _ in GRADERS if not (g == "llama" and llama_pending)]
    sampled = np.random.default_rng(SEED).integers(35, size=(RESAMPLES, 35))
    results = {}
    for g in active:
        vector = {m: {r: np.array([grades[g][m][r][q] for q in qids], dtype=float) for r in RUNS} for m in MODELS}
        mean_values = {m: np.mean([vector[m][r] for r in RUNS], axis=0) for m in MODELS}
        sets = {"mean": mean_values, **{r: {m: vector[m][r] for m in MODELS} for r in RUNS}}
        results[g] = {}
        for name, values in sets.items():
            rows = [bootstrap(values, MODELS[a], MODELS[b], ep, qids, unans[g], cluster_of, sampled) for a, b, ep in PAIRS]
            results[g][name] = (rows, holm([r[3] for r in rows]))

    # ---- report ----
    sources = [[m, r, rel(runs[m][r]["path"]), sum(1 for v in verdict_graded if v[:2] == (m, r)) if r != "original" else "-"]
               for m in MODELS for r in RUNS]
    inputs = sorted({row[2] for row in sources}) + [
        "paper/squad_adjudication.csv", "paper/analysis/round4/squad_runs.py (grading constants, reference loader)",
        rel(R4_OUT / "judge_items.jsonl"), rel(R4_OUT / "judge_sol.jsonl"), rel(R4_OUT / "judge_llama.jsonl"),
        rel(R4_OUT / "judge_rubric.md"), rel(ITEMS), rel(SOL),
        rel(LLAMA) + ("" if LLAMA.exists() else " (not present yet)"),
    ]
    parts = [header(SCRIPT, inputs, "SQuAD size-and-family comparisons: Holm-adjusted bootstrap tests under four graders")]
    parts.append(
        f"Each comparison is the first model minus the second, in percentage points, on {len(qids)} questions in {len(titles)} articles. "
        f"The bootstrap resamples the {len(titles)} articles {RESAMPLES:,} times (seed {SEED}, the same resample matrix as round four) and "
        "divides by the resampled item count of the endpoint. CI = 95% percentile interval. Two-sided p = "
        "2 (min(#resamples ≤ 0, #resamples ≥ 0) + 1) / (resamples + 1), capped at 1. Holm adjustment over the family of 11 comparisons "
        f"(step-down, m = {len(PAIRS)}); 'Reject' means Holm-adjusted p < 0.05. Every model has three runs (original, r1, r2). "
        "'Mean over runs' scores each question as the share of that model's three runs answering it correctly. The per-run columns "
        "compare the models' runs with the same label; each shows the contrast and, in brackets, the Holm-adjusted p within that run's family of 11. "
        "Pooling runs with article clustering is not implemented, so the repeats reduce response-sampling noise but not article sampling noise.")
    parts.append(
        "## Graders\n\n"
        "1. **Strict (primary).** The saved rule flag, with the corrected labels for the nine questions listed in the adjudicated labels file. "
        "For those nine questions in a repeat run: the round-four repeat runs (r1, r2 of "
        f"{', '.join(r4.REPEATED)}) keep round four's grades; any other repeat run reuses the original run's grade when its response equals "
        "the original response, and otherwise takes the GPT judge's binary verdict (CORRECT_ANSWER or CORRECT_ABSTAIN = correct; "
        f"WRONG_ANSWER, WRONG_ABSTAIN and PARTIAL = incorrect). Responses graded by the GPT verdict in this way: {len(verdict_graded)}.\n"
        "2. **GPT judge.** Binary verdict from the same labels (original-run responses: round-four labels; others: round-five labels "
        "or the round-four label when the response equals the judged original response).\n"
        "3. **llama3.1:8b judge.** Same rule on the local judge's labels (UNPARSED counts as incorrect). "
        + (f"**Pending**: {llama_pending} of {len(MODELS) * 3 * 200} run-responses have no label yet, so this grader is not reported.\n"
           if llama_pending else "Complete.\n")
        + "4. **Original labels, rule only (sensitivity).** The saved `correct` flag of every item with the original answerability labels "
        "(100 answerable / 100 unanswerable); no corrected labels.")
    parts.append("## Runs used\n\n" + table(
        ["Model", "Run", "File", "Corrected-label responses graded by the GPT verdict"], sources))

    parts.append("## Run-to-run counts under strict grading\n\n"
                 "Cells are total / answerable / abstention correct, with denominators 200 / 109 / 91. Range = min–max across the "
                 "three runs, with the width (max − min) in brackets.")
    rows = []
    for model in MODELS:
        per_run = [counts(grades["strict"][model][r], unans["strict"]) for r in RUNS]
        per_run = [(t, a, b) for a, b, t in per_run]
        cols = [" / ".join(map(str, c)) for c in per_run]
        spans = " / ".join(f"{min(v)}–{max(v)} ({max(v) - min(v)})" for v in zip(*per_run, strict=True))
        rows.append([model, *cols, spans])
    parts.append(table(["Model", "original", "r1", "r2", "Range total / answerable / abstention"], rows))

    parts.append("## Total correct per run under each grader\n\nCells are original / r1 / r2 (of 200).")
    rows = []
    for model in MODELS:
        row = [model]
        for g, _ in GRADERS:
            row.append(" / ".join(str(sum(grades[g][model][r].values())) for r in RUNS) if g in active else "pending")
        rows.append(row)
    parts.append(table(["Model", *(name for _, name in GRADERS)], rows))

    for g, name in GRADERS:
        parts.append(f"## Comparisons: {name}")
        if g not in active:
            parts.append("pending (llama judge labels for the repeat responses are not complete).")
            continue
        body = []
        for k, (a, b, ep) in enumerate(PAIRS):
            row = [f"{MODELS[a]} − {MODELS[b]}", ep]
            for r in RUNS:
                (pt, *_), adj = results[g][r][0][k], results[g][r][1][k]
                row.append(f"{pt:+.2f} [{fmt_p(adj)}]")
            (pt, lo, hi, p), adj = results[g]["mean"][0][k], results[g]["mean"][1][k]
            row += [f"{pt:+.2f} [{lo:+.2f}, {hi:+.2f}]", fmt_p(p), fmt_p(adj), "yes" if adj < 0.05 else "no"]
            body.append(row)
        parts.append(table(["Models", "Endpoint", "Δ original [Holm p]", "Δ r1 [Holm p]", "Δ r2 [Holm p]",
                            "Mean-over-runs Δ [95% CI]", "p", "Holm p", "Reject (mean over runs)"], body))
        parts.append(
            "Rejections after Holm (of 11): " + "; ".join(
                f"{label} {sum(h < 0.05 for h in results[g][key][1])}" for label, key in
                (("original run", "original"), ("r1", "r1"), ("r2", "r2"), ("mean over runs", "mean"))) + ".")

    parts.append("## Summary: comparisons that survive Holm (of 11)")
    rows = []
    for g, name in GRADERS:
        if g in active:
            rows.append([name, *(sum(h < 0.05 for h in results[g][k][1]) for k in ("original", "r1", "r2", "mean"))])
        else:
            rows.append([name, "pending", "pending", "pending", "pending"])
    parts.append(table(["Grader", "Original run", "r1", "r2", "Mean over runs"], rows))
    survivors = {g: {f"{MODELS[a]} − {MODELS[b]} ({ep})" for (a, b, ep), h in zip(PAIRS, results[g]["mean"][1], strict=True) if h < 0.05}
                 for g in active}
    base = survivors["strict"]
    lines = []
    for g, name in GRADERS:
        if g == "strict" or g not in active:
            continue
        lines.append(f"- {name} vs strict (mean over runs): lost {sorted(base - survivors[g]) or 'none'}; "
                     f"gained {sorted(survivors[g] - base) or 'none'}.")
    parts.append("\n".join(lines))

    # ---- agreement on the repeat items ----
    items = [(model, label, qid) for model in MODELS for label in RUNS[1:] for qid in qids]
    parts.append("## Agreement between graders on the repeat items\n\n"
                 f"All {len(items)} repeat items (8 models × r1, r2 × 200 questions), counting a correct as 1 and everything else as 0. "
                 "'Independent' excludes the items whose strict grade is the GPT verdict itself, so the comparison is not circular. "
                 "Cohen's κ uses each grader's observed correct share for chance agreement.")
    independent = [i for i in items if i not in set(verdict_graded)]
    rows = []
    for left, right in (("strict", "gpt"), ("strict", "llama"), ("gpt", "llama"), ("strict", "rule")):
        if left not in active or right not in active:
            rows.append([f"{left} vs {right}", "pending", "pending", "pending", "pending"])
            continue
        row = [f"{left} vs {right}"]
        for subset in (items, independent):
            po, k = kappa([grades[left][m][r][q] for m, r, q in subset], [grades[right][m][r][q] for m, r, q in subset])
            row += [f"{100 * po:.2f}%", f"{k:.4f}"]
        rows.append(row)
    parts.append(table(["Pair", "Agreement (all)", "κ (all)", "Agreement (independent)", "κ (independent)"], rows))
    both = sum(grades["strict"][m][r][q] and grades["gpt"][m][r][q] for m, r, q in independent)
    only_strict = sum(grades["strict"][m][r][q] and not grades["gpt"][m][r][q] for m, r, q in independent)
    only_gpt = sum(grades["gpt"][m][r][q] and not grades["strict"][m][r][q] for m, r, q in independent)
    neither = len(independent) - both - only_strict - only_gpt
    parts.append(f"Strict vs GPT, independent items ({len(independent)}): both correct {both}, only strict {only_strict}, "
                 f"only GPT {only_gpt}, both incorrect {neither}.")

    OUT.mkdir(exist_ok=True)
    (OUT / "squad_holm.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT / "squad_holm.md")


if __name__ == "__main__":
    main()
