"""Reproduce the corrected strict grades, compare saved runs and export judge items."""

import csv
import itertools
import json
import re
from collections import Counter

import numpy as np

from calibration import OUT, PAPER, RESULTS, SEED, load
from evaluation.squad import grade

MODELS = (
    "qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b",
    "llama3.2-1b", "llama3.2-3b", "llama3.1-8b", "llama3-latest",
)
REPEATED = ("qwen2.5-3b", "qwen2.5-7b", "llama3.2-3b", "llama3-latest")
SUFFIX = {"original": "", "r1": "-r1", "r2": "-r2"}
EXPECTED = ((57, 4), (88, 0), (68, 36), (86, 62), (82, 5), (94, 48), (98, 50), (97, 39))

# The paper's taskA.py records original-run adjudication for the three models absent from the CSV.
RELABELLED_SUFFIXES = (
    "0e18e0", "428eec", "0e18d8", "0024b0", "42a0ae", "429930", "686fc3", "922344", "2eb73d",
)
EXTRA_ORIGINAL_GRADES = {
    "qwen2.5-3b": (1, 0, 0, 1, 1, 1, 1, 1, 1),
    "llama3.2-1b": (1, 1, 0, 0, 1, 1, 1, 0, 0),
    "llama3.1-8b": (1, 1, 1, 1, 0, 1, 1, 0, 1),
}
# Both re-runs have the same responses. These are the adjudicated items whose grades changed.
REPEAT_GRADES = {
    ("qwen2.5-3b", "428eec"): True,  # States 1562.
    ("qwen2.5-3b", "0024b0"): False,  # Gives only a source marker.
    ("qwen2.5-7b", "2eb73d"): True,  # States adhesive.
    ("llama3.2-3b", "0024b0"): False,  # Gives the UN without identifying WMO and UNEP.
}


def corrected_runs():
    with (PAPER / "squad_adjudication.csv").open(encoding="utf-8-sig", newline="") as source:
        adjudication = {row["id"]: row for row in csv.DictReader(source)}
    relabelled = {qid: row for qid, row in adjudication.items() if row["label"].startswith("answerable")}
    assert tuple(qid[-6:] for qid in relabelled) == RELABELLED_SUFFIXES
    original_grades = {
        model: dict(zip(relabelled, EXTRA_ORIGINAL_GRADES[model], strict=True))
        if model in EXTRA_ORIGINAL_GRADES
        else {qid: int(row[f"{model}_new_correct"]) for qid, row in relabelled.items()}
        for model in MODELS
    }

    runs = {}
    items = []
    common_questions = None
    for model in MODELS:
        runs[model] = {}
        for run in SUFFIX if model in REPEATED else ("original",):
            data = load(RESULTS / f"answers-{model}-full{SUFFIX[run]}.json")
            records = {row["id"]: row for row in data["records"]}
            assert len(data["records"]) == len(records) == 200
            assert {qid for qid, row in records.items() if row["unanswerable"]} == set(adjudication)
            questions = {
                qid: (row["question"], row["title"], row["unanswerable"], tuple(row["answers"]))
                for qid, row in records.items()
            }
            if common_questions is None:
                common_questions = questions
            assert common_questions == questions
            if run == "r2":
                assert all(
                    (row["answer"], row["correct"]) == (runs[model]["r1"][qid]["answer"], records_r1[qid])
                    for qid, row in records.items()
                )
            if run == "r1":
                records_r1 = {qid: row["correct"] for qid, row in records.items()}
            corrected = {}
            for qid, row in records.items():
                assert grade(row, row["answer"]) == row["correct"]
                unanswerable = row["unanswerable"] and qid not in relabelled
                gold = [] if unanswerable else (
                    [relabelled[qid]["gold_answer"]] if qid in relabelled else row["answers"]
                )
                strict = row["correct"]
                if qid in relabelled:
                    strict = original_grades[model][qid]
                    if run != "original":
                        strict = REPEAT_GRADES.get((model, qid[-6:]), strict)
                item = dict(
                    id=qid, model=data["chat_model"], question=row["question"], gold_answers=gold,
                    corrected_label="unanswerable" if unanswerable else "answerable",
                    response=row["answer"], strict_grade=bool(strict),
                )
                corrected[qid] = dict(
                    answer=row["answer"], correct=bool(strict), unanswerable=unanswerable,
                    title=row["title"],
                )
                if run == "original":
                    items.append(item)
            assert sum(row["unanswerable"] for row in corrected.values()) == 91
            runs[model][run] = corrected
    assert len(items) == len({(item["model"], item["id"]) for item in items}) == 1600
    assert all(bool(item["gold_answers"]) == (item["corrected_label"] == "answerable") for item in items)
    for model, expected in zip(MODELS, EXPECTED, strict=True):
        assert counts(runs[model]["original"])[:2] == expected
    return runs, items


def counts(records):
    answer = sum(r["correct"] for r in records.values() if not r["unanswerable"])
    abstain = sum(r["correct"] for r in records.values() if r["unanswerable"])
    return answer, abstain, answer + abstain


def citation_only(response):
    return bool(re.fullmatch(
        r"(?:\[?\(?(?:from\s+)?(?:source\s+)?\[\d+\][\])]?\.?|"
        r"squad[ _]\d+[ _]\d+(?:\.txt)?\.?|\d+)", response.strip(), flags=re.I,
    ))


def analyze():
    runs, items = corrected_runs()
    lines = [
        "# SQuAD run-to-run variance", "",
        "Counts are answerable correct / unanswerable abstention / total correct, with denominators "
        "109 / 91 / 200. The original strict grade uses the saved flags and the paper's adjudication "
        "on the nine relabelled questions. For the repeats, those nine were checked against the "
        "accepted answers in the CSV using the original adjudication treatment. The repeat responses "
        "and original-label grades matched between r1 and r2 for all four models.", "",
        "| Model | Original | r1 | r2 | Min–max |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in REPEATED:
        values = [counts(run) for run in runs[model].values()]
        columns = [" / ".join(map(str, counts_)) for counts_ in values]
        ranges = " / ".join(f"{min(v)}–{max(v)}" for v in zip(*values, strict=True))
        lines.append(f"| {model} | " + " | ".join([*columns, ranges]) + " |")

    lines += [
        "", "Four grades on the relabelled questions changed in each repeat. Qwen 3B gained the Wars "
        "of Religion date and lost the IPCC organizations. Qwen 7B gained the adhesive answer. "
        "Llama 3.2 3B lost the IPCC organizations.", "",
        "## Comparisons in Size and family", "",
        "Each contrast is the first model minus the second, in percentage points. The article "
        "bootstrap samples 35 articles with replacement 10,000 times and divides by the sampled "
        f"item count for the endpoint. Seed {SEED}. All available run pairings were checked. "
        "The repeat column spans pairings with at least one repeat. Detection means the 95% "
        "percentile interval excludes zero.", "",
        "| Models | Endpoint | Original Δ [95% CI] | Repeat Δ range | Repeat CI endpoint ranges "
        "(lower / upper) | Change in claim |",
        "|---|---|---|---|---|---|",
    ]
    pairs = (
        (2, 1, "total"), (3, 2, "total"), (3, 0, "total"),
        (5, 4, "total"), (6, 5, "total"),
        (5, 2, "answerable"), (5, 2, "abstention"),
        (6, 3, "answerable"), (6, 3, "abstention"), (6, 3, "total"),
        (6, 7, "abstention"),
    )
    # The 0.5B -> 1.5B and 1B vs 1.5B comparisons have no repeated model.
    example = runs[MODELS[0]]["original"]
    titles = sorted({row["title"] for row in example.values()})
    assert len(titles) == 35
    sampled = np.random.default_rng(SEED).integers(35, size=(10_000, 35))
    for a, b, endpoint in pairs:
        outcomes = {}
        included = [
            qid for qid, row in example.items()
            if endpoint == "total" or row["unanswerable"] == (endpoint == "abstention")
        ]
        cluster = np.array([titles.index(example[qid]["title"]) for qid in included])
        denom = np.bincount(cluster, minlength=35)[sampled].sum(axis=1)
        for (run_a, rows_a), (run_b, rows_b) in itertools.product(runs[MODELS[a]].items(), runs[MODELS[b]].items()):
            diff = np.array([int(rows_a[qid]["correct"]) - int(rows_b[qid]["correct"]) for qid in included])
            num = np.bincount(cluster, weights=diff, minlength=35)[sampled].sum(axis=1)
            lo, hi = np.percentile(100 * num / denom, [2.5, 97.5])
            outcomes[run_a, run_b] = (100 * diff.mean(), lo, hi)
        point, lo, hi = outcomes.pop(("original", "original"))
        points, lows, highs = zip(*outcomes.values(), strict=True)
        changes = []
        if any(np.sign(value) != np.sign(point) for value in points):
            changes.append("Original tie breaks" if point == 0 else "Point ordering changes")
        if any((low > 0, high < 0) != (lo > 0, hi < 0) for low, high in zip(lows, highs, strict=True)):
            changes.append("95% CI detection changes")
        lines.append(
            f"| {MODELS[a]} − {MODELS[b]} | {endpoint} | {point:+.2f} [{lo:+.2f}, {hi:+.2f}] | "
            f"{min(points):+.2f} to {max(points):+.2f} | "
            f"{min(lows):+.2f} to {max(lows):+.2f} / {min(highs):+.2f} to {max(highs):+.2f} | "
            f"{'; '.join(changes) if changes else 'None'} |"
        )

    lines += [
        "", "With both 3B models' repeats, the abstention lead remains positive and the lower "
        "95% confidence limit reaches zero. Qwen 7B gains two correct abstentions on repeat, "
        "which moves its total from 148 to 150 against Llama 3.1 8B's 148.", "",
        "## Citation-only failures in the 3B comparison", "",
              "These counts use the original answerability labels, as in the paper. A bare source "
              "index, citation marker or SQuAD filename counts as a source-only response.", "",
    ]
    for run, suffix in SUFFIX.items():
        records = load(RESULTS / f"answers-qwen2.5-3b-full{suffix}.json")["records"]
        failures = [r for r in records if not r["unanswerable"] and not r["correct"]]
        lines.append(f"- {run} — {sum(citation_only(r['answer']) for r in failures)} of {len(failures)} failures.")
    lines += [
        "", "## Token F1", "",
        "The paper gives no criterion for classifying models by whether they answer in full sentences. "
        "The table reports the reproducible comparison, the mean token F1 on the original 100 "
        "answerable questions. Qwen 3B has the lowest mean across the eight models with any "
        "combination of the saved runs.", "",
        "| Model | Original | r1 | r2 |",
        "|---|---:|---:|---:|",
    ]
    f1 = {
        model: [
            load(RESULTS / f"answers-{model}-full{SUFFIX[run]}.json")["summary"]["answerable_mean_f1"]
            for run in runs[model]
        ]
        for model in MODELS
    }
    assert max(f1["qwen2.5-3b"]) < min(min(scores) for model, scores in f1.items() if model != "qwen2.5-3b")
    for model in REPEATED:
        lines.append(f"| {model} | " + " | ".join(f"{score:.6f}" for score in f1[model]) + " |")
    assert Counter(item["corrected_label"] for item in items) == {"answerable": 872, "unanswerable": 728}

    OUT.mkdir(exist_ok=True)
    (OUT / "run_variance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (OUT / "judge_items.jsonl").open("w", encoding="utf-8", newline="\n") as target:
        for item in items:
            target.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    analyze()
