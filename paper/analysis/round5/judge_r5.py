"""Judge items for the SQuAD repeat runs (round-four repeats plus round-five repeats), and the shared run/grade loader.

Run from the repo root (the interpreter is the LibreOffice python with the project site-packages on PYTHONPATH):

    python paper/analysis/round5/judge_r5.py            # build out/judge_items_r5.jsonl and print counts
    python paper/analysis/round5/judge_r5.py sol CODEX  # judge the unjudged unique triples with the Codex CLI (CODEX = path to codex.exe)

One item per (model, run, id) for every repeat run (r1, r2 of all eight models). The corrected labels and gold
answers are exactly those of ``squad_runs.corrected_runs()``. A unique triple is (model, id, response). Triples whose
response equals the response judged in round four (the original run) reuse the round-four labels; the others need
judging. ``strict_grade`` follows the locked rule (see ``strict_grade`` below) and is null in the items file until
the GPT-judge labels it depends on exist.
"""

import argparse
import csv
import datetime
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict

from common5 import OUT, RESULTS, ROOT, load, rel

sys.path.insert(0, str(ROOT / "paper" / "analysis" / "round4"))
import squad_runs as r4  # noqa: E402  (round-four grading constants)
from evaluation.squad import grade  # noqa: E402

R4_OUT = ROOT / "paper" / "analysis" / "round4" / "out"
ROUND5 = RESULTS / "round5"
ITEMS = OUT / "judge_items_r5.jsonl"
SOL = OUT / "judge_sol_r5.jsonl"
SOL_META = OUT / "judge_sol_r5_meta.json"
LLAMA = OUT / "judge_llama_r5.jsonl"
MODELS = r4.MODELS
LABELS = ("CORRECT_ANSWER", "CORRECT_ABSTAIN", "WRONG_ANSWER", "WRONG_ABSTAIN", "PARTIAL")
GOOD = {"CORRECT_ANSWER", "CORRECT_ABSTAIN"}
JUDGE_MODEL = "gpt-6.2-sol"
EFFORT = "medium"
BATCH = 100


def sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def discover(model):
    """Repeat files by run label; round5 overrides results on the same label."""
    found = {}
    for folder in (RESULTS, ROUND5):
        for path in sorted(folder.glob(f"answers-{model}-full-r*.json")):
            match = re.fullmatch(rf"answers-{re.escape(model)}-full-(r\d+)\.json", path.name)
            if match:
                found[match.group(1)] = path
    return dict(sorted(found.items(), key=lambda kv: int(kv[0][1:])))


def corrected_label_table():
    """Questions with a corrected (answerable) label and each model's original-run strict grade on them."""
    with (ROOT / "paper" / "squad_adjudication.csv").open(encoding="utf-8-sig", newline="") as source:
        table_ = {row["id"]: row for row in csv.DictReader(source)}
    corrected = {qid: row for qid, row in table_.items() if row["label"].startswith("answerable")}
    assert tuple(qid[-6:] for qid in corrected) == r4.RELABELLED_SUFFIXES
    original = {
        model: dict(zip(corrected, r4.EXTRA_ORIGINAL_GRADES[model], strict=True))
        if model in r4.EXTRA_ORIGINAL_GRADES else {qid: int(row[f"{model}_new_correct"]) for qid, row in corrected.items()}
        for model in MODELS
    }
    return corrected, original


class Judge:
    """Labels of one judge: round-four labels (original-run responses) plus round-five labels keyed by response hash."""

    def __init__(self, r4_labels, r5_labels):
        items = {(r["id"], r["model"]): r["response"] for r in jsonl(R4_OUT / "judge_items.jsonl")}
        labels = {(r["id"], r["model"]): r["label"] for r in jsonl(R4_OUT / r4_labels)}
        assert len(items) == len(labels) == 1600
        self.r4 = {k: (items[k], labels[k]) for k in items}
        self.r5, self.path = {}, OUT / r5_labels
        if self.path.exists():
            for row in jsonl(self.path):
                self.r5[(row["id"], row["model"], row["response_sha1"])] = row["label"]

    def get(self, model, qid, response):
        """Label for (chat model, id, response), or None when it has not been judged."""
        known = self.r4.get((qid, model))
        if known and known[0] == response:
            return known[1]
        return self.r5.get((qid, model, sha(response)))


def load_runs():
    """{model: {label: dict(path, chat_model, rows={qid: saved record}, round4_repeat)}} for the original and every repeat."""
    runs = {}
    for model in MODELS:
        files = {"original": RESULTS / f"answers-{model}-full.json", **discover(model)}
        runs[model] = {}
        for label, path in files.items():
            data = load(path)
            rows = {row["id"]: row for row in data["records"]}
            assert len(data["records"]) == len(rows) == 200
            round4_repeat = model in r4.REPEATED and label in ("r1", "r2") and path.parent == RESULTS
            runs[model][label] = dict(path=path, chat_model=data["chat_model"], rows=rows, round4_repeat=round4_repeat)
    return runs


def strict_grade(model, label, qid, run, original_run, corrected, original_grades, gpt):
    """Locked strict-grading rule. Returns a bool, or None when the GPT-judge label it needs is missing.

    Questions without a corrected label: the saved rule flag. Questions with a corrected label: the original run uses the
    adjudicated-labels file; a round-four repeat run keeps ``REPEAT_GRADES``; any other repeat reuses the original
    grade when its response equals the original response, and otherwise takes the GPT judge's binary verdict.
    """
    row = run["rows"][qid]
    if qid not in corrected:
        return bool(row["correct"])
    original_grade = bool(original_grades[model][qid])
    if label == "original":
        return original_grade
    if run["round4_repeat"]:
        return bool(r4.REPEAT_GRADES.get((model, qid[-6:]), original_grade))
    if row["answer"] == original_run["rows"][qid]["answer"]:
        return original_grade
    verdict = gpt.get(run["chat_model"], qid, row["answer"])
    return None if verdict is None else verdict in GOOD


def build_items(runs, gpt):
    corrected, original_grades = corrected_label_table()
    items = []
    reference, _ = r4.corrected_runs()
    for model in MODELS:
        original_run = runs[model]["original"]
        for label, run in runs[model].items():
            if label == "original":
                continue
            for qid, row in run["rows"].items():
                assert grade(row, row["answer"]) == row["correct"], (model, label, qid)
                unanswerable = row["unanswerable"] and qid not in corrected
                gold = [] if unanswerable else ([corrected[qid]["gold_answer"]] if qid in corrected else row["answers"])
                strict = strict_grade(model, label, qid, run, original_run, corrected, original_grades, gpt)
                if label in reference[model] and strict is not None:  # round-four repeat runs agree with the reference loader
                    assert strict == reference[model][label][qid]["correct"], (model, label, qid)
                items.append(dict(
                    id=qid, model=run["chat_model"], run=label, question=row["question"], gold_answers=gold,
                    corrected_label="unanswerable" if unanswerable else "answerable",
                    response=row["answer"], strict_grade=strict,
                ))
    return items


def unique_triples(items):
    """Unique (model, id, response) triples of the repeat items, in first-seen order."""
    seen = {}
    for item in items:
        seen.setdefault((item["model"], item["id"], item["response"]), item)
    return list(seen.values())


def pending_triples(items, gpt):
    """Unique triples with no round-four label (response differs from the judged original response) and no round-five label."""
    return [t for t in unique_triples(items) if gpt.get(t["model"], t["id"], t["response"]) is None]


def variants(pending):
    """Number triples that share (id, model) 0, 1, ... so a reply can be matched unambiguously."""
    counter, out = Counter(), []
    for item in pending:
        key = (item["id"], item["model"])
        out.append({**item, "variant": counter[key]})
        counter[key] += 1
    return out


def prompt_for(batch, rubric):
    lines = [json.dumps({k: item[k] for k in ("id", "model", "variant", "question", "gold_answers", "corrected_label", "response")},
                        ensure_ascii=False) for item in batch]
    return (
        rubric.rstrip() + "\n\n"
        f"You are the judge. Below are {len(batch)} items, one JSON object per line, each with the fields id, model, variant, "
        "question, gold_answers, corrected_label and response. Judge every item with the rubric above, using only the text given. "
        "Do not run commands or read files. "
        f"Reply with exactly {len(batch)} lines and nothing else: one JSON object per line of the form "
        '{"id": "...", "model": "...", "variant": 0, "label": "<one of ' + ", ".join(LABELS) + '>"}, copying id, model and variant '
        "from the item. No code fences, no commentary.\n\nItems:\n" + "\n".join(lines) + "\n"
    )


def parse_reply(text, wanted):
    """Validate a reply against the requested keys. Returns (labels {key: label}, invalid set of keys)."""
    seen = defaultdict(list)
    for line in text.splitlines():
        line = line.strip().strip(",")
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            row = json.loads(line)
            key = (row["id"], row["model"], int(row.get("variant", 0)))
        except (ValueError, KeyError, TypeError):
            continue
        seen[key].append(row.get("label"))
    labels, invalid = {}, set()
    for key in wanted:
        values = seen.get(key, [])
        if len(values) == 1 and values[0] in LABELS:
            labels[key] = values[0]
        else:
            invalid.add(key)
    return labels, invalid


def run_codex(codex, prompt, scratch, tag):
    prompt_path, out_path = scratch / f"{tag}.prompt.txt", scratch / f"{tag}.out.md"
    prompt_path.write_text(prompt, encoding="utf-8", newline="\n")
    out_path.unlink(missing_ok=True)
    with prompt_path.open("rb") as stdin:
        result = subprocess.run(
            [codex, "exec", "-s", "read-only", "--skip-git-repo-check", "-m", JUDGE_MODEL,
             "-c", f'model_reasoning_effort="{EFFORT}"', "-C", str(scratch), "-o", str(out_path), "-"],
            stdin=stdin, capture_output=True, timeout=3600,
        )
    if result.returncode != 0:
        print("codex exit", result.returncode, result.stderr.decode("utf-8", "replace")[-500:], flush=True)
    return out_path.read_text(encoding="utf-8") if out_path.exists() else ""


def judge_sol(codex, scratch):
    items = build_items(load_runs(), Judge("judge_sol.jsonl", "judge_sol_r5.jsonl"))
    gpt = Judge("judge_sol.jsonl", "judge_sol_r5.jsonl")
    todo = variants(pending_triples(items, gpt))
    rubric = (R4_OUT / "judge_rubric.md").read_text(encoding="utf-8")
    meta = json.loads(SOL_META.read_text(encoding="utf-8")) if SOL_META.exists() else {"batches": []}
    version = subprocess.run([codex, "--version"], capture_output=True, text=True).stdout.strip()
    meta.update(model=JUDGE_MODEL, reasoning_effort=EFFORT, cli_version=version, target_batch_size=BATCH,
                rubric=rel(R4_OUT / "judge_rubric.md"), unique_triples_to_judge_at_start=meta.get("unique_triples_to_judge_at_start", len(todo)))
    meta.setdefault("started", datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    scratch.mkdir(parents=True, exist_ok=True)
    start = len(meta["batches"])
    for number, offset in enumerate(range(0, len(todo), BATCH), 1):
        batch = todo[offset:offset + BATCH]
        record = dict(batch=start + number, size=len(batch), attempts=[])
        got = {}
        wanted = [(t["id"], t["model"], t["variant"]) for t in batch]
        remaining = list(batch)
        for attempt in (1, 2):
            reply = run_codex(codex, prompt_for(remaining, rubric), scratch, f"b{start + number}a{attempt}")
            labels, invalid = parse_reply(reply, [(t["id"], t["model"], t["variant"]) for t in remaining])
            got.update(labels)
            record["attempts"].append(dict(asked=len(remaining), valid=len(labels), invalid_or_missing=len(invalid)))
            remaining = [t for t in remaining if (t["id"], t["model"], t["variant"]) in invalid]
            print(f"batch {start + number} attempt {attempt}: asked {record['attempts'][-1]['asked']} valid {len(labels)} "
                  f"bad {len(invalid)}", flush=True)
            if not remaining:
                break
        record["retries"] = len(record["attempts"]) - 1
        meta["batches"].append(record)
        if remaining:
            SOL_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            sys.exit(f"batch {start + number} still has {len(remaining)} invalid or missing items after one retry; nothing filled in")
        assert set(got) == set(wanted)
        with SOL.open("a", encoding="utf-8", newline="\n") as target:
            for t in batch:
                target.write(json.dumps(dict(id=t["id"], model=t["model"], response_sha1=sha(t["response"]),
                                             label=got[(t["id"], t["model"], t["variant"])]), ensure_ascii=False) + "\n")
        meta["finished"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        meta["date"] = meta["finished"][:10]
        SOL_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def write_items(items):
    OUT.mkdir(exist_ok=True)
    with ITEMS.open("w", encoding="utf-8", newline="\n") as target:
        for item in items:
            target.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="build", choices=("build", "sol"))
    parser.add_argument("codex", nargs="?")
    parser.add_argument("--scratch", default=None)
    args = parser.parse_args()
    if args.command == "sol":
        from pathlib import Path
        judge_sol(args.codex, Path(args.scratch))
    runs = load_runs()
    gpt = Judge("judge_sol.jsonl", "judge_sol_r5.jsonl")
    items = build_items(runs, gpt)
    write_items(items)
    triples = unique_triples(items)
    pending = pending_triples(items, gpt)
    r4_items = {(r["id"], r["model"]): r["response"] for r in jsonl(R4_OUT / "judge_items.jsonl")}
    same_as_original = sum(r4_items[(i["id"], i["model"])] == i["response"] for i in items)
    reused = sum(r4_items[(t["id"], t["model"])] == t["response"] for t in triples)
    llama = Judge("judge_llama.jsonl", "judge_llama_r5.jsonl")
    print(f"repeat items: {len(items)} ({Counter(i['run'] for i in items)}); items with strict_grade pending the judge: "
          f"{sum(i['strict_grade'] is None for i in items)}")
    print(f"items whose response equals the judged original response: {same_as_original}")
    print(f"unique (model, id, response) triples: {len(triples)}; reusing round-four labels: {reused}; "
          f"round-five GPT labels written: {len(gpt.r5)}; still to judge (GPT): {len(pending)}")
    print(f"still to judge (llama): {len(pending_triples(items, llama))}")


if __name__ == "__main__":
    main()
