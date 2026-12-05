"""Round seven: compile out/SUMMARY.md from the number registries written by e3 / e4 / e5 / e6 / mxbai scripts.

Run from the repo root: see the command at the top of out/SUMMARY.md (run the five analysis scripts first; `run_all7.sh` runs everything).
No model is called; no number is typed here except the labels.
"""

import json
import sys

from common7 import OUT7, R7, fiqa_sweep_path, run_command

SOURCES = ("e4", "e3", "e5", "e6", "mxbai")
MD_OF = {"e4": "e4_wordmix.md", "e3": "e3_noevidence.md", "e5": "e5_fiqa.md", "e6": "e6_prompt2.md", "mxbai": "mxbai_traindev.md"}


def main():
    items, missing = [], []
    for src in SOURCES:
        path = OUT7 / f"numbers_{src}.json"
        if not path.exists():
            missing.append(src)
            continue
        items += json.loads(path.read_text(encoding="utf-8"))
    if missing:
        raise SystemExit(f"missing number registries {missing}: run the corresponding scripts first (run_all7.sh)")
    by_topic = {}
    for it in items:
        by_topic.setdefault(it["topic"], []).append(it)
    lines = ["# Round 7: SUMMARY of every number the paper copies", "",
             "Produced by `paper/analysis/round7/summary7.py` from the registries the analysis scripts write (`out/numbers_*.json`). "
             "Rerun from the repository root (Git Bash), all scripts in order:", "", "```", "bash paper/analysis/round7/run_all7.sh", "```", "",
             "or this step alone (after the five scripts): `" + run_command("summary7.py") + "`.", "",
             "Every value below is computed by the named script from saved results; the *Source* column is the md file in this folder and the section "
             "number (or letter) inside it. Thresholds set on evaluation queries (matched retention) are descriptive; the quality-bounded floor rule is "
             "post hoc; SQuAD comparisons are exploratory. Counts are k/n.", ""]
    # status
    pending = [e for e in ("nomic", "minilm") if not fiqa_sweep_path(e, True).exists()]
    lines += ["## Status and flags", ""]
    lines.append("- FiQA minilm plain baselines: " + ("PENDING (run still going): `sweep-fiqa-all-minilm-latest-plain-round4-refill.json` absent; rerun `e5_fiqa.py` "
                                                       "(then `e6_prompt2.py`, `summary7.py`) when it appears." if "minilm" in pending else "present; included in e5_fiqa.md section 1."))
    for it in by_topic.get("E4 data quality", []):
        if not it["value"].startswith("0 of"):
            lines.append(f"- E4 data-quality flag, {it['label']}: {it['value']} ({it['md']} section {it['section']}); the primary numbers keep them as "
                         "pre-registered, a sensitivity row without them is in the same section.")
    lines.append("- E3 caveat to state in the paper: gate decisions use saved research-pipeline scores (judged documents of each query removed), while the "
                 "chat model sees DocMind's retrieval from the index without all 100 claims' judged documents; items (b) are not verified unanswerable.")
    lines.append("")
    # rules
    lines += ["## Pre-registered rules and what they give", ""]
    rule_topics = [("E4 primary", "E4 wording rule (per model, Holm over 3)"), ("E3 rule", "E3 'catches missing evidence' (2 of 3 models on items a)"),
                   ("E5 rule", "E5 fusion result on FiQA"), ("E6 rule X", "E6 / Lesson 4: X and the majority-at-90% rule")]
    for topic, title in rule_topics:
        lines += [f"**{title}**", ""]
        for it in by_topic.get(topic, []):
            lines.append(f"- {it['label']}: {it['value']} (`{it['md']}`, section {it['section']})")
        lines.append("")
    # all numbers
    lines += ["## All numbers", ""]
    for topic, group in by_topic.items():
        lines += [f"### {topic}", "", "| Number | Value | Source (md, section) |", "|---|---|---|"]
        for it in group:
            lines.append(f"| {it['label']} | {it['value'].replace('|', '/')} | `{it['md']}` {it['section']} |")
        lines.append("")
    (OUT7 / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT7 / "SUMMARY.md", f"{len(items)} numbers")


if __name__ == "__main__":
    sys.exit(main())
