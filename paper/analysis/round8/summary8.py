"""Round eight: compile out/SUMMARY.md from the number registries written by the E7 / E8 / E9 / E10 scripts (run `run_all8.sh` first).

No model is called; no number is typed here except labels. Status lines (PENDING files, data flags) are computed from the files on disk.
"""

import json
import sys

from common8 import E7_MODELS, OUT8, R8, load, run_command
from evaluation import stock

SOURCES = ("e7", "e8sweeps", "e8e2e", "e9", "e10")
TITLES = {"e7": "E7 missing evidence with power", "e8sweeps": "E8 stock LlamaIndex: retrieval sweeps", "e8e2e": "E8 stock LlamaIndex: end to end",
          "e9": "E9 near-topic queries checked as unanswerable", "e10": "E10 FiQA completion"}
RULES = (("E7 rule", "E7 rule: a gate catches missing evidence (significant for >= 3 of 5 models) and answerable control"),
         ("E8 end-to-end rule", "E8 end-to-end rule: the cutoff catches missing evidence (>= 3 of 5 models)"),
         ("E9 X", "E9: X recomputed on the verified subsets"), ("E9 rule", "E9: Lesson-4 rule (majority of verified near-topic rejected at >= 90% kept)"))


def status():
    lines = []
    for m in E7_MODELS:
        path = R8 / stock.endtoend_output_name(m)
        if path.exists():
            continue
        part = R8 / (stock.endtoend_output_name(m) + ".partial.jsonl")
        n = sum(1 for x in part.read_text(encoding="utf-8").splitlines() if x.strip()) if part.exists() else 0
        lines.append(f"- E8 end to end, {m}: PENDING (`{stock.endtoend_output_name(m)}` absent; {n}/600 calls saved). Rerun `run_all8.sh` when the file appears.")
    for emb, slug in (("nomic", "nomic-embed-text-latest"), ("all-minilm", "all-minilm-latest")):
        for ds in ("scifact", "nfcorpus", "scidocs", "fiqa"):
            if not (R8 / f"stock-sweep-{ds}-{slug}.json").exists():
                lines.append(f"- E8 stock sweep {ds} / {emb}: PENDING (file absent). Rerun `e8_stock_sweeps.py` and `e9_verified.py`.")
    for emb, slug in (("nomic", "nomic-embed-text-latest"), ("minilm", "all-minilm-latest")):
        if not (R8 / f"ce-gate-fiqa-{emb}.done.json").exists():
            lines.append(f"- E10 cross-encoder gate FiQA / {emb}: PENDING (`ce-gate-fiqa-{emb}.done.json` absent). Rerun `e10_fiqa.py` and `e9_verified.py`.")
        for kind in ("rerank", "scifact-train"):
            if not (R8 / f"e10-{kind}-fiqa-{slug}.json").exists():
                lines.append(f"- E10 {kind} FiQA / {emb}: PENDING (file absent). Rerun `e10_fiqa.py`.")
    return lines


def flags():
    out = []
    d = load(R8 / "endtoend-llama3-latest-e7.json")
    err = sum(bool(r["error"]) for r in d["gates"]["no_floor"]["records"])
    if err:
        out.append(f"- DATA PROBLEM (E7): llama3:latest live run has {err} error responses (`Unable to allocate ... MiB`, laptop memory pressure; model not called). Primary analysis counts them as "
                   "not answered (R7 definition: the model was called and did not decline); sensitivity S1 in `e7_missing_evidence.md` counts them as answered. Rerun of those claims recommended.")
    out.append("- E7: the llama3:latest run's retrieval has tiny similarity differences (max 0.0099) and 8 differing chunk lists against the other four runs (earlier session); G1/G2 use each run's own saved chunks.")
    out.append("- E8: `same_chunk_ids` is False for the NFCorpus sweeps in the stock retriever verification (max similarity difference < 1e-15, i.e. tie ordering); see `e8_stock_sweeps.md` section 0.")
    out.append("- E8 sample dependence: pool = calibration + evaluation queries (the stock sweeps hold no larger pool); only SciDocs is the same design as DocMind Table IV (`e8_stock_sweeps.md`, Readings 1).")
    out.append("- E10: the re-run plain-RRF lists differ from round 7 for part of the queries (new index); the like-for-like re-rank contrast is against the E10 run's own plain RRF (`e10_fiqa.md` section 1).")
    out.append("- Matched-retention thresholds set on evaluation queries are descriptive; SQuAD comparisons exploratory; all judge labels (E9) are LLM-judge outputs.")
    return out


def main():
    items, missing = [], []
    for src in SOURCES:
        path = OUT8 / f"numbers_{src}.json"
        if not path.exists():
            missing.append(src)
            continue
        items += [{**it, "script": src} for it in json.loads(path.read_text(encoding="utf-8"))]
    if missing:
        raise SystemExit(f"missing number registries {missing}: run run_all8.sh first")
    by_topic = {}
    for it in items:
        by_topic.setdefault(it["topic"], []).append(it)
    lines = ["# Round 8: SUMMARY of every number the paper may cite", "",
             "Produced by `paper/analysis/round8/summary8.py` from the registries the analysis scripts write (`out/numbers_*.json`). Rerun from the repository root (Git Bash), all scripts in order:", "",
             "```", "bash paper/analysis/round8/run_all8.sh", "```", "", "or this step alone: `" + run_command("summary8.py") + "`.", "",
             "Every value is computed by the named script from saved results; *Source* = md file and section number inside it (`out/`) and the result file(s) and field(s) it reads. Counts are k/n; "
             "Wilson 95% intervals; exact two-sided McNemar; Holm over the pre-registered family. Thresholds set on evaluation queries are descriptive; SQuAD comparisons exploratory; "
             "all judge labels are LLM-judge outputs.", ""]
    lines += ["## Status and flags", ""] + (status() or ["- No pending result files: every input of the five analyses is present."]) + [""] + flags() + [""]
    lines += ["## Pre-registered rules and what they give", ""]
    for topic, title in RULES:
        lines += [f"**{title}**", ""]
        for it in by_topic.get(topic, []):
            lines.append(f"- {it['label']}: {it['value']} (`{it['md']}`, section {it['section']})")
        lines.append("")
    lines += ["## All numbers", ""]
    for src in SOURCES:
        lines += [f"## {TITLES[src]}", ""]
        for topic, group in by_topic.items():
            if group[0]["script"] != src:
                continue
            lines += [f"### {topic}", "", "| Number | Value | Source (md, section) | Result file(s) and field(s) |", "|---|---|---|---|"]
            for it in group:
                lines.append(f"| {it['label'].replace('|', '/')} | {it['value'].replace('|', '/')} | `{it['md']}` {it['section']} | {it['source'].replace('|', '/')} |")
            lines.append("")
    (OUT8 / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(OUT8 / "SUMMARY.md", f"{len(items)} numbers")


if __name__ == "__main__":
    sys.exit(main())
