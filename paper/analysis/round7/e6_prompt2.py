"""Round seven, E6: second sufficiency prompt (qwen2.5:7b, prompt P2) and the pre-registered maximum near-topic rejection X.

Run from the repo root: see the command at the top of out/e6_prompt2.md (`python paper/analysis/round7/e6_prompt2.py`).
Needs `out/e5_gate_rows.json` (written by `e5_fiqa.py`, run it first). Reads `paper/results/round7/sufficiency-<dataset>-qwen2.5-7b-p2.jsonl`
(+ `.done.json`), the round-5 qwen2.5:7b prompt-1 scores and nomic sweeps, and the committed round-5 / round-6 gate outputs for X.
No model is called.
"""

import json
import sys

from common7 import (
    OUT7, R5, R7, Numbers, analysis_with_run, earlier_gate_rows, gate_rows_from_text, header7, lib5, rel, sufficiency_parts, table,
)
from sufficiency_gate import Analysis, done_path, jsonl_path, read_records

SCRIPT = "e6_prompt2.py"
MD = "e6_prompt2.md"
COLLECTIONS = ("scifact", "nfcorpus", "scidocs")
P2_TEXT = ("You will see numbered passages and then a query, which is a question or a claim.\n\nPassages:\n{passages}\n\nQuery: {query}\n\n"
           "Do the passages state the answer to the question, or state evidence that supports or refutes the claim? A passage on the same topic "
           "that does not state it does not count. Answer with one word: Yes or No.")


def p2_path(dataset):
    return R7 / f"sufficiency-{dataset}-qwen2.5-7b-p2.jsonl"


def pct(k, n):
    return f"{k}/{n} ({k / n:.1%})"


def frac(row):
    return row[5][0] / row[5][1]


def main():
    try:
        e5_rows = json.loads((OUT7 / "e5_gate_rows.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit("out/e5_gate_rows.json is missing: run paper/analysis/round7/e5_fiqa.py first") from None
    nums = Numbers("e6", MD)
    analyses2, analyses1, inputs = [], [], []
    for ds in COLLECTIONS:
        path = p2_path(ds)
        done = path.with_name(path.name.removesuffix(".jsonl") + ".done.json")
        meta = json.loads(path.with_name(path.name + ".meta.json").read_text(encoding="utf-8"))
        assert done.exists() and meta["prompt"] == P2_TEXT and meta["prompt_variant"] == "p2" and meta["model"] == "qwen2.5:7b", ds
        a2 = Analysis(ds, read_records(path), False)
        assert a2.complete, (ds, a2.missing)
        analyses2.append(a2)
        a1 = Analysis(ds, read_records(jsonl_path(ds, "qwen2.5:7b", R5)), False)
        assert a1.complete and done_path(ds, "qwen2.5:7b", R5).exists()
        analyses1.append(a1)
        inputs += [rel(path), rel(done), rel(path.with_name(path.name + ".meta.json")), rel(jsonl_path(ds, "qwen2.5:7b", R5)), rel(a2.run.path)]
    inputs += ["paper/analysis/round5/out/{negatives,classifier,cross_encoder_gate,sufficiency_gate,gates_symmetric}.md",
               "paper/analysis/round6/out/sufficiency_gate-llama3.1-8b.md", "paper/analysis/round7/out/e5_gate_rows.json (from e5_fiqa.py)"]
    parts = [header7(SCRIPT, inputs, "E6: second sufficiency prompt (qwen2.5:7b, P2) and the maximum near-topic rejection X, round seven",
                     extra="  # run e5_fiqa.py first")]
    parts.append(
        "Pre-registered design (R7 pre-registration, E6; `.claude/plans/claims.md`): qwen2.5:7b with prompt P2 on SciFact, NFCorpus and SciDocs, the same "
        "groups, top 5 documents, 120 words per document, temperature 0, seed 0, the same threshold rule as the round-5 qwen prompt-1 run (98% Hit@10 "
        "rule on the 100 calibration queries, reference: ungated chunk RRF hits; score = log-odds of P(yes) clipped to [1e-12, 1-1e-12]; gate = "
        "ungated chunk RRF list if score >= threshold, else empty) and the same metrics as `round5/out/sufficiency_gate.md`. The prompt stored "
        "in every `.meta.json` equals the pre-registered P2 text (asserted):")
    parts.append("```\n" + P2_TEXT + "\n```")
    parts.append("Comparison with prompt 1 (section 2) is descriptive. Thresholds are set on the calibration queries only (held-out); matched-retention "
                 "rows in the sufficiency sections set thresholds on the evaluation queries and are descriptive.")

    # ---- 1. P2 sections
    parts.append("## 1. Prompt P2: the round-5 sufficiency analysis")
    sp, info2 = sufficiency_parts(analyses2, "sufficiency P2 (log-odds)")
    parts += [p.replace("## ", "### ", 1) if p.startswith("## ") else p for p in sp]
    info1 = sufficiency_parts(analyses1, "sufficiency P1 (log-odds)")[1]

    # ---- 2. side by side
    parts.append("## 2. Prompt 1 vs prompt 2 side by side (descriptive), held-out calibrated thresholds")
    rows = []
    for ds in COLLECTIONS:
        for tag, info in (("P1", info1[ds]), ("P2", info2[ds])):
            s, run = info["summary"], info["run"]
            rej = {k: s["rej"][k] for k in run.neg_keys}
            rows.append([ds, tag, f"{info['threshold']:.4f}", pct(s["kept"], run.test.n), f"{s['delta'][0]:+.4f} [{s['delta'][1]:+.4f}, {s['delta'][2]:+.4f}]",
                         *[pct(*rej[k]) for k in run.neg_keys], pct(*s["near"]), f"{info['auroc'][run.labels[0]]:.3f}",
                         f"{info['auroc_near']:.3f}", f"{info['median_p_test']:.3g}"])
            nums.add("E6 qwen P1 vs P2", f"{ds} {tag}: threshold; kept; Δ nDCG@10; near-topic rejected; AUROC vs FiQA; AUROC vs near-topic",
                     f"{info['threshold']:.4f}; {s['kept']}/{run.test.n} ({s['kept'] / run.test.n:.1%}); {s['delta'][0]:+.4f} [{s['delta'][1]:+.4f}, {s['delta'][2]:+.4f}]; "
                     f"{s['near'][0]}/{s['near'][1]} ({s['near'][0] / s['near'][1]:.1%}); {info['auroc'][run.labels[0]]:.3f}; {info['auroc_near']:.3f}", "2")
            nums.add("E6 qwen P1 vs P2", f"{ds} {tag}: rejected " + " / ".join(run.labels),
                     "; ".join(pct(*rej[k]) for k in run.neg_keys), "2")
    heads = ["Collection", "Prompt", "Threshold", "Kept", "Δ nDCG@10 [CI]", "FiQA rejected", "Quora rejected", "SQuAD rejected",
             "Near-domain A rejected", "Near-domain B rejected", "Near-topic rejected", "AUROC vs FiQA", "AUROC vs near-topic", "Median p_yes (test)"]
    parts.append("Near-domain order: SciFact -> NFCorpus, SciDocs; NFCorpus -> SciFact, SciDocs; SciDocs -> SciFact, NFCorpus (as in the round-5 tables).")
    parts.append(table(heads, rows))
    # reproduction check: P1 numbers equal the committed round-5 md
    md_rows = gate_rows_from_text("round5/out/sufficiency_gate.md", (OUT7.parent.parent / "round5" / "out" / "sufficiency_gate.md").read_text(encoding="utf-8"))
    ok = []
    for ds in COLLECTIONS:
        s = info1[ds]["summary"]
        m = next(r for r in md_rows if r[1].startswith("B.") and r[2] == f"{ds} / nomic" and r[3].startswith("sufficiency (log-odds) (calibrated"))
        assert m[4] == (s["kept"], info1[ds]["run"].test.n) and m[5] == tuple(s["near"]), (ds, m, s["kept"], s["near"])
        ok.append(ds)
    parts.append("Reproduction check (asserted): the prompt-1 kept and near-topic counts recomputed here equal `round5/out/sufficiency_gate.md` section B for "
                 + ", ".join(ok) + ".")
    parts.append("Saturation: SciFact prompt 1 gave a median test p_yes of 7.44e-06 (threshold at the clip floor, nothing rejected); the P2 median above shows whether "
                 "prompt 2 removes that saturation.")

    # ---- 3. X
    parts.append("## 3. Pre-registered rule: X = maximum near-topic rejection over all gates (Lesson 4)")
    parts.append("Rule fixed before the round-7 runs: Lesson 4 / conclusion keep \"no gate rejected more than X% of on-topic queries without evidence\" "
                 "with X = the maximum over all gates; if any gate rejects a **majority** of near-topic queries while keeping **at least 90%** of the "
                 "answerable queries on a collection, Lesson 4 / conclusion change to say so. Rows are every gate row with an 'Answerable kept' and a "
                 "'Near-topic rejected' column in the committed outputs (section B = thresholds from the 100 calibration queries, held-out; section C "
                 "and `gates_symmetric.md` sections 3-5 = thresholds set on the evaluation queries, descriptive), plus the new E6 and FiQA rows. "
                 "`gates_symmetric.md` has no retention column in the near-topic tables (kept = n/a); the classifier cannot score near-topic (n/a).")
    new_e6 = gate_rows_from_text("round7/out/e6_prompt2.md", "\n\n".join(parts))
    new_e6 = [r for r in new_e6 if "P2" in r[3] or r[3].startswith("Max-sim") or r[3].startswith("DocMind")]  # all rows of the P2 sections
    e6_rows = [tuple(r) for r in new_e6]
    fiqa_rows = [(r["source"], r["section"], r["run"], r["gate"], tuple(r["kept"]) if r["kept"] else None, tuple(r["near"]) if r["near"] else None)
                 for r in e5_rows]
    earlier = [r for r in earlier_gate_rows() if r[5]]
    groups = (("all earlier gates (rounds 5-6)", earlier), ("E6 (qwen2.5:7b prompt 2) sections", [r for r in e6_rows if r[5]]),
              ("FiQA rows (E5)", [r for r in fiqa_rows if r[5]]))
    summary_rows = []
    for name, rows_ in groups:
        top = max(rows_, key=frac)
        summary_rows.append([name, len(rows_), f"{pct(*top[5])}", f"{top[4] and pct(*top[4]) or 'n/a'}", top[0], f"{top[2]}: {top[3]}"])
    parts.append(table(["Group of gates", "Rows with a near-topic rate", "Max near-topic rejection", "Answerable kept in that row", "Source", "Row"], summary_rows))
    allrows = [r for _, rows_ in groups for r in rows_]
    top = max(allrows, key=frac)
    x_text = pct(*top[5])
    parts.append(f"**X (all gates, all rows) = {x_text}**, from {top[0]}, {top[2]}: {top[3]} (answerable kept {pct(*top[4]) if top[4] else 'n/a'}).")
    held = [r for r in allrows if r[1].startswith(("B.", "2.", "3.")) and not r[0].endswith("gates_symmetric.md")]
    top_held = max(held, key=frac)
    parts.append(f"Held-out calibrated rows only: X = {pct(*top_held[5])}, from {top_held[0]}, {top_held[2]}: {top_held[3]}.")
    nums.add("E6 rule X", "X = max near-topic rejection over ALL gates (all rows incl. descriptive matched-retention rows)", f"{x_text}; {top[0]}; {top[2]}: {top[3]}", "3")
    nums.add("E6 rule X", "X over held-out calibrated rows only", f"{pct(*top_held[5])}; {top_held[0]}; {top_held[2]}: {top_held[3]}", "3")
    for name, rows_ in groups:
        t = max(rows_, key=frac)
        nums.add("E6 rule X", f"max near-topic rejection, {name}", f"{pct(*t[5])}; {t[2]}: {t[3]}", "3")
    parts.append("Ten highest near-topic rejection rates over all rows:")
    parts.append(table(["Near-topic rejected", "Answerable kept", "Source", "Section", "Run", "Gate"],
                       [[pct(*r[5]), pct(*r[4]) if r[4] else "n/a", r[0], r[1][:60], r[2], r[3]] for r in sorted(allrows, key=frac, reverse=True)[:10]]))
    majority = [r for r in allrows if 2 * r[5][0] > r[5][1]]
    fired = [r for r in majority if r[4] and r[4][0] >= 0.9 * r[4][1]]
    parts.append(f"Rows rejecting a majority (> 50%) of near-topic queries: {len(majority)}; of these, rows keeping at least 90% of the answerable queries: {len(fired)}.")
    if majority:
        parts.append(table(["Near-topic rejected", "Answerable kept", "Source", "Run", "Gate"],
                           [[pct(*r[5]), pct(*r[4]) if r[4] else "n/a", r[0], r[2], r[3]] for r in majority]))
    verdict = ("FIRED: " + "; ".join(f"{r[2]}: {r[3]}" for r in fired)) if fired else "NOT fired"
    parts.append(f"**Pre-registered Lesson-4 rule (a gate rejecting a majority of near-topic queries while keeping >= 90% of answerable ones): {verdict}.** "
                 + ("The paper wording \"no gate rejected more than X% of on-topic queries without evidence\" stays, with X = " + x_text + "." if not fired else
                    "Lesson 4 / conclusion change to say so."))
    nums.add("E6 rule X", "Lesson-4 rule (majority of near-topic rejected at >= 90% answerable kept)", verdict + f"; rows with a majority: {len(majority)}", "3")
    nums.write()
    OUT7.mkdir(exist_ok=True)
    (OUT7 / MD).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT7 / MD, "X =", x_text, "| rule", verdict)


if __name__ == "__main__":
    sys.exit(main())
