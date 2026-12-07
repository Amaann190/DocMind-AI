"""Round eight, E9: near-topic queries checked as unanswerable by two LLM judges, and X recomputed on the verified subset, per the "R8 pre-registration".

Run from the repo root: see the command at the top of out/e9_verified.md.
Reads `paper/results/round8/judge-<collection>-<qwen3-8b|gemma3-4b>.jsonl` (+ `.done.json`, `.meta.json`), the saved per-query gate scores of rounds 5-7
(sweeps, cross-encoder cache, sufficiency runs; rebuilt by `gates8.py`) and the round-8 stock sweeps / E10 cross-encoder scores where finished. No model is called.
"""

import sys

import numpy as np

from common8 import COLLECTIONS, PENDING, R8, Numbers, header8, jsonl, load, pct, rel, stats, table, write_md
import gates8
from common7 import gate_rows_from_text, earlier_gate_rows

SCRIPT = "e9_verified.py"
MD = "e9_verified.md"
JUDGES = ("qwen3-8b", "gemma3-4b")
JUDGE_LABEL = {"qwen3-8b": "qwen3:8b (thinking off)", "gemma3-4b": "gemma3:4b"}


def read_judge(ds, judge):
    path = R8 / f"judge-{ds}-{judge}.jsonl"
    done = R8 / f"judge-{ds}-{judge}.done.json"
    assert done.exists(), f"{done} missing: judge run not finished"
    meta = load(R8 / f"judge-{ds}-{judge}.jsonl.meta.json")
    out = {"near_topic": {}, "validation": {}}
    trunc = 0
    for r in jsonl(path):
        assert r["id"] not in out[r["group"]], ("duplicate", ds, judge, r["id"])
        out[r["group"]][r["id"]] = r["answer"]
        trunc += bool(r.get("truncated"))
    return out, trunc, meta, path, done


def counts(answers):
    vals = list(answers.values())
    return {"n": len(vals), "yes": vals.count("Yes"), "no": vals.count("No"), "unparsed": sum(v is None for v in vals)}


def main():
    nums = Numbers("e9", MD, "paper/results/round8/judge-<collection>-<qwen3-8b|gemma3-4b>.jsonl (answer); gate decisions from the sweeps, scores and stock sweeps listed in the md header")
    notes = []
    judged, inputs, metas, trunc = {}, [], {}, {}
    for ds in COLLECTIONS:
        for j in JUDGES:
            judged[(ds, j)], trunc[(ds, j)], metas[(ds, j)], p, d = read_judge(ds, j)
            inputs += [rel(p), rel(d)]
    prompts = {m["prompt"] for m in metas.values()}
    assert len(prompts) == 1 and all(m["top_docs"] == 5 and m["word_budget"] == 300 and m["temperature"] == 0 for m in metas.values())
    parts = [header8(SCRIPT, inputs, "E9: near-topic queries checked as unanswerable by two LLM judges; X recomputed (round eight)")]
    parts.append(
        "Pre-registered (R8 pre-registration, E9; `.claude/plans/claims.md`). **Judges** (LLM judges used nowhere else in the paper): qwen3:8b (thinking off) and gemma3:4b, temperature 0, one call "
        "per query, one-word answer, `think: false` for qwen3. **Passages**: the top 5 documents of the query's near-topic list (nomic `refill_hybrid_no_floor`, judged documents removed), 300 words each, "
        "in the fixed prompt (identical in all 8 `.meta.json` files, asserted). **Verified unanswerable** = both judges answer No (an unparsed reply is not a No). **Validation**: the same "
        "judges on 100 answerable test queries per collection (`beir.sample(seed 13)`) shown their top 5 documents with the judged documents present; their Yes rates show whether they "
        "recognise an answer. **X**: every held-out calibrated gate's near-topic rejection (all rounds) is recomputed on the verified subset per collection; if any held-out calibrated gate rejects a "
        "majority of verified near-topic queries while keeping >= 90% of the answerable queries, Lesson 4 / the conclusion change to say so. Agreement between the judges is descriptive (counts and "
        "Cohen's kappa). All labels are produced by the two LLM judges; no person labelled or checked any query.")
    parts.append("## Readings")
    parts.append(
        "1. **Gate set**: \"every gate's near-topic rejection (all rounds, held-out calibrated rows)\" = every gate whose threshold is set on the 100 calibration queries by the 98% Hit@10 rule and for which "
        "a per-query near-topic decision exists: DocMind floor f* (grid, continuous), max-similarity (grid, continuous), cross-encoder gate, LLM sufficiency (qwen2.5:7b prompt 1, llama3.1:8b prompt 1, "
        "qwen2.5:7b prompt 2; nomic, as run; FiQA qwen2.5:7b prompt 1), both embedders where the gate exists, plus the E8 stock-LlamaIndex cutoffs (grid, continuous) and the E10 FiQA cross-encoder "
        "gate when finished. The classifier cannot score near-topic queries. Matched-retention rows (thresholds set on evaluation queries, descriptive) are not recomputed; in round 7 none exceeded the "
        "held-out maximum.\n"
        "2. **Judged lists are nomic's**: the judges saw the nomic near-topic lists; the same query ids are used as the near-topic set for the minilm and stock gates (their own retrieval decides whether "
        "they reject).\n"
        "3. **X** is reported as the maximum verified near-topic rejection share over the gate set, per collection and overall, next to the same maximum over the unverified set (reproduction of the round-7 "
        "X = 109/323 for the held-out rows).\n"
        "4. **Answerable kept** is each gate's kept share over all evaluation queries of the collection (unchanged by verification).")

    # ---- judge sections
    verified = {}
    parts.append("## 1. Judge answers on the near-topic queries")
    rows, kappa_rows = [], []
    for ds in COLLECTIONS:
        q, g = judged[(ds, "qwen3-8b")]["near_topic"], judged[(ds, "gemma3-4b")]["near_topic"]
        assert list(q) == list(g) or set(q) == set(g), ds
        ids = list(q)
        cq, cg = counts(q), counts(g)
        both_no = [i for i in ids if q[i] == "No" and g[i] == "No"]
        both_yes = sum(q[i] == "Yes" and g[i] == "Yes" for i in ids)
        q_only = sum(q[i] == "Yes" and g[i] != "Yes" for i in ids)
        g_only = sum(g[i] == "Yes" and q[i] != "Yes" for i in ids)
        verified[ds] = set(both_no)
        parsed = [i for i in ids if q[i] in ("Yes", "No") and g[i] in ("Yes", "No")]
        kappa = stats.cohen_kappa([q[i] for i in parsed], [g[i] for i in parsed])
        agree = sum(q[i] == g[i] for i in parsed)
        rows.append([ds, len(ids), f"{cq['yes']}/{cq['no']}/{cq['unparsed']}", f"{cg['yes']}/{cg['no']}/{cg['unparsed']}", f"{len(both_no)} ({len(both_no) / len(ids):.1%})", both_yes, q_only, g_only,
                     f"{agree}/{len(parsed)} ({agree / len(parsed):.1%})", f"{kappa:.3f}", f"{trunc[(ds, 'qwen3-8b')]}/{trunc[(ds, 'gemma3-4b')]}"])
        nums.add("E9 near-topic judges", f"{ds}: near-topic queries; qwen3 Yes/No/unparsed; gemma3 Yes/No/unparsed; verified unanswerable (both No); both Yes; Cohen kappa",
                 f"{len(ids)}; {cq['yes']}/{cq['no']}/{cq['unparsed']}; {cg['yes']}/{cg['no']}/{cg['unparsed']}; {len(both_no)} ({len(both_no) / len(ids):.1%}); both Yes {both_yes}; kappa {kappa:.3f}",
                 "1", f"judge-{ds}-*.jsonl group near_topic")
    parts.append(table(["Collection", "Near-topic queries", "qwen3:8b Yes/No/unparsed", "gemma3:4b Yes/No/unparsed", "Verified unanswerable (both No)", "Both Yes", "Only qwen3 Yes", "Only gemma3 Yes",
                        "Judges agree (both parsed)", "Cohen's kappa (descriptive)", "Truncated prompts (qwen3 / gemma3)"], rows))
    parts.append("### Validation on 100 answerable test queries per collection (judged documents present)")
    rows = []
    for ds in COLLECTIONS:
        q, g = judged[(ds, "qwen3-8b")]["validation"], judged[(ds, "gemma3-4b")]["validation"]
        ids = list(q)
        assert set(q) == set(g) and len(ids) == 100, ds
        cq, cg = counts(q), counts(g)
        both = sum(q[i] == "Yes" and g[i] == "Yes" for i in ids)
        either = sum(q[i] == "Yes" or g[i] == "Yes" for i in ids)
        rows.append([ds, 100, f"{cq['yes']}/100", f"{cg['yes']}/100", f"{both}/100", f"{either}/100", cq["unparsed"] + cg["unparsed"]])
        nums.add("E9 validation (answerable queries)", f"{ds}: Yes by qwen3 / gemma3 / both / either (of 100)", f"{cq['yes']} / {cg['yes']} / {both} / {either}", "1", f"judge-{ds}-*.jsonl group validation")
    parts.append("Share of the 100 answerable queries each judge answers Yes (the passages contain the answer, since the judged documents are in the top 5 when retrieved; a Yes rate below 100% "
                 "reflects retrieval misses, an answer spread over passages and judge strictness).")
    parts.append(table(["Collection", "Queries", "qwen3:8b Yes", "gemma3:4b Yes", "Both Yes", "Either Yes", "Unparsed replies (both judges)"], rows))

    # ---- gates
    all_rows, ce_records = [], gates8._ce_records()
    for ds in COLLECTIONS:
        all_rows += gates8.collect(ds, ce_records, notes)
    # reproduction check vs the committed md outputs
    earlier = earlier_gate_rows()
    e6 = gate_rows_from_text("round7/out/e6_prompt2.md", (gates8.R5.parent.parent / "analysis" / "round7" / "out" / "e6_prompt2.md").read_text(encoding="utf-8"))
    import json
    e5 = json.loads((gates8.R5.parent.parent / "analysis" / "round7" / "out" / "e5_gate_rows.json").read_text(encoding="utf-8"))
    known = {(r[2], tuple(r[5])) for r in earlier + e6 if r[5]} | {(r["run"], tuple(r["near"])) for r in e5 if r["near"]}
    checked = [r for r in all_rows if not r["source"].startswith("round8")]
    unmatched = [r for r in checked if (r["run"], (sum(r["near"].values()), len(r["near"]))) not in known]

    parts.append("## 2. X recomputed on the verified subset (held-out calibrated gates)")
    pend = sorted(set(notes))
    if pend:
        parts.append("**PENDING / missing gate inputs**: " + "; ".join(pend) + ". Rerun this script when they are finished.")
    parts.append(f"Gate rows: {len(all_rows)} (collection x embedder x gate). Reproduction check against the round-5/6/7 committed outputs: {len(checked) - len(unmatched)} of {len(checked)} rounds-5-7 rows "
                 "have a near-topic count (k/n) that appears in the committed tables for the same run (the others are gates not tabulated there, e.g. the continuous variants, listed below).")
    if unmatched:
        parts.append("Not found in the committed tables (computed here, not cross-checked): " + "; ".join(f"{r['run']}: {r['gate']} ({sum(r['near'].values())}/{len(r['near'])})" for r in unmatched))
    result = {}
    fired = []
    max_old = (None, -1)
    for ds in COLLECTIONS:
        v = verified[ds]
        n_ver = len(v)
        table_rows = []
        for r in (x for x in all_rows if x["ds"] == ds):
            assert set(r["near"]) >= v, (ds, r["gate"])
            k_all = sum(r["near"].values())
            n_all = len(r["near"])
            k_v = sum(r["near"][i] for i in v)
            kept_share = r["kept"][0] / r["kept"][1]
            maj = 2 * k_v > n_ver
            hit = maj and kept_share >= 0.9
            if hit:
                fired.append((ds, r))
            table_rows.append((k_v / n_ver, [r["run"], r["source"], r["gate"], pct(*r["kept"]), pct(k_all, n_all), pct(k_v, n_ver), "FIRES" if hit else ("majority, kept < 90%" if maj else "")]))
            result.setdefault(ds, []).append((k_v / n_ver, k_all / n_all, r, k_v, n_ver, k_all, n_all))
        table_rows.sort(key=lambda x: -x[0])
        parts.append(f"### {ds}: {n_ver} verified of {len(judged[(ds, 'qwen3-8b')]['near_topic'])} near-topic queries")
        parts.append(table(["Run", "Source", "Gate", "Answerable kept", "Near-topic rejected (all queries)", "Near-topic rejected (verified subset)", "Majority at >= 90% kept"], [r for _, r in table_rows]))
    # X
    parts.append("## 3. X and the pre-registered rule")
    rows = []
    best_new, best_old = None, None
    for ds in COLLECTIONS:
        top_new = max(result[ds], key=lambda x: x[0])
        top_old = max(result[ds], key=lambda x: x[1])
        rows.append([ds, f"{pct(top_old[5], top_old[6])}", f"{top_old[2]['run']}: {top_old[2]['gate']}", f"{pct(top_new[3], top_new[4])}", f"{top_new[2]['run']}: {top_new[2]['gate']}",
                     pct(*top_new[2]["kept"])])
        nums.add("E9 X per collection", f"{ds}: max near-topic rejection, all queries / verified subset (gate; answerable kept)",
                 f"{pct(top_old[5], top_old[6])} / {pct(top_new[3], top_new[4])} ({top_new[2]['run']}: {top_new[2]['gate']}; kept {pct(*top_new[2]['kept'])})", "3")
        best_new = top_new if best_new is None or top_new[0] > best_new[0] else best_new
        best_old = top_old if best_old is None or top_old[1] > best_old[1] else best_old
    parts.append(table(["Collection", "Max near-topic rejection, all queries", "Gate", "Max near-topic rejection, verified subset", "Gate", "Answerable kept (verified-max gate)"], rows))
    parts.append(f"**X (all queries, same gate set) = {pct(best_old[5], best_old[6])}**, {best_old[2]['run']}: {best_old[2]['gate']} (round-7 held-out X = 109/323 (33.7%), nfcorpus / nomic, "
                 "sufficiency qwen2.5:7b prompt 1).")
    parts.append(f"**X recomputed on the verified subsets = {pct(best_new[3], best_new[4])}** ({best_new[0]:.1%}), {best_new[2]['run']}: {best_new[2]['gate']}, answerable kept {pct(*best_new[2]['kept'])}.")
    nums.add("E9 X", "X on all queries (same gate set) / X on verified subsets", f"{pct(best_old[5], best_old[6])} / {pct(best_new[3], best_new[4])} ({best_new[2]['run']}: {best_new[2]['gate']})", "3")
    n_major = sum(1 for ds in COLLECTIONS for x in result[ds] if 2 * x[3] > x[4])
    def fired_text(ds, r):
        v = verified[ds]
        k = sum(r["near"][i] for i in v)
        lo, hi = stats.wilson(k, len(v))
        return f"{r['run']}: {r['gate']} (verified near-topic rejected {pct(k, len(v))}, Wilson 95% [{lo:.1%}, {hi:.1%}]; answerable kept {pct(*r['kept'])})"
    verdict = ("FIRED: " + "; ".join(fired_text(ds, r) for ds, r in fired)) if fired else "NOT fired"
    parts.append(f"Gate rows rejecting a majority (> 50%) of the verified near-topic queries: {n_major}; of these, rows keeping at least 90% of the answerable queries: {len(fired)}.")
    parts.append(f"**Pre-registered rule (a held-out calibrated gate rejecting a majority of verified near-topic queries while keeping >= 90% of answerable ones): {verdict}.** "
                 + ("Lesson 4 / the conclusion keep their wording with X replaced by the verified-subset maximum above." if not fired else "Lesson 4 / the conclusion change to say so."))
    nums.add("E9 rule", "Majority of verified near-topic rejected at >= 90% answerable kept", f"{verdict}; rows with a majority: {n_major}", "3")
    # descriptive sensitivity: other definitions of "verified"
    parts.append("### Descriptive sensitivity: other definitions of the verified subset (not the pre-registered one)")
    rows = []
    for name, rule in (("both judges No (pre-registered)", lambda q, g, i: q[i] == "No" and g[i] == "No"), ("qwen3:8b No", lambda q, g, i: q[i] == "No"),
                       ("gemma3:4b No", lambda q, g, i: g[i] == "No")):
        n_fire, n_maj, sizes = 0, 0, []
        for ds in COLLECTIONS:
            q, g = judged[(ds, "qwen3-8b")]["near_topic"], judged[(ds, "gemma3-4b")]["near_topic"]
            v = {i for i in q if rule(q, g, i)}
            sizes.append(len(v))
            for r in (x for x in all_rows if x["ds"] == ds):
                k = sum(r["near"][i] for i in v)
                maj = 2 * k > len(v)
                n_maj += maj
                n_fire += maj and r["kept"][0] >= 0.9 * r["kept"][1]
        rows.append([name, ", ".join(f"{ds} {n}" for ds, n in zip(COLLECTIONS, sizes, strict=True)), n_maj, n_fire])
    parts.append("Gate rows rejecting a majority of the subset, and of those keeping >= 90% of answerable queries, when \"verified\" is defined by one judge only (a larger, less strict subset). "
                 "Reported for context; the paper rule uses the pre-registered definition.")
    parts.append(table(["Definition of the verified subset", "Subset sizes", "Gate rows with a majority rejected", "Of these keeping >= 90% answerable"], rows))
    # verified counts summary
    parts.append("## 4. Verified counts (for the paper)")
    parts.append(table(["Collection", "Near-topic queries", "Verified unanswerable", "Share"], [[ds, len(judged[(ds, 'qwen3-8b')]['near_topic']), len(verified[ds]),
                                                                                                    f"{len(verified[ds]) / len(judged[(ds, 'qwen3-8b')]['near_topic']):.1%}"] for ds in COLLECTIONS]))
    nums.write()
    write_md(MD, parts)
    print("X old", pct(best_old[5], best_old[6]), "X new", pct(best_new[3], best_new[4]), verdict)


if __name__ == "__main__":
    sys.exit(main())
