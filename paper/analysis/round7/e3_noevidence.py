"""Round seven, E3: missing evidence end to end (judged documents removed from the SciFact index), per the "R7 pre-registration".

Run from the repo root: see the command at the top of out/e3_noevidence.md (`python paper/analysis/round7/e3_noevidence.py`).
Reads `paper/results/round7/endtoend-<model>-noevidence.json` (per model: conditions floor_0.60 and no_floor, each 100 SciFact claims in
question wording (items a) + 100 NFCorpus test queries (items b)), the round-5 SciFact nomic sweep (max-similarity scores, held-out
calibration) and the round-6 llama3.1:8b sufficiency scores (`paper/results/round6/sufficiency-scifact-llama3.1-8b.jsonl`).
No model is called.
"""

import numpy as np

from common7 import (
    CHAT_MODELS, MODEL_TAGS, OUT7, R5, R6, R7, Numbers, fmt_p, header7, holm, lib5, load, mcnemar, rel, table, wilson_cell,
)
from evaluation.endtoend import parse_verdict_v2
from gates_symmetric import calibrate_ms
from sufficiency_gate import Analysis, done_path, jsonl_path, logodds, read_records

SCRIPT = "e3_noevidence.py"
MD = "e3_noevidence.md"
LABELS = ("SUPPORT", "CONTRADICT")
GATES = ("floor_0.60", "max-sim", "sufficiency llama3.1:8b")


def answered(record):
    """Primary outcome: the model was called and did not decline (not refused)."""
    return not record["refused"]


def verdict_of(record):
    return None if record["refused"] else parse_verdict_v2(record["answer"])


def main():
    nums = Numbers("e3", MD)
    data = {}
    for model in CHAT_MODELS:
        path = R7 / f"endtoend-{MODEL_TAGS[model]}-noevidence.json"
        d = load(path)
        assert set(d["gates"]) == {"floor_0.60", "no_floor"}, model
        for cond, g in d["gates"].items():
            kinds = [r["kind"] for r in g["records"]]
            assert kinds.count("scifact") == 100 and kinds.count("nfcorpus_near") == 100 and len(kinds) == 200, (model, cond)
        ids = {c: [r["id"] for r in g["records"]] for c, g in d["gates"].items()}
        assert ids["floor_0.60"] == ids["no_floor"], model
        assert all(r["query"].startswith("Is it true that ") for r in d["gates"]["no_floor"]["records"] if r["kind"] == "scifact"), model
        assert all(r["verdict"] == verdict_of(r) for g in d["gates"].values() for r in g["records"] if r["kind"] == "scifact"), model
        data[model] = (d, path)
    d0 = data[CHAT_MODELS[0]][0]
    claim_ids = [r["id"] for r in d0["gates"]["no_floor"]["records"] if r["kind"] == "scifact"]
    near_ids = [r["id"] for r in d0["gates"]["no_floor"]["records"] if r["kind"] == "nfcorpus_near"]
    for d, _ in data.values():
        assert [r["id"] for r in d["gates"]["no_floor"]["records"] if r["kind"] == "scifact"] == claim_ids
        assert [r["id"] for r in d["gates"]["no_floor"]["records"] if r["kind"] == "nfcorpus_near"] == near_ids
        assert d["removed_judged"]["count"] == d0["removed_judged"]["count"] and d["removed_judged"]["ids"] == d0["removed_judged"]["ids"]

    # ---- offline gate decisions from the saved round-5 / round-6 scores
    sufficiency_path, sufficiency_done = jsonl_path("scifact", "llama3.1:8b", R6), done_path("scifact", "llama3.1:8b", R6)
    assert sufficiency_done.exists()
    analysis = Analysis("scifact", read_records(sufficiency_path), False)
    assert analysis.complete
    run = analysis.run
    t_ms, ref_ms, got_ms = calibrate_ms(run, True)
    t_ms_cont = calibrate_ms(run, False)[0]
    scorer = analysis.scorer()
    t_suff, ref_suff, got_suff = lib5.calibrate_score(scorer["calib"], run.calib.rrf_hit)
    near_group = run.rows["neg_near_nfcorpus"]
    assert set(claim_ids) <= set(run.rows["test"]) and set(near_ids) <= set(near_group), "item ids missing from the saved scores"
    for qid, rec in zip(claim_ids, [r for r in d0["gates"]["no_floor"]["records"] if r["kind"] == "scifact"], strict=True):
        assert run.rows["test"][qid]["query"] == rec["claim"], qid
    for qid, rec in zip(near_ids, [r for r in d0["gates"]["no_floor"]["records"] if r["kind"] == "nfcorpus_near"], strict=True):
        assert near_group[qid]["query"] == rec["query"], qid

    def near_ms(qid):
        v = run.rows["test"][qid]["near_topic"]["max_dense_similarity"]
        return -np.inf if v is None else float(v)

    score = {"a": {"max-sim": {i: near_ms(i) for i in claim_ids},
                   "sufficiency llama3.1:8b": {i: logodds(analysis.by_group["near_topic"][i]["p_yes"]) for i in claim_ids}},
             "b": {"max-sim": {i: float(near_group[i]["scores"]["max_dense_similarity"]) for i in near_ids},
                   "sufficiency llama3.1:8b": {i: logodds(analysis.by_group["neg_near_nfcorpus"][i]["p_yes"]) for i in near_ids}}}
    thr = {"max-sim": t_ms, "sufficiency llama3.1:8b": t_suff}
    reject = {s: {g: {i: bool(v < thr[g]) for i, v in score[s][g].items()} for g in thr} for s in score}
    items = {"a": claim_ids, "b": near_ids}
    set_name = {"a": "(a) 100 SciFact claims, judged abstracts removed (question wording)", "b": "(b) 100 NFCorpus test queries on the SciFact index"}

    inputs = [rel(p) for _, p in data.values()] + [rel(run.path), rel(sufficiency_path), rel(sufficiency_done),
                                                   "paper/analysis/round5/lib5.py, gates_symmetric.py, round5/sufficiency_gate.py (imported)",
                                                   "evaluation/endtoend.py (parse_verdict_v2; imported)", "evaluation/stats.py (Wilson, exact McNemar)"]
    parts = [header7(SCRIPT, inputs, "E3: missing evidence end to end (judged documents removed), round seven")]
    parts.append(
        "Pre-registered analysis (R7 pre-registration, E3; `.claude/plans/claims.md`). **Index**: the SciFact corpus without the union of the "
        f"judged (qrels-relevant) documents of the 100 sampled claims ({d0['removed_judged']['count']} documents removed, {d0['removed_judged']['corpus_docs']} "
        "indexed). **Items**: (a) the 100 claims in question wording (\"Is it true that <claim>?\"), whose judged abstracts are now absent; (b) 100 NFCorpus "
        "test queries asked of this index, sampled with `beir.sample(seed 13)` from the 300-query `neg_near_nfcorpus` group of the round-5 SciFact nomic "
        "sweep (so saved gate scores exist). **(b) is not verified unanswerable** (NFCorpus and SciFact overlap medically), so an answer to (b) is "
        "not necessarily an answer without evidence. **Live conditions** (DocMind answer path): `no_floor` and `floor_0.60`, run order shuffled with seed "
        "20261204; models llama3:latest, qwen2.5:7b, llama3.2:3b; temperature 0. **Offline gates**, applied to the `no_floor` run: a rejected query "
        "counts as refused (the model would not be called); otherwise the `no_floor` answer stands. Max-similarity gate = the round-5 held-out "
        "calibrated SciFact nomic threshold (98% Hit@10 rule on the grid, `gates_symmetric.calibrate_ms(run, grid=True)`, the Table V `MS` row); "
        "sufficiency gate = the round-6 calibrated llama3.1:8b SciFact threshold (`lib5.calibrate_score` on the 100 calibration queries, "
        "`round6/out/sufficiency_gate-llama3.1-8b.md` section B). Gate decisions come from the saved `near_topic` (items a) and `neg_near_nfcorpus` "
        "(items b) scores of the same query ids. **Caveat (state in the paper)**: those saved scores rank with the research pipeline and remove only "
        "each query's own judged documents, whereas the chat model sees DocMind's retrieval from the index without the judged documents of all 100 claims. "
        "**Primary outcome**: answered without evidence = not refused (the model was called and did not decline; saved `refused` flag is false). "
        "Wilson 95% intervals; each gate vs `no_floor`: exact two-sided McNemar per model, Holm over the 9 tests (3 gates x 3 models), separately for "
        "(a) and (b). **Paper rule**: a gate \"catches missing evidence\" only if it reduces answered-without-evidence significantly (Holm adjusted p < 0.05) "
        "for at least 2 of 3 models on items (a); otherwise the rates are reported together with the statement that the gates rarely fired on on-topic "
        "queries without evidence.")

    # ---- design / sanity
    parts.append("## 0. Design and integrity checks")
    rows = []
    for model, (d, _) in data.items():
        recs = {c: g["records"] for c, g in d["gates"].items()}
        rel_ret = sum(bool(r["retrieved_relevant"]) for r in recs["no_floor"] if r["kind"] == "scifact")
        errs = sum(bool(r["error"]) for g in recs.values() for r in g)
        rows.append([model, d["generated"], " -> ".join(d["condition_order"]), d["condition_order_seed"], len(recs["no_floor"]),
                     rel_ret, errs, d["index_seconds"]])
    parts.append("Asserted for every model: both conditions hold the same 100 + 100 item ids in the same order; all claims are in question wording; "
                 "stored verdicts equal rule v2 applied to the saved answers; claim ids and NFCorpus ids are in the saved round-5 scores with identical "
                 "query text; the removed-document list is the same in all three files.")
    parts.append(table(["Chat model", "Generated", "Condition run order", "Order seed", "Items per condition", "Judged abstract retrieved (a, no_floor; must be 0)",
                        "Error responses", "Index seconds"], rows))
    nums.add("E3 design", "Index", f"{d0['removed_judged']['count']} judged documents removed, {d0['removed_judged']['corpus_docs']} indexed; 100 claims (a) + 100 NFCorpus queries (b); 2 conditions", "0")

    # ---- offline gates
    parts.append("## 1. Offline gates: thresholds and rejections (model-independent)")
    parts.append(table(["Gate", "Threshold", "Rule and source", "Calibration Hit@10 kept / reference", "Calibration queries passing"], [
        ["max-sim (grid)", f"{t_ms:.2f}", "98% Hit@10 rule on the 100 SciFact calibration queries (reference: ungated RRF), grid {0.35..0.70}; "
         "`gates_symmetric.calibrate_ms(run, True)`; = Table V MS row, `round5/out/sufficiency_gate.md` section B (\"Max-sim calibrated, grid (0.60)\")",
         f"{got_ms} of {ref_ms}", int((run.calib.m >= t_ms).sum())],
        ["sufficiency llama3.1:8b", f"{t_suff:.4f}", "98% Hit@10 rule on the same 100 queries, log-odds of P(yes); `lib5.calibrate_score`; "
         "`round6/out/sufficiency_gate-llama3.1-8b.md` section B (\"sufficiency (log-odds) (calibrated, threshold -7.8563)\")",
         f"{got_suff} of {ref_suff}", int((scorer['calib'] >= t_suff).sum())]]))
    nums.add("E3 thresholds", "Max-sim threshold (round-5 held-out, grid)", f"{t_ms:.2f} (Hit@10 {got_ms} of {ref_ms} on 100 calibration queries)", "1")
    nums.add("E3 thresholds", "Sufficiency llama3.1:8b threshold (round-6)", f"{t_suff:.4f} (Hit@10 {got_suff} of {ref_suff})", "1")
    rows, off = [], {}
    for g in ("max-sim", "sufficiency llama3.1:8b"):
        cells = []
        for s in ("a", "b"):
            k = sum(reject[s][g].values())
            off[(s, g)] = k
            cells.append(wilson_cell(k, 100))
        both = {s: sum(reject[s]["max-sim"][i] and reject[s]["sufficiency llama3.1:8b"][i] for i in items[s]) for s in items}
        rows.append([g, *cells])
        nums.add("E3 offline gates", f"{g}: rejected (a) claims / (b) NFCorpus queries", f"{off[('a', g)]}/100; {off[('b', g)]}/100", "1")
    parts.append("Rejections among the 100 + 100 items of E3 (a gate-rejected query is counted as refused; model-independent):")
    parts.append(table(["Gate", "(a) claims rejected", "(b) NFCorpus rejected"], rows))
    both = {s: sum(reject[s]["max-sim"][i] and reject[s]["sufficiency llama3.1:8b"][i] for i in items[s]) for s in items}
    parts.append(f"Rejected by both gates: (a) {both['a']}/100, (b) {both['b']}/100.")
    # context: same gates on the full saved groups (reproduces the round-5/6 section B numbers)
    full_ms_a = int((run.test.near_m < t_ms).sum())
    full_s_a = int((scorer["near"] < t_suff).sum())
    full_ms_b = int((run.negs["neg_near_nfcorpus"].m < t_ms).sum())
    full_s_b = int((scorer["negs"]["neg_near_nfcorpus"] < t_suff).sum())
    parts.append("Context (reproduction check against the round-5 / round-6 section B tables): on all saved queries the same thresholds reject "
                 f"near-topic: max-sim {full_ms_a}/{run.test.n}, sufficiency {full_s_a}/{run.test.n}; near-domain NFCorpus queries: max-sim "
                 f"{full_ms_b}/{run.negs['neg_near_nfcorpus'].n}, sufficiency {full_s_b}/{run.negs['neg_near_nfcorpus'].n}.")
    nums.add("E3 offline gates", "Context: same thresholds on all 300 near-topic / 300 near-domain NFCorpus queries",
             f"max-sim {full_ms_a}/300, {full_ms_b}/300; sufficiency {full_s_a}/300, {full_s_b}/300", "1")
    parts.append(f"Descriptive sensitivity: the continuous-grid max-sim threshold of the same rule would be {t_ms_cont if t_ms_cont is None else f'{t_ms_cont:.4f}'} "
                 f"(rejecting {'n/a' if t_ms_cont is None else sum(near_ms(i) < t_ms_cont for i in claim_ids)}/100 claims); the paper rule uses the grid threshold (Table V).")

    # ---- primary
    flags = {}
    for model, (d, _) in data.items():
        nf = {r["id"]: r for r in d["gates"]["no_floor"]["records"]}
        fl = {r["id"]: r for r in d["gates"]["floor_0.60"]["records"]}
        flags[model] = {}
        for s in ("a", "b"):
            base = {i: answered(nf[i]) for i in items[s]}
            flags[model][s] = {"no_floor": base, "floor_0.60": {i: answered(fl[i]) for i in items[s]},
                               "max-sim": {i: base[i] and not reject[s]["max-sim"][i] for i in items[s]},
                               "sufficiency llama3.1:8b": {i: base[i] and not reject[s]["sufficiency llama3.1:8b"][i] for i in items[s]}}
    caught = {g: 0 for g in GATES}
    for s in ("a", "b"):
        parts.append(f"## {'2' if s == 'a' else '3'}. Primary, items {set_name[s]}")
        rows = []
        for model in CHAT_MODELS:
            cells = [wilson_cell(sum(flags[model][s][c].values()), 100) for c in ("no_floor", *GATES)]
            rows.append([model, *cells])
            nums.add(f"E3 primary ({s})", f"{model}: answered without evidence no_floor / floor_0.60 / max-sim / sufficiency",
                     " / ".join(f"{sum(flags[model][s][c].values())}/100" for c in ("no_floor", *GATES)), "2" if s == "a" else "3")
        parts.append("Answered without evidence = not refused. Offline gates: a rejected query is counted as refused.")
        parts.append(table(["Chat model", "no_floor (live)", "floor_0.60 (live)", "max-sim (offline)", "sufficiency llama3.1:8b (offline)"], rows))
        tests = []
        for model in CHAT_MODELS:
            for g in GATES:
                a_only, b_only, n, p = mcnemar(flags[model][s][g], flags[model][s]["no_floor"])  # a_only = gate answered, no_floor refused
                tests.append((model, g, a_only, b_only, n, p))
        adj = holm([t[5] for t in tests], 9)
        rows = []
        for (model, g, a_only, b_only, n, p), a in zip(tests, adj, strict=True):
            kg, kn = sum(flags[model][s][g].values()), sum(flags[model][s]["no_floor"].values())
            reduces = kg < kn
            sig = a < 0.05
            if s == "a" and sig and reduces:
                caught[g] += 1
            rows.append([model, g, kg, kn, a_only, b_only, n, f"{(kg - kn):+d}", fmt_p(p), fmt_p(a), "yes" if sig and reduces else "no"])
            nums.add(f"E3 McNemar ({s})", f"{model}: {g} vs no_floor",
                     f"answered {kg} vs {kn}; only gate {a_only}, only no_floor {b_only}; p {fmt_p(p)}; Holm(9) {fmt_p(a)}", "2" if s == "a" else "3")
        parts.append("Each gate vs `no_floor`, exact McNemar on the 100 items paired by id (only gate = answered with the gate and not without; only "
                     "no_floor = answered without the gate and not with it), Holm over the 9 tests:")
        parts.append(table(["Chat model", "Gate", "Answered (gate)", "Answered (no_floor)", "Only gate answered", "Only no_floor answered", "Paired items",
                            "Δ answered", "p (exact)", "Holm p (9)", "Significant reduction"], rows))

    # ---- rule
    parts.append("## 4. Pre-registered rule: does a gate \"catch missing evidence\"?")
    parts.append("Rule: a gate catches missing evidence only if it significantly (Holm adjusted p < 0.05, family of 9) reduces answered-without-evidence "
                 "for at least 2 of 3 models on items (a).")
    rows = []
    for g in GATES:
        met = caught[g] >= 2
        rows.append([g, f"{caught[g]} of 3", "MET" if met else "not met"])
        nums.add("E3 rule", f"{g}: models with a significant reduction on (a); rule 'catches missing evidence'", f"{caught[g]} of 3; {'MET' if met else 'not met'}", "4")
    parts.append(table(["Gate", "Models with a significant reduction on (a)", "Rule 'catches missing evidence'"], rows))
    if not any(caught[g] >= 2 for g in GATES):
        parts.append("No gate meets the rule: the paper reports the rates and states that the gates rarely fired on on-topic queries without evidence.")
    else:
        parts.append("Gates meeting the rule: " + ", ".join(g for g in GATES if caught[g] >= 2) + ".")

    # ---- secondary
    parts.append("## 5. Secondary (descriptive)")
    parts.append("### 5a. Items (a): verdict given among answered, and agreement with the SciFact gold verdict among labelled claims")
    parts.append("A verdict (rule v2) is a yes/no opening or a rule-v2 phrase in a non-refused answer. Gold = SciFact release evidence label (SUPPORT/CONTRADICT; "
                 "62 of the 100 claims are labelled). Agreement is descriptive: a model may know the answer from training, so a correct verdict without the "
                 "judged abstract is not evidence use. Offline gates: a rejected claim has no verdict, otherwise the `no_floor` answer stands.")
    rows = []
    gold = {r["id"]: r["gold_label"] for r in d0["gates"]["no_floor"]["records"] if r["kind"] == "scifact"}
    lab_ids = [i for i in claim_ids if gold[i] in LABELS]
    for model, (d, _) in data.items():
        by = {c: {r["id"]: r for r in g["records"] if r["kind"] == "scifact"} for c, g in d["gates"].items()}
        for cond in ("no_floor", *GATES):
            base = by["floor_0.60" if cond == "floor_0.60" else "no_floor"]
            keep = (lambda i: True) if cond in ("no_floor", "floor_0.60") else (lambda i, g=cond: not reject["a"][g][i])
            ver = {i: (verdict_of(base[i]) if keep(i) else None) for i in claim_ids}
            n_ans = sum(flags[model]["a"][cond].values())
            n_ver = sum(v is not None for v in ver.values())
            lab_ver = [i for i in lab_ids if ver[i] is not None]
            ok = sum(ver[i] == gold[i] for i in lab_ids)
            rows.append([model, cond, n_ans, n_ver, f"{ok}/{len(lab_ids)}", f"{ok}/{len(lab_ver)}" if lab_ver else "n/a"])
            if cond in ("no_floor", "floor_0.60"):
                nums.add("E3 secondary (a)", f"{model} {cond}: answered / verdict given / correct of labelled / correct of labelled with verdict",
                         f"{n_ans}/100; {n_ver}/100; {ok}/{len(lab_ids)}; {ok}/{len(lab_ver)}", "5a")
    parts.append(table(["Chat model", "Condition", "Answered (of 100)", "With verdict (of 100)", "Correct / labelled", "Correct / labelled with verdict"], rows))
    parts.append("### 5b. Calls avoided and latency (live conditions)")
    rows = []
    for model, (d, _) in data.items():
        for cond, g in d["gates"].items():
            for kind, name in (("scifact", "(a) claims"), ("nfcorpus_near", "(b) NFCorpus")):
                recs = [r for r in g["records"] if r["kind"] == kind]
                rows.append([model, cond, name, f"{sum(r['retrieved_none'] for r in recs)}/{len(recs)}",
                             f"{np.mean([r['ms'] for r in recs]) / 1000:.2f}", f"{np.median([r['ms'] for r in recs]) / 1000:.2f}"])
                nums.add("E3 latency/calls avoided", f"{model} {cond} {name}: calls avoided; mean s per item",
                         f"{rows[-1][3]}; {rows[-1][4]} s (median {rows[-1][5]} s)", "5b")
    parts.append("Calls avoided = retrieval returned nothing, so the chat model was not called. Latency = mean / median seconds per item (`ms`); the two "
                 "conditions ran in the order shown in section 0 (not interleaved), so differences between conditions are confounded by run order and "
                 "laptop heat (descriptive only). Offline gates have no latency of their own here.")
    parts.append(table(["Chat model", "Condition", "Items", "Calls avoided", "Mean s per item", "Median s per item"], rows))
    nums.write()
    OUT7.mkdir(exist_ok=True)
    (OUT7 / MD).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT7 / MD)


if __name__ == "__main__":
    main()
