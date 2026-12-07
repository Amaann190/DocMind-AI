"""Round eight, E7: missing evidence with power (DocMind, 5 chat models, 4 offline gates), per the "R8 pre-registration".

Run from the repo root: see the command at the top of out/e7_missing_evidence.md.
Reads `paper/results/round8/endtoend-<model>-e7.json` (5 models, condition no_floor, 300 SciFact test claims in question wording on the index
without the judged documents of all 300 claims; the exact chunks DocMind retrieved are saved per claim), `e7-chunks-full.json` (the same
retrieval on the FULL index for the 300 test claims and the 100 SciFact train calibration claims), `e7-chunks-noevidence.json`,
`e7-sufficiency-llama3.1-8b-p1.jsonl` (G3) and `e7-sufficiency-qwen2.5-7b-p2.jsonl` (G4), `e7-validate-round7.json`.
No model is called.
"""

import json
import sys

import numpy as np

from common8 import (
    E7_MODELS, E7_TAGS, OUT8, R8, Numbers, exact_two_sided, fmt_p, header8, holm, jsonl, load, mcnemar, pct, rel, stats, table, wilson_cell, write_md,
)
from evaluation import e7  # noqa: E402
from sufficiency_gate import logodds  # noqa: E402

SCRIPT = "e7_missing_evidence.py"
MD = "e7_missing_evidence.md"
GATES = ("G1", "G2", "G3", "G4")
GATE_NAMES = {"G1": "G1 DocMind floor 0.60", "G2": "G2 max-sim", "G3": "G3 sufficiency llama3.1:8b p1", "G4": "G4 sufficiency qwen2.5:7b p2",
              "G1c": "G1-chunk-only (secondary)"}
SUFF_FILES = {"G3": ("e7-sufficiency-llama3.1-8b-p1", "llama3.1:8b", "p1"), "G4": ("e7-sufficiency-qwen2.5-7b-p2", "qwen2.5:7b", "p2")}
FAMILY = len(GATES) * len(E7_MODELS)  # 20


def load_suff(gate):
    stem, model, variant = SUFF_FILES[gate]
    path = R8 / f"{stem}.jsonl"
    done = R8 / f"{stem}.done.json"
    assert done.exists(), f"{done} missing: sufficiency run not finished"
    by = {}
    for rec in jsonl(path):
        assert rec["model"] == model and rec["prompt_variant"] == variant, (gate, rec["model"], rec["prompt_variant"])
        key = (rec["group"], rec["id"])
        assert key not in by, ("duplicate", key)
        by[key] = rec
    return by, path, done


def main():
    # ------------------------------------------------------------------ load
    noev = load(R8 / "e7-chunks-noevidence.json")
    full = load(R8 / "e7-chunks-full.json")
    validate = load(R8 / "e7-validate-round7.json")
    ne_items = noev["groups"]["test"]["items"]
    full_test = full["groups"]["test"]["items"]
    calib = full["groups"]["calib"]["items"]
    claim_ids = list(ne_items)
    assert len(claim_ids) == 300 and list(full_test) == claim_ids and len(calib) == 100
    suff, suff_inputs = {}, []
    for g in ("G3", "G4"):
        suff[g], p, d = load_suff(g)
        suff_inputs += [rel(p), rel(d)]
        for grp, n in (("noevidence_test", 300), ("full_test", 300), ("full_calib", 100)):
            assert sum(k[0] == grp for k in suff[g]) == n, (g, grp)
        for cid in claim_ids:
            assert suff[g][("noevidence_test", cid)]["query"] == ne_items[cid]["query"], (g, cid)
            assert suff[g][("full_test", cid)]["query"] == full_test[cid]["query"]
        for cid, it in calib.items():
            assert suff[g][("full_calib", cid)]["query"] == it["query"]
    live, live_paths = {}, []
    for model in E7_MODELS:
        path = R8 / f"endtoend-{E7_TAGS[model]}-e7.json"
        d = load(path)
        assert d["chat_model"] == model and list(d["gates"]) == ["no_floor"], model
        recs = d["gates"]["no_floor"]["records"]
        assert [r["id"] for r in recs] == claim_ids and all(r["query"] == ne_items[r["id"]]["query"] for r in recs), model
        assert d["removed_judged"]["count"] == noev["removed_judged"]["count"] and d["removed_judged"]["ids"] == noev["removed_judged"]["ids"], model
        live[model] = {r["id"]: r for r in recs}
        live_paths.append(rel(path))
        assert not any(r["refused"] and r["error"] for r in recs), model

    def info_live(model, cid):
        """Retrieval DocMind did in the live run (saved chunks); the chunks file stands in only for a claim with no saved retrieval (an error response)."""
        return live[model][cid].get("retrieval") or ne_items[cid]["retrieval"]

    # ------------------------------------------------------------------ calibration (full index, 100 SciFact train claims)
    flags = [e7.has_judged(it["retrieval"], it["relevant"]) for it in calib.values()]
    n_flag = sum(flags)
    t = {}
    ms_cal = [e7.max_sim(it["retrieval"]) for it in calib.values()]
    t["G2"] = e7.highest_threshold(ms_cal, flags)
    for g in ("G3", "G4"):
        sc = [logodds(suff[g][("full_calib", cid)]["p_yes"]) for cid in calib]
        t[g] = e7.highest_threshold(sc, flags)
        calib_scores = sc
        t[g + "_scores"] = sc
    t["G1"] = e7.DOCMIND_FLOOR
    cal_rows = []
    cal_scores = {"G2": [-np.inf if v is None else v for v in ms_cal], "G3": t["G3_scores"], "G4": t["G4_scores"]}
    for g in ("G2", "G3", "G4"):
        kept = sum(f and s >= t[g] for f, s in zip(flags, cal_scores[g], strict=True))
        cal_rows.append([GATE_NAMES[g], f"{t[g]:.6f}", f"{kept}/{n_flag}", f"{kept / n_flag:.1%}", sum(s >= t[g] for s in cal_scores[g])])
    kept_g1 = sum(f and not e7.floor_empty(it["retrieval"]) for f, it in zip(flags, calib.values(), strict=True))
    cal_rows.insert(0, [GATE_NAMES["G1"] + " (fixed, R5 calibrated floor)", "0.60", f"{kept_g1}/{n_flag}", f"{kept_g1 / n_flag:.1%}",
                        sum(not e7.floor_empty(it["retrieval"]) for it in calib.values())])
    assert all(v is not None for v in (t["G2"], t["G3"], t["G4"]))

    # ------------------------------------------------------------------ gate decisions per model
    def reject(gate, model, cid, variant="live"):
        info = info_live(model, cid) if variant == "live" else ne_items[cid]["retrieval"]
        if gate == "G1":
            return e7.floor_empty(info)
        if gate == "G1c":
            return not e7.chunks_survive(info)
        if gate == "G2":
            v = e7.max_sim(info)
            return v is None or v < t["G2"]
        return logodds(suff[gate][("noevidence_test", cid)]["p_yes"]) < t[gate]

    def answered(model, cid, reading="primary"):
        r = live[model][cid]
        return (not r["refused"]) if reading == "literal" else (bool(r["model_called"]) and not r["refused"] and not r["error"])

    def analyse(reading="primary", variant="live", gates=GATES):
        out = {}
        for model in E7_MODELS:
            base = {cid: answered(model, cid, reading) for cid in claim_ids}
            for g in gates:
                rej = {cid: reject(g, model, cid, variant) for cid in claim_ids}
                gated = {cid: base[cid] and not rej[cid] for cid in claim_ids}
                gate_only, none_only, n, p = mcnemar(gated, base)  # gate_only is 0 by construction (a gate only removes answers)
                assert gate_only == 0
                out[(model, g)] = {"base": sum(base.values()), "gated": sum(gated.values()), "blocked": none_only, "p": p, "rejected_all": sum(rej.values()),
                                   "n": n}
        return out

    def with_holm(res, gates=GATES):
        keys = [(m, g) for m in E7_MODELS for g in gates]
        adj = holm([res[k]["p"] for k in keys], FAMILY)
        for k, a in zip(keys, adj, strict=True):
            res[k]["holm"] = a
            res[k]["sig"] = a < 0.05 and res[k]["blocked"] > 0
        return res

    prim = with_holm(analyse("primary", "live"))
    prim_c = analyse("primary", "live", ("G1c",))
    lit = with_holm(analyse("literal", "live"))
    chunkfile = with_holm(analyse("primary", "chunkfile"))
    # S3: the first llama3:latest run (14 memory-error responses) in place of the rerun
    run1_path = R8 / "endtoend-llama3-latest-e7.run1.json"
    run1 = load(run1_path)["gates"]["no_floor"]["records"]
    assert [r["id"] for r in run1] == claim_ids
    rerun_llama3 = live["llama3:latest"]
    live["llama3:latest"] = {r["id"]: r for r in run1}
    run1_err = sum(r["error"] for r in run1)
    s3 = with_holm(analyse("primary", "live"))
    live["llama3:latest"] = rerun_llama3

    nums = Numbers("e7", MD, "paper/results/round8/endtoend-<model>-e7.json (records[].refused, model_called, error, retrieval.chunks/n_pass); e7-chunks-full.json (groups.test/calib.items[].retrieval); e7-sufficiency-llama3.1-8b-p1.jsonl / e7-sufficiency-qwen2.5-7b-p2.jsonl (p_yes)")
    parts = []
    inputs = live_paths + [rel(R8 / "e7-chunks-noevidence.json"), rel(R8 / "e7-chunks-full.json"), rel(R8 / "e7-validate-round7.json")] + suff_inputs + [
        "evaluation/e7.py (floor_empty, chunks_survive, max_sim, has_judged, highest_threshold; imported)", "evaluation/stats.py (Wilson, exact McNemar)",
        "paper/analysis/round5/sufficiency_gate.py (logodds; imported)"]
    parts.append(header8(SCRIPT, inputs, "E7: missing evidence with power (round eight)"))
    parts.append(
        "Pre-registered analysis (R8 pre-registration, E7, `.claude/plans/claims.md`). **Index**: SciFact corpus minus the union of the judged documents of ALL 300 "
        f"test claims ({noev['removed_judged']['count']} documents removed, {noev['removed_judged']['corpus_docs']} indexed). **Items**: the 300 test claims in question "
        "wording. **Live condition**: `no_floor` only, call order shuffled (seed 20261205), 5 chat models, temperature 0; refusal = DocMind's refusal sentence "
        "(`refused` flag saved by the run, `is_refused`). **Gates** are decided offline on the exact chunks DocMind retrieved for each claim in that run (saved "
        "per claim): G1 DocMind floor 0.60 (`e7.floor_empty`: no ranked candidate survives the floor; exact), G2 max dense similarity of the retrieved chunks >= t, "
        "G3 sufficiency llama3.1:8b prompt p1, G4 sufficiency qwen2.5:7b prompt p2 (log-odds of P(yes), computed offline on the saved chunks, one score per claim, "
        "model-independent). A rejected claim counts as refused, otherwise the `no_floor` answer stands. **Thresholds** (G2-G4) were calibrated on the 100 SciFact "
        "train calibration claims retrieved from the FULL index: highest threshold keeping >= 98% of the claims whose retrieved chunks include a judged "
        "document (`e7.highest_threshold`); G1 uses 0.60. **Primary**: answered without evidence per model; each gate vs no gate, exact two-sided McNemar on the 300 "
        "claims paired by id, Holm over 20 tests (4 gates x 5 models). A gate can only remove answers, so a test reaches Holm significance iff it blocks >= 10 of the "
        "model's answered claims (2 x 0.5^10 = 0.00195 < 0.05/20 = 0.0025). **Rule**: a gate \"catches missing evidence\" only if significant (Holm p < 0.05, a "
        "reduction) for >= 3 of 5 models; beside it the share of answerable-control claims it keeps (same 300 claims on the FULL index, retrieval + gate decisions "
        "only); < 90% = it trades answerable claims for this. Wilson 95% intervals.")
    parts.append("## Readings (where the text left a choice; chosen before looking at gate results, closest to the text)")
    d_err = {m: sum(live[m][c]["error"] for c in claim_ids) for m in E7_MODELS}
    parts.append(
        "1. **Answered** = the model was called and did not decline (the R7 definition written in `round7/e3_noevidence.py`: \"the model was called and did not decline; "
        "saved `refused` flag is false\"). A run that produced an error response instead of a model call (`error` true, `model_called` false) is therefore "
        f"not an answer. Error responses per model: {', '.join(f'{m} {d_err[m]}' for m in E7_MODELS)}. The first llama3:latest run "
        "(`endtoend-llama3-latest-e7.run1.json`) had 14 error responses, all `Unable to allocate 53.0 MiB for an array` (laptop memory pressure; no retrieval "
        "saved for those claims). By the lead decision recorded in claims.md before the rerun (2026-12-07), the whole llama3:latest job was rerun once with the same "
        "settings and seed; the rerun is the primary llama3 row and the first run is sensitivity S3 (section 5). The literal alternative (answered = `refused` "
        "flag false, which counts error texts as answers) is sensitivity S1.")
    parts.append(
        "2. **Gate inputs**: G1 and G2 use the chunks saved in each model's own live run (see the integrity table for agreement between runs; "
        "the first llama3:latest run, S3, differed by tiny similarity amounts); "
        "G3 and G4 use the sufficiency scores computed on the separate retrieval run `e7-chunks-noevidence.json` (that run's chunks differ from the live retrieval "
        "for 8 of the 300 claims in the ranks 2-3 and by tiny similarity differences). S2 applies G1 and G2 to the chunks file instead of the live chunks.")
    parts.append("3. **G1 primary** = DocMind's own rule on the saved retrieval (`floor_empty`, from the saved per-floor candidate counts, exactly what the live floor-0.60 "
                 "retrieval does: validated below); the stricter reading of the same rule on only the chunks passed to the model (`chunks_survive`) is reported as the "
                 "secondary variant G1c (not in the Holm family).")
    parts.append("4. **Calibration flag** \"chunks include a judged document\" = a chunk of the calibration claim's retrieved set comes from a qrels-relevant document "
                 "(`e7.has_judged`); the continuous max-sim threshold is the highest observed calibration value passing the 98% rule.")

    # ------------------------------------------------------------------ 0 integrity
    parts.append("## 0. Design and integrity checks")
    rows = []
    for model in E7_MODELS:
        d = load(R8 / f"endtoend-{E7_TAGS[model]}-e7.json")
        recs = list(live[model].values())
        rel_ret = sum(bool(r["retrieved_relevant"]) for r in recs)
        called = sum(bool(r["model_called"]) for r in recs)
        ref = live["qwen2.5:7b"]
        have = [r for r in recs if r.get("retrieval")]
        same_docs = sum([c["doc"] for c in r["retrieval"]["chunks"]] == [c["doc"] for c in ref[r["id"]]["retrieval"]["chunks"]] for r in have)
        same_exact = sum([(c["doc"], c["sim"]) for c in r["retrieval"]["chunks"]] == [(c["doc"], c["sim"]) for c in ref[r["id"]]["retrieval"]["chunks"]]
                         for r in have)
        diffs = [abs(a["sim"] - b["sim"]) for r in have for a, b in zip(r["retrieval"]["chunks"], ref[r["id"]]["retrieval"]["chunks"], strict=True)
                 if a["doc"] == b["doc"]]
        rows.append([model, d["generated"], d["condition_order_seed"], len(recs), called, sum(r["refused"] for r in recs), d_err[model], rel_ret,
                     f"{len(have)}", f"{same_docs}/{len(have)}", f"{same_exact}/{len(have)}", f"{max(diffs):.2g}"])
    parts.append("Asserted: all five files hold the same 300 ids in the same order, all claims in question wording, the same removed-document list as "
                 "`e7-chunks-noevidence.json`; no record is both refused and an error.")
    parts.append(table(["Chat model", "Generated", "Order seed", "Claims", "Model called", "Refused", "Error responses", "Judged abstract retrieved (must be 0)",
                        "Claims with a saved live retrieval", "Same chunk documents and order as the qwen2.5:7b run", "Same documents and identical similarities",
                        "Max |similarity difference| (same document)"], rows))
    nums.add("E7 design", "Index", f"{noev['removed_judged']['count']} judged documents removed; {noev['removed_judged']['corpus_docs']} indexed; 300 claims; 5 models", "0")
    # emulation check
    val = validate["round7"]
    rows = []
    for name, v in val.items():
        rows.append([v["chat_model"], f"{v['empty_decisions_agree']}/{v['compared']}", f"{v['round7_floor_0.60_empty']}", f"{v['emulated_floor_0.60_empty']}",
                     f"{v['no_floor_retrieved_docs_same']}/{v['no_floor_compared']}", f"{v['floor_0.60_docs_same_as_live_rerun']}/{v['compared']}"])
    parts.append("### Floor emulation validated against the round-7 live floor_0.60 decisions (`e7-validate-round7.json`, 100 shared claims, round-7 index)")
    parts.append(table(["Round-7 chat model", "Empty decisions agreeing (emulated vs live)", "Round-7 live floor-0.60 empty", "Emulated empty",
                        "no_floor retrieved docs identical", "floor_0.60 docs identical to live rerun"], rows))
    ev = noev["emulation_check"]["test"]["0.60"]
    fv = full["emulation_check"]
    parts.append(f"Emulation vs a live floor-0.60 retrieval in this round's runs: no-evidence index {ev['agree_empty_decision']}/{ev['n']} empty decisions agree "
                 f"({ev['emulated_empty']} emulated empty, {ev['live_empty']} live empty); full index test {fv['test']['0.60']['agree_empty_decision']}/{fv['test']['0.60']['n']}, "
                 f"calibration {fv['calib']['0.60']['agree_empty_decision']}/{fv['calib']['0.60']['n']}.")
    nums.add("E7 floor validation", "Emulated vs round-7 live floor_0.60 retrieval-empty decisions (100 shared claims, per round-7 model)",
             "; ".join(f"{v['chat_model']} {v['empty_decisions_agree']}/{v['compared']}" for v in val.values()), "0")
    ne_live_docs = sum(1 for cid in claim_ids if [c["doc"] for c in ne_items[cid]["retrieval"]["chunks"]] ==
                       [c["doc"] for c in live["qwen2.5:7b"][cid]["retrieval"]["chunks"]])
    parts.append(f"Live chunks vs the separate chunks-file retrieval (the basis of G3/G4): same documents in the same order for {ne_live_docs}/300 claims (qwen2.5:7b run).")

    # ------------------------------------------------------------------ 1 thresholds
    parts.append("## 1. Calibration (100 SciFact train claims, FULL index)")
    parts.append(f"{n_flag} of the 100 calibration claims have a judged document among their retrieved chunks (the 98% rule is applied to these).")
    parts.append(table(["Gate", "Threshold", "Flagged calibration claims kept", "Share", "Calibration claims passing (all 100)"], cal_rows))
    for g, row in zip(GATES, cal_rows, strict=True):
        nums.add("E7 thresholds", f"{GATE_NAMES[g]}: threshold; flagged calibration claims kept", f"{row[1]}; {row[2]} ({row[3]})", "1")

    # ------------------------------------------------------------------ 2 primary
    parts.append("## 2. Primary: answered without evidence, gate vs no gate (exact McNemar, Holm over 20)")
    parts.append("Answered without evidence = the model was called and did not decline; gate rows: a rejected claim counts as refused. Blocked = answered without the gate "
                 "and not with it (the only discordant direction). Power = blocked >= 10.")
    rows = []
    for model in E7_MODELS:
        for g in GATES:
            r = prim[(model, g)]
            rows.append([model, GATE_NAMES[g], wilson_cell(r["base"], 300), wilson_cell(r["gated"], 300), r["blocked"], 0, f"{r['blocked']}/{r['base']}" if r["base"] else "n/a",
                         "yes" if r["blocked"] >= 10 else "no", fmt_p(r["p"]), fmt_p(r["holm"]), "yes" if r["sig"] else "no", r["rejected_all"]])
            nums.add("E7 primary", f"{model} {GATE_NAMES[g]}: answered no gate -> gated; blocked; p; Holm(20); significant",
                     f"{r['base']}/300 -> {r['gated']}/300; blocked {r['blocked']} of {r['base']}; p {fmt_p(r['p'])}; Holm {fmt_p(r['holm'])}; {'significant' if r['sig'] else 'not significant'}", "2")
    parts.append(table(["Chat model", "Gate", "Answered, no gate", "Answered, gated", "Blocked (only no-gate answered)", "Only gate answered", "Blocked share of answered",
                        "Power (>= 10 blocked)", "p (exact)", "Holm p (20)", "Significant reduction", "Claims the gate rejects (of 300, any answer status)"], rows))
    parts.append("Rate cells are Wilson 95% intervals over the 300 claims.")

    # ------------------------------------------------------------------ 3 rule + control
    parts.append("## 3. Pre-registered rule and answerable control")
    ctrl = {}
    ctrl["G1"] = sum(not e7.floor_empty(full_test[c]["retrieval"]) for c in claim_ids)
    ctrl["G2"] = sum((e7.max_sim(full_test[c]["retrieval"]) is not None) and e7.max_sim(full_test[c]["retrieval"]) >= t["G2"] for c in claim_ids)
    for g in ("G3", "G4"):
        ctrl[g] = sum(logodds(suff[g][("full_test", c)]["p_yes"]) >= t[g] for c in claim_ids)
    ctrl["G1c"] = sum(e7.chunks_survive(full_test[c]["retrieval"]) for c in claim_ids)
    rows = []
    for g in GATES:
        n_sig = sum(prim[(m, g)]["sig"] for m in E7_MODELS)
        met = n_sig >= 3
        kept = ctrl[g]
        flag = "below 90%: trades answerable claims for this" if kept < 270 else "at least 90%"
        rows.append([GATE_NAMES[g], f"{n_sig} of 5", "MET (catches missing evidence)" if met else "not met",
                     ", ".join(str(prim[(m, g)]["blocked"]) for m in E7_MODELS), sum(prim[(m, g)]["blocked"] >= 10 for m in E7_MODELS),
                     wilson_cell(kept, 300), flag])
        nums.add("E7 rule", f"{GATE_NAMES[g]}: models significant (Holm 20); rule; blocked per model (llama3, qwen7b, 3b, qwen1.5b, 1b); answerable control kept",
                 f"{n_sig} of 5; {'MET' if met else 'not met'}; blocked {', '.join(str(prim[(m, g)]['blocked']) for m in E7_MODELS)}; kept {kept}/300 ({kept / 300:.1%})", "3")
    parts.append(table(["Gate", "Models significant (of 5)", "Rule 'catches missing evidence' (>= 3 of 5)", "Blocked per model (llama3, qwen2.5:7b, llama3.2:3b, "
                        "qwen2.5:1.5b, llama3.2:1b)", "Models with power (>= 10 blocked)", "Answerable control: claims kept on the FULL index", "Reading of the 90% rule"], rows))
    caught = [g for g in GATES if sum(prim[(m, g)]["sig"] for m in E7_MODELS) >= 3]
    if caught:
        parts.append("Gates meeting the rule: " + ", ".join(GATE_NAMES[g] for g in caught) + ". Paper: say these catch missing evidence, with the kept share shown beside them.")
    else:
        parts.append("**No gate meets the rule.** Paper: no gate caught missing evidence even with power to detect a block of 10 answers (check the power column per model).")
    kc = ctrl["G1c"]
    parts.append(f"Answerable control, secondary variant G1c (floor rule read on the retrieved chunks only): {wilson_cell(kc, 300)} kept.")
    nums.add("E7 rule", "Answerable control G1c kept (secondary)", f"{kc}/300 ({kc / 300:.1%})", "3")
    # control for floor 0.60 emptied claims
    parts.append(f"Answerable control also gives the empty-retrieval claims on the full index at floor 0.60: {300 - ctrl['G1']}/300 (G1).")

    # ------------------------------------------------------------------ 4 secondary
    parts.append("## 4. Secondary (descriptive): share of answered-without-evidence claims each gate blocks")
    rows = []
    for model in E7_MODELS:
        for g in GATES:
            r = prim[(model, g)]
            rows.append([model, GATE_NAMES[g], wilson_cell(r["blocked"], r["base"]) if r["base"] else "n/a"])
            nums.add("E7 secondary", f"{model} {GATE_NAMES[g]}: share of answered-without-evidence claims blocked",
                     wilson_cell(r["blocked"], r["base"]) if r["base"] else "n/a", "4")
    parts.append(table(["Chat model", "Gate", "Blocked / answered (Wilson 95%)"], rows))
    parts.append("### G1-chunk-only (secondary variant, not in the Holm family; Holm over the 5 tests of this variant shown for orientation)")
    keys = [(m, "G1c") for m in E7_MODELS]
    adj = holm([prim_c[k]["p"] for k in keys], len(keys))
    rows = []
    for k, a in zip(keys, adj, strict=True):
        r = prim_c[k]
        rows.append([k[0], wilson_cell(r["base"], 300), wilson_cell(r["gated"], 300), r["blocked"], fmt_p(r["p"]), fmt_p(a)])
        nums.add("E7 secondary", f"{k[0]} G1-chunk-only: answered no gate -> gated; blocked; p", f"{r['base']} -> {r['gated']}; blocked {r['blocked']}; p {fmt_p(r['p'])}", "4")
    parts.append(table(["Chat model", "Answered, no gate", "Answered, G1c", "Blocked", "p (exact)", "Holm p (5)"], rows))

    # ------------------------------------------------------------------ 5 sensitivity
    parts.append("## 5. Sensitivity (descriptive)")
    parts.append(f"S1 = answered counted as `refused` flag false (error texts counted as answers; the primary runs have {sum(d_err.values())} error responses); S2 = G1/G2 decisions taken from the separate "
                 "chunks-file retrieval instead of the live chunks (G3/G4 unchanged). Holm over 20 within each variant.")
    rows = []
    for model in E7_MODELS:
        for g in GATES:
            a, b, c = prim[(model, g)], lit[(model, g)], chunkfile[(model, g)]
            rows.append([model, GATE_NAMES[g], f"{a['blocked']} of {a['base']}", f"{b['blocked']} of {b['base']}", "yes" if b["sig"] else "no",
                         f"{c['blocked']} of {c['base']}", "yes" if c["sig"] else "no"])
    parts.append(table(["Chat model", "Gate", "Primary: blocked of answered", "S1: blocked of answered", "S1 significant", "S2: blocked of answered", "S2 significant"], rows))
    parts.append(f"S3 = the first llama3:latest run (`{rel(run1_path)}`, {run1_err} error responses) in place of the rerun; other models unchanged. "
                 "llama3:latest under S3: " + "; ".join(f"{GATE_NAMES[g]} blocked {s3[('llama3:latest', g)]['blocked']} of {s3[('llama3:latest', g)]['base']}"
                                                         for g in GATES) + ".")
    for name, res in (("S1", lit), ("S2", chunkfile), ("S3", s3)):
        counts = {g: sum(res[(m, g)]["sig"] for m in E7_MODELS) for g in GATES}
        parts.append(f"{name}: models significant per gate: " + "; ".join(f"{GATE_NAMES[g]} {counts[g]} of 5" for g in GATES) + ". Rule outcome "
                     + ("same as primary." if {g: c >= 3 for g, c in counts.items()} == {g: sum(prim[(m, g)]["sig"] for m in E7_MODELS) >= 3 for g in GATES} else "DIFFERS from primary."))
        nums.add("E7 sensitivity", f"{name}: models significant per gate (G1, G2, G3, G4)", ", ".join(str(counts[g]) for g in GATES), "5")
    # offline gate rejection counts
    rows = []
    for g in GATES + ("G1c",):
        per = []
        for model in E7_MODELS:
            per.append(str(sum(reject(g, model, c) for c in claim_ids)))
        rows.append([GATE_NAMES[g], *per])
    parts.append("Claims each gate rejects (of 300, regardless of whether the model would have answered), per live run:")
    parts.append(table(["Gate", *E7_MODELS], rows))

    # ------------------------------------------------------------------ 6 self-check
    parts.append("## 6. Independent self-check (separate loops over the raw files, no helper from the analysis above)")
    checks = []
    raw_noev = json.loads((R8 / "e7-chunks-noevidence.json").read_text(encoding="utf-8"))["groups"]["test"]["items"]
    raw_full = json.loads((R8 / "e7-chunks-full.json").read_text(encoding="utf-8"))
    for model, g in (("qwen2.5:1.5b", "G2"), ("llama3.2:3b", "G1"), ("llama3:latest", "G3")):
        raw = json.loads((R8 / f"endtoend-{E7_TAGS[model]}-e7.json").read_text(encoding="utf-8"))["gates"]["no_floor"]["records"]
        blocked, answered_n = 0, 0
        if g == "G2":  # recompute the threshold from raw calibration items
            cal = raw_full["groups"]["calib"]["items"]
            best = []
            for it in cal.values():
                rel_docs = set(it["relevant"])
                ch = it["retrieval"]["chunks"]
                best.append((max([c["sim"] for c in ch], default=-1.0), any(c["doc"] in rel_docs for c in ch)))
            pool = sorted([s for s, f in best if f])
            need = 0.98 * len(pool)
            thr = max(s for s in pool if sum(x >= s for x in pool) >= need - 1e-9)
        if g == "G3":
            lines = [json.loads(x) for x in (R8 / "e7-sufficiency-llama3.1-8b-p1.jsonl").read_text(encoding="utf-8").splitlines()]
            import math
            lo = lambda p: -math.inf if p is None else math.log(min(max(p, 1e-12), 1 - 1e-12) / (1 - min(max(p, 1e-12), 1 - 1e-12)))  # noqa: E731
            cal_ids = raw_full["groups"]["calib"]["items"]
            cs = []
            for ln in lines:
                if ln["group"] == "full_calib":
                    it = cal_ids[ln["id"]]
                    cs.append((lo(ln["p_yes"]), any(c["doc"] in set(it["relevant"]) for c in it["retrieval"]["chunks"])))
            pool = sorted([s for s, f in cs if f])
            thr = max(s for s in pool if sum(x >= s for x in pool) >= 0.98 * len(pool) - 1e-9)
            suff_map = {ln["id"]: lo(ln["p_yes"]) for ln in lines if ln["group"] == "noevidence_test"}
        for r in raw:
            if r["error"] or r["refused"] or not r["model_called"]:
                continue
            answered_n += 1
            if g == "G1":
                npass = (r["retrieval"] or raw_noev[r["id"]]["retrieval"])["n_pass"]["0.60"]
                blocked += npass == 0
            elif g == "G2":
                ch = (r["retrieval"] or raw_noev[r["id"]]["retrieval"])["chunks"]
                blocked += max([c["sim"] for c in ch], default=-1.0) < thr
            else:
                blocked += suff_map[r["id"]] < thr
        p = exact_two_sided(blocked, 0)
        main = prim[(model, g)]
        ok = (blocked == main["blocked"] and answered_n == main["base"] and abs(p - main["p"]) < 1e-12)
        checks.append([model, GATE_NAMES[g], f"{answered_n}", f"{blocked}", f"{main['base']}", f"{main['blocked']}", f"{p:.3g}", f"{main['p']:.3g}", "MATCH" if ok else "MISMATCH"])
        assert ok, checks[-1]
    parts.append(table(["Chat model", "Gate", "Answered (self-check)", "Blocked (self-check)", "Answered (above)", "Blocked (above)", "p (self-check)", "p (above)", "Result"], checks))
    nums.add("E7 self-check", "Three cells recomputed by separate loops (qwen2.5:1.5b G2, llama3.2:3b G1, llama3:latest G3)", "all MATCH", "6")
    nums.write()
    write_md(MD, parts)
    print("rule:", {g: sum(prim[(m, g)]["sig"] for m in E7_MODELS) for g in GATES}, "blocked:", {g: [prim[(m, g)]["blocked"] for m in E7_MODELS] for g in GATES},
          "ctrl", ctrl, "thr", {k: t[k] for k in ("G2", "G3", "G4")})


if __name__ == "__main__":
    sys.exit(main())
