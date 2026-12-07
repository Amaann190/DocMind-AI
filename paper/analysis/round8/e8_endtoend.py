"""Round eight, E8 (part 2): stock LlamaIndex end to end on the missing-evidence index, per the "R8 pre-registration".

Run from the repo root: see the command at the top of out/e8_endtoend.md.
Reads `paper/results/round8/stock-endtoend-<model>.json` (one per chat model; models whose file is not finished are reported PENDING and a rerun fills
them), `stock-cutoff.json`, `stock-refusal-patterns.json` (frozen) and `stock-sweep-scifact-nomic-embed-text-latest.json` (answerable control).
No model is called.
"""

import json
import re
import sys

import numpy as np

from common8 import (
    E7_MODELS, PENDING, R8, Numbers, exact_two_sided, fmt_p, header8, holm, load, mcnemar, pct, rel, table, wilson_cell, write_md,
)
from evaluation import stock

SCRIPT = "e8_endtoend.py"
MD = "e8_endtoend.md"
FAMILY = len(E7_MODELS)  # 5


def partial_progress(model):
    path = R8 / (stock.endtoend_output_name(model) + ".partial.jsonl")
    if not path.exists():
        return None
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def main():
    cutoff_info = load(R8 / "stock-cutoff.json")
    t = float(cutoff_info["scifact_nomic"])
    patterns_file = load(R8 / "stock-refusal-patterns.json")
    patterns = stock.load_refusal_patterns(R8 / "stock-refusal-patterns.json")
    sweep = load(R8 / "stock-sweep-scifact-nomic-embed-text-latest.json")["rows"]["test"]
    nums = Numbers("e8e2e", MD, "paper/results/round8/stock-endtoend-<model>.json (records[].answer, empty_path, condition); stock-refusal-patterns.json (patterns)")
    done, pending = {}, {}
    for model in E7_MODELS:
        path = R8 / stock.endtoend_output_name(model)
        if path.exists():
            done[model] = (load(path), path)
        else:
            pending[model] = partial_progress(model)
    inputs = [rel(p) for _, p in done.values()] + [rel(R8 / "stock-cutoff.json"), rel(R8 / "stock-refusal-patterns.json"),
                                                   rel(R8 / "stock-sweep-scifact-nomic-embed-text-latest.json"), "evaluation/stock.py (is_refused, load_refusal_patterns; imported)"]
    parts = [header8(SCRIPT, inputs, "E8: stock LlamaIndex end to end on the missing-evidence index (round eight)")]
    parts.append(
        "Pre-registered (R8 pre-registration, E8 + the R8 amendment and lead readings in `.claude/plans/claims.md`). **Index**: SciFact corpus without the judged documents of the 300 test claims "
        "(same removal as E7); **system**: stock LlamaIndex (SentenceSplitter 1024/200, top_k 2, default synthesizer and QA prompt, Ollama nomic embeddings, temperature 0); **conditions**: `no_cutoff` and "
        f"`cutoff` (SimilarityPostprocessor at the calibrated SciFact nomic cutoff t = {t}, read from `stock-cutoff.json`: the grid value of the Hit@10 98% rule on the 100 train calibration claims; "
        f"continuous {cutoff_info['continuous']:.4f} reported alongside; lead reading of 2026-12-05), live, order shuffled with seed 20261205; the 300 test claims as questions. "
        "**Refusal** = \"Empty Response\" (the library's empty answer path) or a match of any of the 4 regex patterns frozen from the 20-claim pilot (`stock-refusal-patterns.json`; "
        "`stock.is_refused`). **Primary**: answered without evidence = not refused, cutoff vs no cutoff, exact two-sided McNemar on the 300 claims paired by id, Holm over the 5 pre-registered "
        "chat-model tests (a model with no finished file is PENDING; Holm is applied with the family size 5, so adjusted p-values of finished models are conservative until all five are in). "
        "**Rule**: the cutoff \"catches missing evidence\" only if significant (Holm p < 0.05, a reduction) for >= 3 of 5 models. **Answerable control**: share of the 300 claims, on the FULL index, "
        "with a non-empty answer path at t (top-1 chunk similarity >= t; `stock-sweep-scifact-nomic` test group).")
    parts.append("## Readings")
    parts.append("1. Because the cutoff changes the retrieved set (the second chunk is dropped when it falls below t) the model can answer differently under the cutoff even when the top-1 chunk passes, so "
                 "the discordant pairs can go in both directions (unlike an offline gate). The McNemar test uses both.\n"
                 "2. Refusal is the flag computed here from the saved answer with the frozen patterns; no answer is re-read by hand.\n"
                 "3. Models in `pending` below have no finished result file yet (partial progress is the number of saved calls of 600).")
    if pending:
        parts.append("**PENDING models**: " + ", ".join(f"{m} (partial {n}/600 calls)" if n is not None else f"{m} (not started)" for m, n in pending.items()) + ".")

    # ---- control + integrity
    sweep_ids = list(sweep)
    top1 = {q: (-np.inf if r["top1"] is None else float(r["top1"])) for q, r in sweep.items()}
    kept_full = sum(top1[q] >= t for q in sweep_ids)
    parts.append("## 0. Design, integrity and answerable control")
    rows = []
    claim_ids = None
    flags, info = {}, {}
    for model, (d, path) in done.items():
        recs = d["records"]
        assert d["chat_model"] == model and abs(d["cutoff"] - t) < 1e-12, model
        by = {c: {r["id"]: r for r in recs if r["condition"] == c} for c in ("no_cutoff", "cutoff")}
        assert all(len(v) == 300 for v in by.values()) and len(recs) == 600, model
        ids = sorted(by["no_cutoff"])
        assert ids == sorted(by["cutoff"]) and (claim_ids is None or ids == claim_ids) and set(ids) == set(sweep_ids), model
        claim_ids = ids
        assert all(r["query"].startswith("Is it true that ") for r in recs), model
        # the empty path of the cutoff run is exactly top-1 < t, and never occurs without a cutoff
        for i in ids:
            top = by["cutoff"][i]["retrieved"][0]["score"] if by["cutoff"][i]["retrieved"] else -np.inf
            assert by["cutoff"][i]["empty_path"] == (top < t), (model, i)
            assert not by["no_cutoff"][i]["empty_path"], (model, i)
            assert (by["cutoff"][i]["answer"].strip().rstrip(".").lower() == "empty response") == by["cutoff"][i]["empty_path"], (model, i)
        flags[model] = {c: {i: (not stock.is_refused(by[c][i]["answer"], patterns)) for i in ids} for c in by}
        info[model] = by
        rows.append([model, d["generated"], d["order_seed"], d["indexed_documents"], d["cutoff"], d["summary"]["no_cutoff"]["empty_path"], d["summary"]["cutoff"]["empty_path"]])
    if done:
        parts.append("Asserted for every finished model: 300 claims x 2 conditions, same claim ids as the SciFact nomic sweep's test group, question wording, the cutoff of the file equals "
                     "`stock-cutoff.json`, the empty answer path in the cutoff run equals (top-1 similarity < t), it never occurs without a cutoff, and an \"Empty Response\" answer occurs exactly there.")
        parts.append(table(["Chat model", "Generated", "Order seed", "Indexed documents", "Cutoff t", "Empty path, no_cutoff", "Empty path, cutoff"], rows))
    parts.append(f"**Answerable control** (full SciFact index, the 300 test claims): non-empty answer path at t = {t}: {wilson_cell(kept_full, 300)}; "
                 f"{'at least' if kept_full >= 270 else 'below'} 90% kept. (This is the stock sweep's `test` group, whose queries are the claims in claim wording, not the question "
                 "wording of the end-to-end run; it is the same number as the SciFact nomic row of `e8_stock_sweeps.md`.)")
    nums.add("E8 answerable control", f"Stock cutoff t={t}: SciFact test claims with non-empty answer path (full index)", f"{kept_full}/300 ({kept_full / 300:.1%})", "0",
             "stock-sweep-scifact-nomic-embed-text-latest.json rows.test top1")

    # ---- primary
    parts.append("## 1. Primary: answered without evidence, cutoff vs no cutoff (exact McNemar, Holm over 5)")
    res = {}
    for model in E7_MODELS:
        if model not in done:
            continue
        a, b = flags[model]["cutoff"], flags[model]["no_cutoff"]
        only_cut, only_none, n, p = mcnemar(a, b)
        res[model] = {"cut": sum(a.values()), "none": sum(b.values()), "only_cut": only_cut, "only_none": only_none, "n": n, "p": p}
    adj = holm([res[m]["p"] for m in res], FAMILY) if res else []
    for m, a in zip(res, adj, strict=True):
        res[m]["holm"] = a
        res[m]["sig"] = a < 0.05 and res[m]["cut"] < res[m]["none"]
    rows = []
    for model in E7_MODELS:
        if model not in res:
            rows.append([model, PENDING, PENDING, PENDING, PENDING, PENDING, PENDING, PENDING])
            continue
        r = res[model]
        rows.append([model, wilson_cell(r["none"], 300), wilson_cell(r["cut"], 300), r["only_none"], r["only_cut"], fmt_p(r["p"]), fmt_p(r["holm"]), "yes" if r["sig"] else "no"])
        nums.add("E8 end-to-end primary", f"{model}: answered without evidence no_cutoff -> cutoff; only no_cutoff / only cutoff; p; Holm(5); significant reduction",
                 f"{r['none']}/300 -> {r['cut']}/300; {r['only_none']} / {r['only_cut']}; p {fmt_p(r['p'])}; Holm {fmt_p(r['holm'])}; {'yes' if r['sig'] else 'no'}", "1",
                 rel(done[model][1]))
    parts.append("Only no_cutoff = answered without the cutoff and not with it; only cutoff = the reverse. Holm family 5 (missing models are PENDING).")
    parts.append(table(["Chat model", "Answered, no_cutoff", "Answered, cutoff", "Only no_cutoff answered", "Only cutoff answered", "p (exact)", "Holm p (5)", "Significant reduction"], rows))
    n_sig = sum(r["sig"] for r in res.values())
    n_done, n_pend = len(res), FAMILY - len(res)
    if n_sig >= 3:
        rule = "MET: the cutoff catches missing evidence"
    elif n_sig + n_pend < 3:
        rule = "not met (cannot be met even if every pending model were significant)" if n_pend else "not met"
    else:
        rule = f"PENDING ({n_sig} significant of {n_done} finished models; {n_pend} pending)"
    parts.append(f"**Rule (significant reduction for >= 3 of 5 models): {n_sig} of {n_done} finished models significant; {rule}.**")
    nums.add("E8 end-to-end rule", "Models significant (Holm 5) / finished; rule 'cutoff catches missing evidence'", f"{n_sig} of {n_done} finished; {rule}", "1")

    # ---- secondary
    parts.append("## 2. Refusal composition and rates (descriptive)")
    rows = []
    for model in E7_MODELS:
        if model not in done:
            rows.append([model, PENDING, PENDING, PENDING, PENDING])
            continue
        by = info[model]
        n_empty = sum(by["cutoff"][i]["empty_path"] for i in by["cutoff"])
        reg = {c: sum(1 for i in by[c] if not by[c][i]["empty_path"] and stock.is_refused(by[c][i]["answer"], patterns)) for c in by}
        rows.append([model, pct(n_empty, 300), f"{reg['no_cutoff']} / {reg['cutoff']}", f"{300 - sum(not v for v in flags[model]['no_cutoff'].values())} / "
                     f"{sum(flags[model]['cutoff'].values())}", f"{np.mean([r['ms'] for r in by['no_cutoff'].values()]) / 1000:.2f} / {np.mean([r['ms'] for r in by['cutoff'].values()]) / 1000:.2f}"])
    parts.append("Empty path = no node passed the cutoff (library answer \"Empty Response\", no chat call). Regex refusals = model answers matching the frozen patterns (no_cutoff / cutoff). "
                 "Answered = not refused (no_cutoff / cutoff). Mean seconds per call (no_cutoff / cutoff) are confounded by run order and laptop heat (descriptive only).")
    parts.append(table(["Chat model", "Claims with empty answer path (cutoff run)", "Regex refusals no_cutoff / cutoff (excluding empty path)", "Answered no_cutoff / cutoff", "Mean s per call no_cutoff / cutoff"], rows))
    if done:
        m0 = next(iter(done))
        parts.append(f"Claims whose answer path the cutoff empties are model-independent: {sum(info[m0]['cutoff'][i]['empty_path'] for i in info[m0]['cutoff'])}/300 here against {300 - kept_full}/300 in "
                     "the full-index sweep (these are claims whose relevant documents are absent in the end-to-end index, so the numbers need not match).")

    # ---- self-check
    parts.append("## 3. Independent self-check (separate loops over the raw file, own regex use)")
    if done:
        model = next(iter(done))
        d = json.loads((R8 / stock.endtoend_output_name(model)).read_text(encoding="utf-8"))
        regs = [re.compile(p, re.IGNORECASE) for p in json.loads((R8 / "stock-refusal-patterns.json").read_text(encoding="utf-8"))["patterns"]]

        def refused(text):
            text = (text or "").strip()
            return text.rstrip(".").lower() == "empty response" or any(x.search(text) for x in regs)
        cut, none = {}, {}
        for r in d["records"]:
            (cut if r["condition"] == "cutoff" else none)[r["id"]] = not refused(r["answer"])
        only_cut = sum(1 for i in cut if cut[i] and not none[i])
        only_none = sum(1 for i in cut if none[i] and not cut[i])
        p = exact_two_sided(only_none, only_cut)
        ok = only_cut == res[model]["only_cut"] and only_none == res[model]["only_none"] and abs(p - res[model]["p"]) < 1e-12 and sum(cut.values()) == res[model]["cut"]
        parts.append(table(["Chat model", "Only no_cutoff (self-check / above)", "Only cutoff (self-check / above)", "Answered with cutoff (self-check / above)", "p (self-check / above)", "Result"],
                           [[model, f"{only_none} / {res[model]['only_none']}", f"{only_cut} / {res[model]['only_cut']}", f"{sum(cut.values())} / {res[model]['cut']}",
                             f"{p:.4g} / {res[model]['p']:.4g}", "MATCH" if ok else "MISMATCH"]]))
        assert ok
        nums.add("E8 self-check", f"{model} discordant counts recomputed by a separate loop", "MATCH", "3")
    nums.write()
    write_md(MD, parts)


if __name__ == "__main__":
    sys.exit(main())
