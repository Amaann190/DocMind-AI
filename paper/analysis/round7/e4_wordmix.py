"""Round seven, E4: same-session wording experiment (claim vs question), per the "R7 pre-registration".

Run from the repo root: see the command at the top of out/e4_wordmix.md (`python paper/analysis/round7/e4_wordmix.py`).
Reads `paper/results/round7/endtoend-<model>-wordmix.json` (300 calls per model: 100 SciFact claims x {claim, question, question again},
one shuffled list, no floor). No model is called.
"""

import sys

import numpy as np

from common7 import (
    CHAT_MODELS, MODEL_TAGS, OUT7, R7, Numbers, fmt_p, header7, holm, load, mcnemar, rel, table, wilson_cell,
)
from evaluation.endtoend import parse_verdict, parse_verdict_v2

SCRIPT = "e4_wordmix.py"
MD = "e4_wordmix.md"
LABELS = ("SUPPORT", "CONTRADICT")
FORMS = (("claim", 1), ("question", 1), ("question", 2))


def form_name(form, copy):
    return f"{form} (copy {copy})"


def records_of(data, form, copy):
    return {r["id"]: r for r in data["records"] if r["form"] == form and r["copy"] == copy}


def verdict(record, rule):
    if record["refused"]:
        return None
    return parse_verdict_v2(record["answer"]) if rule == "v2" else parse_verdict(record["answer"])


def main():
    data, notes = {}, []
    for model in CHAT_MODELS:
        path = R7 / f"endtoend-{MODEL_TAGS[model]}-wordmix.json"
        d = load(path)
        recs = d["records"]
        assert len(recs) == 300 == d["calls"], (model, len(recs))
        for form, copy in FORMS:
            assert len(records_of(d, form, copy)) == 100, (model, form, copy)
        assert set(records_of(d, "claim", 1)) == set(records_of(d, "question", 1)) == set(records_of(d, "question", 2))
        # the stored v2 / v1 verdicts equal the rule applied to the saved answers
        assert all(r["verdict"] == verdict(r, "v2") and r["verdict_v1"] == verdict(r, "v1") for r in recs), model
        data[model] = (d, path)
    inputs = [rel(p) for _, p in data.values()] + ["evaluation/endtoend.py (parse_verdict, parse_verdict_v2; imported)",
                                                   "evaluation/stats.py (Wilson, exact McNemar; imported)"]
    nums = Numbers("e4", MD)
    parts = [header7(SCRIPT, inputs, "E4: same-session wording experiment (claim vs question), round seven")]
    parts.append(
        "Pre-registered analysis (R7 pre-registration, E4; `.claude/plans/claims.md`). Items: the same 100 SciFact test claims "
        "(`sample_seed` 13). Forms: claim (as written), question (\"Is it true that <claim>?\", the round-six template) and the same question "
        "again (copy 2). No floor. One list of the 300 (item, form, copy) calls per model, shuffled with seed 20261204, so both wordings ran "
        "interleaved in one session. Chat models llama3:latest, qwen2.5:7b, llama3.2:3b; temperature 0, no chat seed. **Refusal** = the saved "
        "`refused` flag. **Primary**: refusal, claim vs question (first copy), paired by claim id, exact two-sided McNemar per model, Holm over "
        "the 3 models (family 3). **Secondary** (descriptive): question copy 1 vs copy 2 discordant pairs (run-to-run noise); verdict by rule v2 "
        "(correct / labelled and correct / labelled with a verdict) per form; judged abstract among the retrieved chunks per form; rule v1 as "
        "sensitivity check. Labelled = gold verdict SUPPORT or CONTRADICT in the SciFact release evidence labels; claims without evidence "
        "(or MIXED) are excluded; a refused answer carries no verdict and counts as not correct in correct / labelled. Intervals: Wilson 95%.")

    # design / integrity
    rows = []
    for model, (d, path) in data.items():
        n_lab = sum(r["gold_label"] in LABELS for r in d["records"] if r["form"] == "claim")
        errs = sum(bool(r["error"]) for r in d["records"])
        rows.append([model, d["generated"], d["order_seed"], d["calls"], d["claims"], n_lab, 100 - n_lab, errs,
                     sum(r["retrieved_none"] for r in d["records"]), d.get("seed", "none")])
    parts.append("## 0. Design and integrity checks")
    parts.append("Checks passed for every model (asserted): 300 calls = 100 claims x 3 (form, copy) cells, identical claim ids in all three cells, "
                 "stored verdicts (v2 and v1) equal the rule applied to the saved answers.")
    parts.append(table(["Chat model", "Generated", "Order seed", "Calls", "Claims", "Labelled claims (SUPPORT/CONTRADICT)", "Without gold verdict",
                        "Error responses", "Calls with no retrieved chunk", "Chat seed"], rows))

    # 1. primary
    parts.append("## 1. Primary: refusals, claim vs question (copy 1)")
    rows, results = [], []
    for model, (d, _) in data.items():
        c, q1, q2 = (records_of(d, f, k) for f, k in FORMS)
        only_c, only_q, n, p = mcnemar({i: r["refused"] for i, r in c.items()}, {i: r["refused"] for i, r in q1.items()})
        results.append((model, c, q1, only_c, only_q, n, p))
    adj = holm([r[6] for r in results], 3)
    for (model, c, q1, only_c, only_q, n, p), a in zip(results, adj, strict=True):
        kc, kq = sum(r["refused"] for r in c.values()), sum(r["refused"] for r in q1.values())
        rows.append([model, wilson_cell(kc, 100), wilson_cell(kq, 100), only_c, only_q, n, f"{(kq - kc):+d}", fmt_p(p), fmt_p(a)])
    parts.append(table(["Chat model", "Claim refused", "Question (copy 1) refused", "Only claim refused", "Only question refused", "Paired claims",
                        "Δ refusals (question − claim)", "p (exact McNemar)", "Holm p (3 models)"], rows))
    wording = []
    for (model, c, q1, only_c, only_q, n, p), a in zip(results, adj, strict=True):
        kc, kq = sum(r["refused"] for r in c.values()), sum(r["refused"] for r in q1.values())
        survives = a < 0.05
        direction = "fewer" if kq < kc else "more" if kq > kc else "equal"
        if survives and kq < kc:
            text = (f"{model}: the difference survives Holm (adjusted p {fmt_p(a)}): the paper says question wording reduced refusals for "
                    f"{model} in the same session ({kc}/100 to {kq}/100; discordant {only_c} only-claim vs {only_q} only-question).")
        elif survives:
            text = (f"{model}: the difference survives Holm but in the unexpected direction ({direction} refusals under question wording; "
                    f"{kc}/100 vs {kq}/100): report it neutrally.")
        else:
            text = (f"{model}: does not survive Holm (adjusted p {fmt_p(a)}): report no detected difference ({kc}/100 claim vs {kq}/100 question; "
                    f"discordant {only_c} vs {only_q}).")
        wording.append(text)
        nums.add("E4 primary", f"{model} refusals claim vs question (copy 1)",
                 f"{kc}/100 vs {kq}/100; discordant only-claim {only_c}, only-question {only_q}; exact p {fmt_p(p)}; Holm p {fmt_p(a)}; "
                 f"{'survives' if survives else 'does not survive'} Holm", "1")
    parts.append("### Pre-registered paper wording that applies")
    parts.append("\n".join(f"- {t}" for t in wording))
    parts.append("The pre-registered rule also replaces the round-six sentence about the run-date confound by the E4 result, whichever way it "
                 "falls (both wordings ran interleaved in one session here).")

    # 1b. error responses (infrastructure failures counted as not refused by the pre-registered flag)
    parts.append("## 1b. Error responses and a sensitivity check (flag raised by the analyst)")
    rows, sens, any_err = [], [], False
    for model, (d, _) in data.items():
        errs = [r for r in d["records"] if r["error"]]
        for r in errs:
            any_err = True
            rows.append([model, r["id"], form_name(r["form"], r["copy"]), r["retrieved_none"], r["refused"], r["answer"][:90].replace("|", "/")])
        bad_ids = {r["id"] for r in errs if (r["form"], r["copy"]) in (("claim", 1), ("question", 1))}
        c, q1, _ = (records_of(d, f, k) for f, k in FORMS)
        ids = [i for i in c if i not in bad_ids]
        a, b, n, p = mcnemar({i: c[i]["refused"] for i in ids}, {i: q1[i]["refused"] for i in ids})
        sens.append((model, ids, a, b, n, p, sum(c[i]["refused"] for i in ids), sum(q1[i]["refused"] for i in ids), len(bad_ids)))
    for model, (d, _) in data.items():
        errs = [r for r in d["records"] if r["error"]]
        nums.add("E4 data quality", f"{model}: calls that returned an application error text (counted as not refused)",
                 f"{len(errs)} of 300" + ("".join(f"; claim {r['id']} {form_name(r['form'], r['copy'])}" for r in errs)), "1b")
    if any_err:
        parts.append("Some calls returned the application's error text (answer starting with the warning sign) instead of an answer; the "
                     "pre-registered `refused` flag counts them as **not refused** and they carry no verdict. They are listed here; the primary "
                     "table above keeps them exactly as pre-registered.")
        parts.append(table(["Chat model", "Claim id", "Form", "No chunk retrieved", "Refused flag", "Answer (start)"], rows))
    adj_s = holm([x[5] for x in sens], 3)
    srows = [[m, n, f"{kc}/{n}", f"{kq}/{n}", a, b, fmt_p(p), fmt_p(h), nb] for (m, ids, a, b, n, p, kc, kq, nb), h in zip(sens, adj_s, strict=True)]
    parts.append("Sensitivity (descriptive, not pre-registered): the same paired test after dropping every claim whose claim-form or "
                 "question-copy-1 call returned an error text.")
    parts.append(table(["Chat model", "Paired claims", "Claim refused", "Question refused", "Only claim refused", "Only question refused",
                        "p (exact)", "Holm p (3 models)", "Claims dropped"], srows))
    for (m, ids, a, b, n, p, kc, kq, nb), h in zip(sens, adj_s, strict=True):
        nums.add("E4 primary sensitivity", f"{m} refusals excluding error-text items",
                 f"{kc}/{n} vs {kq}/{n}; discordant {a}/{b}; Holm p {fmt_p(h)}; claims dropped {nb}", "1b")

    # 2. noise
    parts.append("## 2. Question copy 1 vs copy 2 (run-to-run noise, descriptive)")
    rows = []
    for model, (d, _) in data.items():
        _, q1, q2 = (records_of(d, f, k) for f, k in FORMS)
        a, b, n, p = mcnemar({i: r["refused"] for i, r in q1.items()}, {i: r["refused"] for i, r in q2.items()})
        same_answer = sum(q1[i]["answer"] == q2[i]["answer"] for i in q1)
        rows.append([model, sum(r["refused"] for r in q1.values()), sum(r["refused"] for r in q2.values()), a, b, n, f"{same_answer}/100"])
        nums.add("E4 noise", f"{model} question copy 1 vs copy 2 refusals", f"{rows[-1][1]} vs {rows[-1][2]}; discordant {a} / {b}; identical answers {same_answer}/100", "2")
    parts.append(table(["Chat model", "Refused copy 1", "Refused copy 2", "Only copy 1 refused", "Only copy 2 refused", "Paired claims",
                        "Identical answer text"], rows))

    # 3 / 5. verdicts
    for rule, title, tag in (("v2", "3. Verdict accuracy by form, rule v2 (primary)", "E4 verdict v2"),):
        rows = []
        for model, (d, _) in data.items():
            for form, copy in FORMS:
                recs = [r for r in records_of(d, form, copy).values() if r["gold_label"] in LABELS]
                with_v = [r for r in recs if verdict(r, rule) is not None]
                ok = [r for r in recs if verdict(r, rule) == r["gold_label"]]
                rows.append([model, form_name(form, copy), len(recs), len(recs) - len(with_v), wilson_cell(len(ok), len(recs)),
                             wilson_cell(len(ok), len(with_v)) if with_v else "n/a"])
                nums.add(tag, f"{model} {form_name(form, copy)}: correct/labelled and correct/with verdict",
                         f"{len(ok)}/{len(recs)} ({len(ok) / len(recs):.1%}); {len(ok)}/{len(with_v)}"
                         + (f" ({len(ok) / len(with_v):.1%})" if with_v else "") + f"; no verdict {len(recs) - len(with_v)}", title.split(".")[0])
        parts.append(f"## {title}")
        parts.append(table(["Chat model", "Form", "Labelled claims", "No verdict (of labelled)", "Correct / labelled",
                            "Correct / labelled with verdict"], rows))
        if rule == "v2":
            parts.append("Rule v2 as in round six (`evaluation.endtoend.parse_verdict_v2`), applied to non-refused answers only.")

    # 4. retrieval
    parts.append("## 4. Judged abstract among the retrieved chunks, by form")
    rows = []
    for model, (d, _) in data.items():
        cells = []
        for form, copy in FORMS:
            cells.append(wilson_cell(sum(bool(r["retrieved_relevant"]) for r in records_of(d, form, copy).values()), 100))
        c, q1, _ = (records_of(d, f, k) for f, k in FORMS)
        a, b, n, p = mcnemar({i: r["retrieved_relevant"] for i, r in c.items()}, {i: r["retrieved_relevant"] for i, r in q1.items()})
        rows.append([model, *cells, f"{a} / {b}", fmt_p(p)])
        nums.add("E4 retrieval", f"{model} judged abstract retrieved: claim / question copy 1 / copy 2",
                 " / ".join(cells) + f"; claim-vs-question discordant {a}/{b}", "4")
    parts.append(table(["Chat model", "Claim", "Question (copy 1)", "Question (copy 2)", "Discordant (only claim / only question)",
                        "p (exact, descriptive)"], rows))

    # 5. verdicts v1
    for rule, title, tag in (("v1", "5. Verdict accuracy by form, rule v1 (sensitivity check)", "E4 verdict v1"),):
        rows = []
        for model, (d, _) in data.items():
            for form, copy in FORMS:
                recs = [r for r in records_of(d, form, copy).values() if r["gold_label"] in LABELS]
                with_v = [r for r in recs if verdict(r, rule) is not None]
                ok = [r for r in recs if verdict(r, rule) == r["gold_label"]]
                rows.append([model, form_name(form, copy), len(recs), len(recs) - len(with_v), wilson_cell(len(ok), len(recs)),
                             wilson_cell(len(ok), len(with_v)) if with_v else "n/a"])
                nums.add(tag, f"{model} {form_name(form, copy)}: correct/labelled and correct/with verdict",
                         f"{len(ok)}/{len(recs)} ({len(ok) / len(recs):.1%}); {len(ok)}/{len(with_v)}"
                         + (f" ({len(ok) / len(with_v):.1%})" if with_v else "") + f"; no verdict {len(recs) - len(with_v)}", title.split(".")[0])
        parts.append(f"## {title}")
        parts.append(table(["Chat model", "Form", "Labelled claims", "No verdict (of labelled)", "Correct / labelled",
                            "Correct / labelled with verdict"], rows))
        if rule == "v2":
            parts.append("Rule v2 as in round six (`evaluation.endtoend.parse_verdict_v2`), applied to non-refused answers only.")

    # 6. secondary descriptives
    parts.append("## 6. Supported answers and latency by form (descriptive)")
    rows = []
    for model, (d, _) in data.items():
        for form, copy in FORMS:
            recs = list(records_of(d, form, copy).values())
            sup = sum((not r["refused"]) and bool(r["cites_relevant"]) for r in recs)
            rows.append([model, form_name(form, copy), wilson_cell(sup, 100), f"{np.mean([r['ms'] for r in recs]) / 1000:.2f}"])
    parts.append("Supported = answered and cites a judged abstract. Latency = mean seconds per call from the saved `ms`; the three forms ran "
                 "interleaved in one session, so the comparison within a model is not confounded by run order (heat or other jobs on the laptop may still add "
                 "noise).")
    parts.append(table(["Chat model", "Form", "Supported answers", "Mean s per call"], rows))
    nums.write()
    OUT7.mkdir(exist_ok=True)
    (OUT7 / MD).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT7 / MD)


if __name__ == "__main__":
    sys.exit(main())
