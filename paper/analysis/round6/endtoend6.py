"""Round six, E1: end-to-end gate experiment with the SciFact claims phrased as questions.

Run from the repo root: python paper/analysis/round6/endtoend6.py [--allow-partial] [--question-dir paper/results/round6]
Computes every metric of the pre-registration ("R6 pre-registration", E1) from the saved
`paper/results/round6/endtoend-<model>-question.json` files and the claim-wording files of rounds four and five (the
same files, loading and decline rules as `paper/analysis/round5/endtoend5.py`). Items are paired by id.
Tests: exact McNemar (two-sided binomial on the discordant pairs, `evaluation/stats.py`), Holm over the three models within a
condition (or within a contrast), Wilson 95% intervals. A missing question file stops the script; `--allow-partial` analyses what
exists (also on timing samples with fewer items) and writes `out/endtoend6.PARTIAL.md` instead of `out/endtoend6.md`.
No model is called.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round5"))

from common5 import RESULTS, load, rel, table  # noqa: E402
from endtoend5 import CONDITIONS, MODELS, declined, wilson_cell  # noqa: E402
from evaluation import stats  # noqa: E402
from evaluation.endtoend import endtoend_output_name, parse_verdict  # noqa: E402

SCRIPT = "endtoend6.py"
OUT = HERE / "out"
QUESTION_DIR = RESULTS / "round6"
CHAT_MODELS = ("llama3:latest", "qwen2.5:7b", "llama3.2:3b")
CLAIM_FILES = [path for _, path in MODELS]
LABELS = ("SUPPORT", "CONTRADICT")
FAMILY = len(CHAT_MODELS)


# ---------------------------------------------------------------- helpers (pure, unit-tested)

def holm(pvalues, family=None):
    """Holm step-down adjusted p-values (monotone, capped at 1) for a family of ``family`` tests (default: len(pvalues))."""
    m = family or len(pvalues)
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def mcnemar(first, second):
    """Paired binary flags {id: bool} -> (only first, only second, paired items, exact two-sided p) over the shared ids."""
    ids = sorted(set(first) & set(second))
    only_first = sum(bool(first[i]) and not second[i] for i in ids)
    only_second = sum(bool(second[i]) and not first[i] for i in ids)
    return only_first, only_second, len(ids), stats.mcnemar_exact(only_first, only_second)


_LEAD = " \t\r\n*#>-_`'\"\u2018\u2019\u201c\u201d"
_ATTRIBUTION = re.compile(r"^(according to|based on|from)\b[^,]{0,80},\s*", re.I)
_CONTRADICT_PHRASES = re.compile(r"\b(not true|is false|are false|incorrect|not supported|not the case)\b", re.I)
_SUPPORT_PHRASES = re.compile(r"\b(it is true|is true|this is true)\b", re.I)
_NEGATED_VERB = re.compile(r"\b(?:(?:is|are|was|were|does|do|did|has|have|can) not|isn't|aren't|doesn't|don't|didn't)\b", re.I)


def parse_verdict_v2(answer):
    """Rule v2 (primary): leading yes/no after stripping markdown, quotes and one attribution clause; else phrase rules on the first sentence."""
    text = (answer or "").lstrip(_LEAD)
    text = _ATTRIBUTION.sub("", text, count=1).lstrip(_LEAD)
    if re.match(r"yes\b", text, re.I):
        return "SUPPORT"
    if re.match(r"no\b", text, re.I):
        return "CONTRADICT"
    first = re.split(r"\. |\n", text, maxsplit=1)[0]
    if _CONTRADICT_PHRASES.search(first):
        return "CONTRADICT"
    if _SUPPORT_PHRASES.search(first):
        return "SUPPORT"
    if _NEGATED_VERB.search(first):
        return "CONTRADICT"
    return None


def verdict_of(record, rule="v2"):
    """Verdict under rule v2 (default) or v1 (first word yes/no, `parse_verdict`); refused answers carry no verdict."""
    if record.get("refused"):
        return None
    return parse_verdict_v2(record["answer"]) if rule == "v2" else parse_verdict(record["answer"])


def gold_map(question_files):
    """{claim id: gold label} over all question files (first non-null label wins)."""
    gold = {}
    for data in question_files:
        for records in (g["records"] for g in data["gates"].values()):
            for r in records:
                if r["kind"] == "scifact" and r.get("gold_label") and r["id"] not in gold:
                    gold[r["id"]] = r["gold_label"]
    return gold


def labelled(records, gold):
    """SciFact records whose claim has a single SUPPORT/CONTRADICT gold verdict."""
    return [r for r in records if r["kind"] == "scifact" and gold.get(r["id"]) in LABELS]


def verdict_stats(records, gold, rule="v2"):
    """Counts for verdict accuracy over the labelled claims of one condition."""
    claims = [r for r in records if r["kind"] == "scifact"]
    lab = labelled(records, gold)
    with_verdict = [r for r in lab if verdict_of(r, rule) is not None]
    correct = [r for r in lab if verdict_of(r, rule) == gold[r["id"]]]
    return {"claims": len(claims), "unlabelled": len(claims) - len(lab), "labelled": len(lab), "no_verdict": len(lab) - len(with_verdict),
            "with_verdict": len(with_verdict), "correct": len(correct)}


def flags(records, key, kind="scifact"):
    """{id: bool} of a record key over the records of ``kind``."""
    return {r["id"]: bool(r[key]) for r in records if r["kind"] == kind}


def supported(r):
    return (not r["refused"]) and bool(r["cites_relevant"])


def fmt_p(p):
    return f"{p:.4f}" if p >= 0.0001 else "<0.0001"


def pp(a, b, n):
    """Difference of two counts out of n in percentage points, signed."""
    return f"{(a - b) / n * 100:+.1f}" if n else "n/a"


def pair_rows(entries):
    """Rows (label cells, only-first, only-second, n, Δpp, p, Holm p) for entries [(label cells, first flags, second flags)] in one Holm family."""
    results = [(label, *mcnemar(first, second)) for label, first, second in entries]
    adjusted = holm([r[4] for r in results], FAMILY) if results else []
    return [[*label, f"{b}", f"{c}", n, pp(b, c, n), fmt_p(p), fmt_p(a)] for (label, b, c, n, p), a in zip(results, adjusted, strict=True)]


# ---------------------------------------------------------------- loading

def input_files(question_dir):
    """[(chat model, question file, claim-wording file)] in the pre-registered model order."""
    return [(model, Path(question_dir) / endtoend_output_name(model, query_form="question"), claim)
            for model, claim in zip(CHAT_MODELS, CLAIM_FILES, strict=True)]


def check(name, data, partial):
    """Every condition holds the same ids in the same order (full runs also 100 + 100 items) and the called/empty flags agree."""
    ids = [r["id"] for r in data["gates"]["no_floor"]["records"]]
    for c in CONDITIONS:
        recs = data["gates"][c]["records"]
        assert [r["id"] for r in recs] == ids, f"{name}: item ids differ between conditions"
        assert all(r["model_called"] != r["retrieved_none"] for r in recs), name
    if not partial:
        assert len(ids) == 200, f"{name}: {len(ids)} items, expected 200"


def condition_records(data, shared=None):
    """{condition: records}, optionally restricted to ids in ``shared``."""
    return {c: [r for r in data["gates"][c]["records"] if shared is None or r["id"] in shared] for c in CONDITIONS}


# ---------------------------------------------------------------- report

def build_report(models, partial, missing):
    """``models`` = [(chat model, question data, claim data, question path, claim path)] for the models whose files exist."""
    gold = gold_map([q for _, q, *_ in models])
    parts = ["# End-to-end gate experiment, SciFact claims phrased as questions (round six, E1)", "",
             f"Produced by `paper/analysis/round6/{SCRIPT}`. Every number below is computed by that script.", "",
             "Input files:"]
    parts += [f"- `{rel(qp)}` (question wording)\n- `{rel(cp)}` (claim wording, rounds four and five)" for _, _, _, qp, cp in models]
    parts += ["- `evaluation/endtoend.py` (`parse_verdict` = rule v1, `endtoend_output_name`; imported)",
              "- `paper/analysis/round5/endtoend5.py` (model files, `declined` rule, Wilson cell; imported)",
              "- `evaluation/stats.py` (Wilson interval, exact McNemar)"]
    parts = ["\n".join(parts)]
    if partial or missing:
        parts.append("**PARTIAL.** Run with `--allow-partial`; models without a question file: " + (", ".join(missing) or "none")
                     + ". Item counts may be below 200 (timing sample). Do not report these numbers.")
    parts.append(
        "Pre-registered analysis (R6 pre-registration, E1; `.claude/plans/claims.md`). Items: the same 100 SciFact test claims and 100 FiQA "
        "questions (`sample_seed` 13) as the claim-wording runs; the claim text became \"Is it true that <claim>?\" through a fixed template. "
        "Conditions: no floor, default floor 0.50, calibrated floor 0.60; temperature 0; chat models llama3:latest, qwen2.5:7b, llama3.2:3b. "
        "**Gold verdict**: the SciFact release evidence labels (SUPPORT / CONTRADICT); claims without evidence have no gold verdict and are "
        "excluded from verdict accuracy (counts below). **Verdict rule v2 (primary)**, applied to non-refused answers only (refused = no verdict), case-insensitive, to the saved answers of both wordings: (1) strip leading whitespace, markdown (* # > - _ `) and quotes; (2) drop one leading attribution clause matching `^(according to|based on|from)\\b[^,]{0,80},\\s*` and strip again; (3) starts with the word \"yes\" -> SUPPORT, with \"no\" -> CONTRADICT; (4) else take the first sentence (up to the first \". \" or newline or end); (5) it contains \"not true\", \"is false\", \"are false\", \"incorrect\", \"not supported\" or \"not the case\" -> CONTRADICT; (6) else \"it is true\", \"is true\" or \"this is true\" -> SUPPORT; (7) else a negated verb ((is|are|was|were|does|do|did|has|have|can) not, isn't, aren't, doesn't, don't, didn't) -> CONTRADICT; (8) else no verdict. **Rule v1 (sensitivity check)**: the answer, stripped of leading whitespace, markdown and quotes, starts with the word \"yes\" or \"no\", else no verdict (`evaluation.endtoend.parse_verdict`, non-refused answers only); reported alongside v2 with no-verdict counts per cell. **Refusal** = the saved `refused` flag. **Declined (FiQA)** = `refused` or an answer starting "
        "\"I could not find\" (round-five rule). **Supported** = not refused and the answer cites a judged abstract. Question vs claim wording is "
        "paired by item id: exact two-sided McNemar test on the discordant pairs (\"only question\" = true under the question wording and false "
        "under the claim wording), Holm-adjusted over the three models within each condition (family size 3). Gate effect = floor_0.60 vs "
        "no_floor, same test, Holm over the models. Intervals are Wilson 95%. Everything else is descriptive.")
    if not models:
        parts.append("No question file found; nothing to analyse.")
        return "\n\n".join(parts) + "\n"

    # design
    rows = []
    for model, q, c, _, _ in models:
        for form, d in (("question", q), ("claim", c)):
            rows.append([model, form, d.get("condition_order_seed", "none"),
                         " -> ".join(d["condition_order"]) if "condition_order" in d else "not recorded",
                         f"{d['claims']} + {d['offtopic']}", d["generated"]])
    parts.append("## Design and condition order")
    parts.append(table(["Chat model", "Wording", "Order seed", "Condition run order", "Items (claims + FiQA)", "Generated"], rows))

    # restrict claim files to the shared ids
    shared = {}
    for model, q, c, _, _ in models:
        qids = {r["id"] for r in q["gates"]["no_floor"]["records"]}
        cids = {r["id"] for r in c["gates"]["no_floor"]["records"]}
        shared[model] = qids & cids
        if qids != cids:
            parts.append(f"Note ({model}): question and claim files hold {len(qids)} and {len(cids)} items; {len(shared[model])} shared "
                         "items are paired.")
    QR = {m: condition_records(q, shared[m]) for m, q, *_ in models}
    CR = {m: condition_records(c, shared[m]) for m, _, c, *_ in models}

    # A. refusal
    rows = []
    for m in QR:
        for cond in CONDITIONS:
            cells = []
            for form in (QR, CR):
                sc = [r for r in form[m][cond] if r["kind"] == "scifact"]
                cells.append(wilson_cell(sum(bool(r["refused"]) for r in sc), len(sc)) if sc else "n/a")
            rows.append([m, cond, *cells])
    parts.append("## Primary: claim refusal rate (SciFact claims; refused = saved flag)")
    parts.append(table(["Chat model", "Condition", "Question wording", "Claim wording"], rows))
    parts.append("### Question vs claim wording: paired refusal (exact McNemar, Holm over models within a condition)")
    rows = []
    for cond in CONDITIONS:
        rows += pair_rows([([m, cond], flags(QR[m][cond], "refused"), flags(CR[m][cond], "refused")) for m in QR])
    parts.append(table(["Chat model", "Condition", "Only question refused", "Only claim refused", "Paired claims", "Δ refusal (pp, question − claim)",
                        "p (exact)", "Holm p"], rows))

    # B. verdict accuracy
    for rule, rule_name in (("v2", "rule v2, primary"), ("v1", "rule v1, sensitivity check")):
        for form_name, form in (("question wording", QR), ("claim wording (descriptive; parse rule applied to saved answers)", CR)):
            rows = []
            for m in form:
                for cond in CONDITIONS:
                    v = verdict_stats(form[m][cond], gold, rule)
                    rows.append([m, cond, v["claims"], v["unlabelled"], v["labelled"], v["no_verdict"],
                                 wilson_cell(v["correct"], v["labelled"]) if v["labelled"] else "n/a",
                                 wilson_cell(v["correct"], v["with_verdict"]) if v["with_verdict"] else "n/a"])
            parts.append(f"## Verdict accuracy, {form_name}, {rule_name}")
            parts.append("Labelled = claims with a SUPPORT or CONTRADICT gold verdict; unlabelled claims (no evidence in the release file) are "
                         "excluded. No verdict = labelled claims without a verdict (refused, or the rule could not read the answer). Correct / "
                         "labelled counts a missing verdict as wrong; correct / with verdict does not.")
            parts.append(table(["Chat model", "Condition", "Claims", "Without gold (excluded)", "Labelled", "No verdict (of labelled)",
                                "Correct / labelled", "Correct / labelled with verdict"], rows))

    # C. supported, FiQA decline, calls avoided, latency
    rows = []
    for m in QR:
        for cond in CONDITIONS:
            sc = [r for r in QR[m][cond] if r["kind"] == "scifact"]
            sc_c = [r for r in CR[m][cond] if r["kind"] == "scifact"]
            rows.append([m, cond, wilson_cell(sum(supported(r) for r in sc), len(sc)) if sc else "n/a",
                         wilson_cell(sum(supported(r) for r in sc_c), len(sc_c)) if sc_c else "n/a"])
    parts.append("## Supported answers (answered and cites a judged abstract)")
    parts.append(table(["Chat model", "Condition", "Question wording", "Claim wording"], rows))
    rows = []
    for m in QR:
        for cond in CONDITIONS:
            fq = [r for r in QR[m][cond] if r["kind"] == "fiqa"]
            fq_c = [r for r in CR[m][cond] if r["kind"] == "fiqa"]
            rows.append([m, cond, wilson_cell(sum(declined(r) for r in fq), len(fq)) if fq else "n/a",
                         wilson_cell(sum(declined(r) for r in fq_c), len(fq_c)) if fq_c else "n/a"])
    parts.append("## FiQA decline (string rules)")
    parts.append(table(["Chat model", "Condition", "Question wording", "Claim wording"], rows))
    rows, lat = [], []
    for m in QR:
        for cond in CONDITIONS:
            for form, recs in (("question", QR[m][cond]), ("claim", CR[m][cond])):
                sc = [r for r in recs if r["kind"] == "scifact"]
                fq = [r for r in recs if r["kind"] == "fiqa"]
                n = len(recs)
                rows.append([m, cond, form, f"{sum(r['retrieved_none'] for r in recs)}/{n}", f"{sum(r['retrieved_none'] for r in fq)}/{len(fq)}",
                             f"{sum(r['retrieved_none'] for r in sc)}/{len(sc)}", sum(bool(r["error"]) for r in recs)])
                mean = lambda items: f"{np.mean([r['ms'] for r in items]) / 1000:.2f}" if items else "n/a"  # noqa: E731
                lat.append([m, cond, form, mean(recs), mean(sc), mean(fq)])
    parts.append("## Model calls avoided (retrieval returned nothing)")
    parts.append(table(["Chat model", "Condition", "Wording", "Avoided, all", "Avoided, FiQA", "Avoided, SciFact claims", "Error responses"], rows))
    parts.append("## Mean latency per item (seconds)")
    parts.append("Conditions ran in sequence (question runs in randomised order, seed 20261203); claim-wording runs of rounds four and five "
                 "have the order shown in the design table, so differences between wordings are confounded by run order.")
    parts.append(table(["Chat model", "Condition", "Wording", "Mean, all", "Mean, SciFact", "Mean, FiQA"], lat))

    # D. retrieval check
    rows = []
    for cond in CONDITIONS:
        rows += pair_rows([([m, cond], flags(QR[m][cond], "retrieved_relevant"), flags(CR[m][cond], "retrieved_relevant")) for m in QR])
    parts.append("## Retrieval check: a judged abstract among the retrieved chunks, question vs claim wording")
    parts.append("Retrieval returns the same chunks for the same query text; the wording changes the query, so this checks that the question "
                 "template did not change what was retrieved. Exact McNemar, Holm over models within a condition.")
    parts.append(table(["Chat model", "Condition", "Only question retrieved", "Only claim retrieved", "Paired claims",
                        "Δ retrieved (pp, question − claim)", "p (exact)", "Holm p"], rows))
    rows = []
    for m in QR:
        for cond in CONDITIONS:
            for form, recs in (("question", QR[m][cond]), ("claim", CR[m][cond])):
                sc = [r for r in recs if r["kind"] == "scifact"]
                rows.append([m, cond, form, wilson_cell(sum(bool(r["retrieved_relevant"]) for r in sc), len(sc)) if sc else "n/a"])
    parts.append(table(["Chat model", "Condition", "Wording", "Judged abstract retrieved"], rows))

    # E. gate effect
    parts.append("## Gate effect (question wording): floor_0.60 vs no_floor")
    parts.append("Refusal: all claims paired by id; 'only floor' = refused with the floor and not without. Correct verdict: labelled claims only; "
                 "'only floor' = correct with the floor and not without (a missing verdict is not correct). Exact McNemar, Holm over the models "
                 "within each outcome.")
    ref_entries, ver_entries = [], []
    for m in QR:
        ref_entries.append(([m, "refusal"], flags(QR[m]["floor_0.60"], "refused"), flags(QR[m]["no_floor"], "refused")))
        correct = {cond: {r["id"]: verdict_of(r) == gold[r["id"]] for r in labelled(QR[m][cond], gold)} for cond in ("floor_0.60", "no_floor")}
        ver_entries.append(([m, "correct verdict"], correct["floor_0.60"], correct["no_floor"]))
    parts.append(table(["Chat model", "Outcome", "Only floor_0.60", "Only no_floor", "Paired claims", "Δ (pp, floor − no floor)", "p (exact)", "Holm p"],
                       pair_rows(ref_entries) + pair_rows(ver_entries)))
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-partial", action="store_true", help="analyse the models whose question files exist; writes endtoend6.PARTIAL.md")
    parser.add_argument("--question-dir", default=str(QUESTION_DIR), help="Folder holding the endtoend-<model>-question.json files")
    parser.add_argument("--out-dir", default=str(OUT))
    args = parser.parse_args(argv)
    models, missing = [], []
    for model, qpath, cpath in input_files(args.question_dir):
        if not qpath.exists():
            missing.append(f"{model} ({rel(qpath)})")
            continue
        if not cpath.exists():
            raise SystemExit(f"claim-wording file {cpath} is missing")
        q, c = load(qpath), load(cpath)
        check(f"{model} question", q, args.allow_partial)
        check(f"{model} claim", c, args.allow_partial)
        models.append((model, q, c, qpath, cpath))
    if missing and not args.allow_partial:
        raise SystemExit("missing question files (use --allow-partial to analyse the rest):\n  " + "\n  ".join(missing))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / ("endtoend6.PARTIAL.md" if args.allow_partial else "endtoend6.md")
    out.write_text(build_report(models, args.allow_partial, missing), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
