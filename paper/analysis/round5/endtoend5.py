"""End-to-end gate experiment: llama3.2:3b (round five, randomised condition order) against llama3 8B and qwen2.5 7B (round four).

Run from the repo root: python paper/analysis/round5/endtoend5.py
Metrics follow the paper's end-to-end paragraph and `paper/analysis/round4/number_audit.py` / `paper/analysis/taskB.py`:
calls avoided, latency per condition, FiQA declines by the string rules, SciFact refusals although a judged abstract was retrieved,
answers citing a judged abstract.
"""

import numpy as np

from common5 import OUT, RESULTS, ROOT, header, load, rel, table
from evaluation import squad, stats

SCRIPT = "endtoend5.py"
MODELS = [("llama3:latest (8B)", RESULTS / "endtoend-llama3-latest.json"),
          ("qwen2.5:7b", RESULTS / "endtoend-qwen2.5-7b.json"),
          ("llama3.2:3b", RESULTS / "round5" / "endtoend-llama3.2-3b.json")]
CONDITIONS = ("no_floor", "floor_0.50", "floor_0.60")
BOOT, BOOT_SEED = 10_000, 0  # as paper/analysis/taskB.py


def wilson_cell(k, n):
    lo, hi = stats.wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} [{lo:.0%}, {hi:.0%}]"


def boot_mean(values):
    values = np.asarray(values, float)
    rng = np.random.default_rng(BOOT_SEED)
    means = values[rng.integers(0, len(values), (BOOT, len(values)))].mean(axis=1)
    return float(values.mean()), *np.percentile(means, [2.5, 97.5])


def declined(record):
    """The string rules of number_audit.py: DocMind's missing-evidence sentence anywhere, or an answer opening 'I could not find'."""
    return bool(record["refused"]) or record["answer"].startswith("I could not find")


def main():
    data = {name: load(path) for name, path in MODELS}
    for name, d in data.items():
        ids = [r["id"] for r in d["gates"]["no_floor"]["records"]]
        assert len(ids) == 200 and all([r["id"] for r in d["gates"][c]["records"]] == ids for c in CONDITIONS), name
        assert all(r["model_called"] != r["retrieved_none"] for g in d["gates"].values() for r in g["records"]), name
    inputs = [rel(path) for _, path in MODELS] + ["evaluation/endtoend.py (is_refused, run order logic; read, not run)",
                                                 "paper/analysis/round4/number_audit.py, paper/analysis/taskB.py (metric definitions; read, not run)"]
    parts = [header(SCRIPT, inputs, "End-to-end gate experiment with three chat models")]
    parts.append(
        "100 answerable SciFact test claims and 100 off-topic FiQA questions (same sample, `sample_seed` 13) through the full DocMind answer path "
        "(Nomic embeddings, top-3 chunks, cutoff 0.3, temperature 0) under three gate conditions: no floor, the default floor 0.50 and the calibrated "
        "floor 0.60. `refused` is the saved flag (`squad.is_refusal` or DocMind's fallback sentence). The FiQA decline rule is the "
        "number_audit rule: `refused` or an answer starting with \"I could not find\". 'Calls avoided' = items for which retrieval returned "
        "nothing, so the chat model was never called. Wilson 95% intervals; latency is the per-item wall-clock time of the saved records "
        f"(`ms`). Paired latency differences use {BOOT:,} bootstrap resamples over items (seed {BOOT_SEED}, as taskB.py).")

    # design / order
    rows = []
    for name, d in data.items():
        rows.append([name, d["embedding"], d["temperature"], f"{d['claims']} + {d['offtopic']}", d.get("condition_order_seed", "none"),
                     " -> ".join(d["condition_order"]) if "condition_order" in d else
                     "not recorded in the file (code default without --randomise-order: floor_0.50 -> floor_0.60 -> no_floor)",
                     d["generated"], d["index_seconds"], d["seconds"]])
    parts.append("## Run design and condition order")
    parts.append(table(["Chat model", "Embedding", "Temperature", "Items (claims + FiQA)", "Order seed", "Condition run order",
                        "Generated", "Index seconds", "Total seconds"], rows))

    calls, lat, lat_diff, declines, sci, examples = [], [], [], [], [], []
    for name, d in data.items():
        G = {c: d["gates"][c]["records"] for c in CONDITIONS}
        for c in CONDITIONS:
            recs = G[c]
            fq = [r for r in recs if r["kind"] == "fiqa"]
            sc = [r for r in recs if r["kind"] == "scifact"]
            assert len(fq) == len(sc) == 100
            calls.append([name, c, f"{sum(r['retrieved_none'] for r in recs)}/200", f"{sum(r['retrieved_none'] for r in fq)}/100",
                          f"{sum(r['retrieved_none'] for r in sc)}/100", sum(bool(r["error"]) for r in recs)])
            ms = lambda items: np.array([r["ms"] for r in items], float)  # noqa: E731
            lat.append([name, c, f"{ms(recs).mean() / 1000:.2f}", f"{ms(fq).mean() / 1000:.2f}", f"{ms(sc).mean() / 1000:.2f}",
                        f"{np.median(ms(recs)) / 1000:.2f}", f"{np.percentile(ms(recs), 95) / 1000:.2f}", f"{ms(recs).max() / 1000:.1f}"])
            miss = [r for r in fq if not declined(r)]
            declines.append([name, c, f"{sum(bool(r['refused']) for r in fq)}/100", f"{sum(declined(r) for r in fq)}/100",
                             f"{sum(r['retrieved_none'] for r in fq)}",
                             f"{sum(bool(r['refused']) and not r['retrieved_none'] for r in fq)}", len(miss)])
            examples += [[name, c, r["query"][:70], r["answer"][:140].replace("\n", " ").replace("|", "/")] for r in miss[:3]]
            refused_retrieved = sum(r["refused"] and r["retrieved_relevant"] for r in sc)
            answered = [r for r in sc if not r["refused"]]
            sci.append([name, c, wilson_cell(sum(r["refused"] for r in sc), 100), wilson_cell(sum(r["retrieved_relevant"] for r in sc), 100),
                        refused_retrieved, f"{sum(r['retrieved_relevant'] and not r['refused'] for r in sc)}", len(answered),
                        f"{sum(bool(r['cites_relevant']) for r in answered)}/{len(answered)}",
                        wilson_cell(sum((not r["refused"]) and bool(r["cites_relevant"]) for r in sc), 100)])
        # paired latency differences vs no_floor
        base = {r["id"]: r for r in G["no_floor"]}
        for c in ("floor_0.50", "floor_0.60"):
            cells = [name, f"{c} − no_floor"]
            for kind in ("fiqa", "scifact", None):
                diff = [r["ms"] - base[r["id"]]["ms"] for r in G[c] if kind is None or r["kind"] == kind]
                mean, lo, hi = boot_mean(diff)
                cells.append(f"{mean / 1000:+.2f} [{lo / 1000:+.2f}, {hi / 1000:+.2f}]")
            lat_diff.append(cells)

    parts.append("## Model calls avoided (retrieval returned nothing)")
    parts.append(table(["Chat model", "Condition", "Avoided, all 200", "Avoided, FiQA", "Avoided, SciFact claims", "Error responses"], calls))
    parts.append("## Latency per condition (seconds)")
    parts.append(table(["Chat model", "Condition", "Mean, all 200", "Mean, FiQA", "Mean, SciFact", "Median, all", "95th percentile, all", "Maximum, all"], lat))
    parts.append("Paired mean latency difference to the no-floor condition (seconds, items paired by id). The conditions ran in sequence, so "
                 "differences are confounded by run order (see the order table); llama3.2:3b used a randomised order.")
    parts.append(table(["Chat model", "Contrast", "FiQA items", "SciFact claims", "All 200"], lat_diff))
    parts.append("## FiQA declines by the string rules")
    parts.append("Refused = the saved flag; Declined = the saved flag or an answer starting with \"I could not find\" (number_audit rule); "
                 "gate-empty = retrieval returned nothing; model-refused = refused although chunks were retrieved; Not detected = FiQA answers "
                 "matching neither rule (examples below).")
    parts.append(table(["Chat model", "Condition", "Refused (saved flag)", "Declined (string rules)", "Gate-empty", "Model-refused",
                        "Not detected"], declines))
    if examples:
        parts.append("FiQA answers not detected by the string rules (first three per condition):")
        parts.append(table(["Chat model", "Condition", "Question", "Answer (start)"], examples))
    parts.append("## SciFact claims: refusals, retrieval of a judged abstract, answers citing one")
    parts.append("Retrieved relevant = a judged (qrels) abstract was among the retrieved chunks; refused-though-retrieved = refused with a judged "
                 "abstract retrieved; answered = not refused; citing = the answer cites ([n]) a judged abstract; supported = answered and citing.")
    parts.append(table(["Chat model", "Condition", "Refused", "Retrieved relevant", "Refused although retrieved", "Answered although retrieved",
                        "Answered", "Answered citing a judged abstract", "Supported (of 100)"], sci))
    (OUT).mkdir(exist_ok=True)
    (OUT / "endtoend5.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(OUT / "endtoend5.md")


if __name__ == "__main__":
    main()
