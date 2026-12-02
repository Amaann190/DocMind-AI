"""Compare strict grade, sol judge and llama judge; re-estimate Size-and-family contrasts."""
import json

import numpy as np

from calibration import OUT, SEED
from squad_runs import MODELS, corrected_runs

GOOD = {"CORRECT_ANSWER", "CORRECT_ABSTAIN"}
GRADERS = ("strict", "sol", "llama")
LLAMA_FAMILY = ("llama3.2-1b", "llama3.2-3b", "llama3.1-8b", "llama3-latest")
QWEN_FAMILY = tuple(m for m in MODELS if m.startswith("qwen"))
PAIRS = (
    (2, 1, "total"), (3, 2, "total"), (3, 0, "total"), (5, 4, "total"), (6, 5, "total"),
    (5, 2, "answerable"), (5, 2, "abstention"), (6, 3, "answerable"), (6, 3, "abstention"),
    (6, 3, "total"), (6, 7, "abstention"),
)


def read(name):
    return {(r["id"], r["model"]): r for r in map(json.loads, (OUT / name).read_text(encoding="utf-8").splitlines()) if r}


def key(model):
    return model.replace(":", "-")


def kappa(a, b):
    a, b = np.array(a, bool), np.array(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return po, (po - pe) / (1 - pe)


def main():
    runs, items = corrected_runs()
    sol, llama = read("judge_sol.jsonl"), read("judge_llama.jsonl")
    assert len(llama) == 1600, len(llama)
    grade = {g: {} for g in GRADERS}  # grader -> model -> qid -> bool
    for it in items:
        m, k = key(it["model"]), (it["id"], it["model"])
        grade["strict"].setdefault(m, {})[it["id"]] = it["strict_grade"]
        grade["sol"].setdefault(m, {})[it["id"]] = sol[k]["label"] in GOOD
        grade["llama"].setdefault(m, {})[it["id"]] = llama[k]["label"] in GOOD
    unans = {it["id"]: it["corrected_label"] == "unanswerable" for it in items}
    unparsed = sum(r["label"] == "UNPARSED" for r in llama.values())

    L = ["# Judge comparison: strict grade, sol judge, llama3.1:8b judge", "",
         "Correct = CORRECT_ANSWER or CORRECT_ABSTAIN; PARTIAL, WRONG_* and UNPARSED count as incorrect. "
         "Cells are total /200, answerable /109, abstain /91.", "",
         f"UNPARSED llama labels: {unparsed} of 1600.", "",
         "## Per-model counts", "", "| Model | strict | sol | llama |", "|---|---|---|---|"]

    def cnt(g, m):
        a = sum(v for q, v in grade[g][m].items() if not unans[q])
        b = sum(v for q, v in grade[g][m].items() if unans[q])
        return a, b

    for m in MODELS:
        cells = []
        for g in GRADERS:
            a, b = cnt(g, m)
            cells.append(f"{a + b} / {a} / {b}")
        L.append(f"| {m} | " + " | ".join(cells) + " |")

    flat = {g: [grade[g][m][it["id"]] for it in items for m in [key(it["model"])]] for g in GRADERS}
    L += ["", "## Pairwise agreement (all 1600 items)", "", "| Pair | Agreement % | Cohen's kappa |", "|---|---:|---:|"]
    for a, b in (("strict", "sol"), ("strict", "llama"), ("sol", "llama")):
        po, k = kappa(flat[a], flat[b])
        L.append(f"| {a}-{b} | {100 * po:.1f} | {k:.3f} |")

    L += ["", "## Self-preference check", "",
          "| Answer family | Items | llama-sol agreement % | kappa | sol total correct | llama total correct | llama minus sol |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name, fam in (("llama", LLAMA_FAMILY), ("qwen", QWEN_FAMILY)):
        s = [grade["sol"][m][q] for m in fam for q in grade["sol"][m]]
        l = [grade["llama"][m][q] for m in fam for q in grade["llama"][m]]
        po, k = kappa(s, l)
        L.append(f"| {name} | {len(s)} | {100 * po:.1f} | {k:.3f} | {sum(s)} | {sum(l)} | {sum(l) - sum(s):+d} |")

    L += ["", "## Size and family comparisons under each grader", "",
          "First model minus second, percentage points, original runs. Article bootstrap: 35 articles, "
          f"10,000 resamples, seed {SEED}, 95% percentile interval. Detect = interval excludes zero.", "",
          "| Models | Endpoint | strict Δ [CI] | sol Δ [CI] | llama Δ [CI] | Direction and detection hold under all three |",
          "|---|---|---|---|---|---|"]
    example = runs[MODELS[0]]["original"]
    titles = sorted({r["title"] for r in example.values()})
    sampled = np.random.default_rng(SEED).integers(35, size=(10_000, 35))
    for a, b, ep in PAIRS:
        ids = [q for q in example if ep == "total" or unans[q] == (ep == "abstention")]
        cluster = np.array([titles.index(example[q]["title"]) for q in ids])
        denom = np.bincount(cluster, minlength=35)[sampled].sum(axis=1)
        res = []
        for g in GRADERS:
            diff = np.array([int(grade[g][MODELS[a]][q]) - int(grade[g][MODELS[b]][q]) for q in ids])
            num = np.bincount(cluster, weights=diff, minlength=35)[sampled].sum(axis=1)
            lo, hi = np.percentile(100 * num / denom, [2.5, 97.5])
            res.append((100 * diff.mean(), lo, hi))
        sign = {int(np.sign(r[0])) for r in res}
        det = {(r[1] > 0) or (r[2] < 0) for r in res}
        holds = len(sign) == 1 and len(det) == 1
        L.append(f"| {MODELS[a]} − {MODELS[b]} | {ep} | " + " | ".join(f"{p:+.2f} [{lo:+.2f}, {hi:+.2f}]" for p, lo, hi in res)
                 + f" | {'Yes' if holds else 'NO'} |")
    (OUT / "judge_compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
