"""Loader and metrics for the stock-LlamaIndex sweeps of round eight (E8), shared by `e8_stock_sweeps.py`, `e8_endtoend.py` and `e9_verified.py`.

A stock sweep (`paper/results/round8/stock-sweep-<dataset>-<embedder>.json`) stores per query the top-1 chunk similarity (`top1`) and the top-100 chunks
collapsed to documents (`docs`: [doc id, best-chunk similarity] in rank order) for every group. The answer path of the stock system with a cutoff t is
empty iff top1 < t (`evaluation.stock.passes_cutoff`).
"""

import numpy as np

from common8 import R8, R5, calibration_qrel_split, ndcg_at_k, qrels, load, lib5, fiqa_sweep_path  # noqa: F401
from evaluation import stock

EMBS = ("nomic", "all-minilm")
SLUG = {"nomic": "nomic-embed-text-latest", "all-minilm": "all-minilm-latest"}
DOCMIND_LABEL = {"nomic": "nomic", "all-minilm": "minilm"}
SWEEP_PREFIX = {"nomic": "nomic-embed-text", "all-minilm": "all-minilm"}
SKIP_GROUPS = ("test", "calib", "fiqa_train", "near_topic")
NEG = {"offtopic": "off-topic", "neg_quora": "Quora", "neg_squad": "SQuAD"}


def sweep_path(dataset, emb):
    return R8 / f"stock-sweep-{dataset}-{SLUG[emb]}.json"


def docmind_path(dataset, emb):
    """The DocMind round-5 (science) / round-7 (FiQA) refill sweep of the same embedder (holds `vector_only` lists)."""
    if dataset == "fiqa":
        return fiqa_sweep_path(DOCMIND_LABEL[emb])
    return R5 / f"sweep-{dataset}-{SWEEP_PREFIX[emb]}-latest-round4-refill.json"


def neg_label(key):
    return NEG.get(key) or "near-domain (" + key.removeprefix("neg_near_") + ")"


def _top1(row):
    return -np.inf if row["top1"] is None else float(row["top1"])


def _ranked(row):
    return [d for d, _ in row["docs"]]


def load_run(dataset, emb, with_docmind=True):
    """Light summary of one stock sweep (arrays only; the raw rows are dropped). None when the file does not exist yet."""
    path = sweep_path(dataset, emb)
    if not path.exists():
        return None
    payload = load(path)
    rows = payload["rows"]
    cal_split = calibration_qrel_split(payload)
    g_test, g_cal = qrels(dataset, "test"), qrels(dataset, cal_split)
    test_ids, cal_ids = list(rows["test"]), list(rows["calib"])
    assert list(rows["near_topic"]) == test_ids, (dataset, emb)
    run = {"dataset": dataset, "emb": emb, "name": f"{dataset} / {emb}", "path": path, "test_ids": test_ids, "cal_ids": cal_ids, "cal_split": cal_split,
           "n_docs": payload["documents"], "n_chunks": payload["chunks"], "generated": payload["generated"],
           "verified": payload.get("verified_against_stock_retriever"),
           "test_top1": np.array([_top1(rows["test"][q]) for q in test_ids]),
           "cal_top1": np.array([_top1(rows["calib"][q]) for q in cal_ids]),
           "near_top1": np.array([_top1(rows["near_topic"][q]) for q in test_ids]),
           "test_nd": np.array([ndcg_at_k(_ranked(rows["test"][q]), g_test[q], 10) for q in test_ids]),
           "cal_nd": np.array([ndcg_at_k(_ranked(rows["calib"][q]), g_cal[q], 10) for q in cal_ids]),
           "cal_hit": np.array([any(d in g_cal[q] for d in _ranked(rows["calib"][q])[:10]) for q in cal_ids]),
           "test_hit": np.array([any(d in g_test[q] for d in _ranked(rows["test"][q])[:10]) for q in test_ids]),
           "groups": {k: np.array([_top1(r) for r in rows[k].values()]) for k in rows if k not in SKIP_GROUPS},
           "calibration": stock.calibrate_cutoff(rows["calib"], g_cal)}
    run["calibration"].pop("grid_hit@10", None)
    if with_docmind:
        dm_path = docmind_path(dataset, emb)
        dm = load(dm_path)["rows"]["test"]
        assert set(dm) == set(test_ids), (dataset, emb, "DocMind sweep queries differ from the stock sweep's")
        run["docmind_dense_nd"] = np.array([ndcg_at_k(dm[q]["vector_only"], g_test[q], 10) for q in test_ids])
        run["docmind_path"] = dm_path
    return run


def passes(top1, t):
    return np.ones(len(top1), bool) if t is None else top1 >= t


def at_cutoff(run, t, idx):
    """Metrics of the stock system with cutoff t (None = off) on a run: kept answerable, nDCG@10 delta [CI] vs no cutoff, rejection per group,
    near-topic rejection, AUROC of the top-1 similarity (answerable vs off-topic)."""
    keep = passes(run["test_top1"], t)
    delta = run["test_nd"] * keep - run["test_nd"]
    out = {"t": t, "kept": int(keep.sum()), "n": len(keep), "delta": ci_triple(delta, idx),
           "rej": {k: (int((~passes(v, t)).sum()), len(v)) for k, v in run["groups"].items()},
           "near": (int((~passes(run["near_top1"], t)).sum()), len(run["near_top1"]))}
    out["auroc_offtopic"] = lib5.auroc(run["test_top1"], run["groups"]["offtopic"])
    out["auroc_near"] = lib5.auroc(run["test_top1"], run["near_top1"])
    return out


def ci_triple(values, idx):
    from common5 import ci
    return ci(values, idx)


def fmt_t(t):
    return "off" if t is None else f"{t:.4f}"


def draw_calibration_samples(run, n_draws=5000, size=100, seed=20261125):
    """Sample dependence (the Table IV design, `calibration_robustness.py`, "complement" form used for SciDocs): the pool is the run's calibration
    queries plus its evaluation queries; each draw takes `size` distinct pool queries as the calibration sample (seed `seed`, `rng.choice(n, size,
    replace=False)` in sequence), picks the highest grid cutoff keeping >= 98% of the sample's Hit@10 (none = cutoff off) and is evaluated on the remaining
    pool queries (nDCG@10 loss = no cutoff minus cutoff) and on the off-topic group (rejection share)."""
    top1 = np.concatenate([run["cal_top1"], run["test_top1"]])
    hit = np.concatenate([run["cal_hit"], run["test_hit"]])
    nd = np.concatenate([run["cal_nd"], run["test_nd"]])
    n = len(top1)
    grid = np.array(stock.GRID)
    passed = top1[:, None] >= grid[None, :]  # (n, 8)
    off = run["groups"]["offtopic"]
    off_rej = np.array([(off < t).mean() for t in grid])
    rng = np.random.default_rng(seed)
    chosen, loss, off_rate = np.empty(n_draws, int), np.empty(n_draws), np.empty(n_draws)
    lost_all = nd[:, None] * (~passed)  # nDCG lost per query at each grid cutoff
    for d in range(n_draws):
        sample = rng.choice(n, size, replace=False)
        base = hit[sample].sum()
        kept = (hit[sample][:, None] & passed[sample]).sum(axis=0)
        ok = np.nonzero(100 * kept >= 98 * base)[0]
        j = int(ok.max()) if len(ok) else -1
        chosen[d] = j
        if j < 0:
            loss[d], off_rate[d] = 0.0, 0.0
        else:
            rest = lost_all[:, j].sum() - lost_all[sample, j].sum()
            loss[d], off_rate[d] = rest / (n - size), off_rej[j]
    return {"n_pool": n, "chosen": chosen, "loss": loss, "off": off_rate, "n_draws": n_draws}


def sample_summary(s):
    loss, off, chosen = s["loss"], s["off"], s["chosen"]
    shares = {("off" if j < 0 else f"{stock.GRID[j]:.2f}"): int((chosen == j).sum()) for j in range(-1, len(stock.GRID))}
    return {"loss_gt_001": int((loss > 0.01).sum()), "n": s["n_draws"], "median_off": float(np.median(off)), "p5_off": float(np.percentile(off, 5)),
            "p95_off": float(np.percentile(off, 95)), "median_loss": float(np.median(loss)), "p5_loss": float(np.percentile(loss, 5)),
            "p95_loss": float(np.percentile(loss, 95)), "shares": shares}
