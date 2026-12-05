"""Extra negative query groups for the round-five abstention experiments.

Each group is a seeded sample (seed 13, the one behind the 300 FiQA off-topic queries) of at most 300
queries that go through exactly the same configurations and score capture as the ``offtopic`` group:

  neg_quora            Quora duplicate-question queries (BEIR test split): casual, general-interest questions
  neg_squad            SQuAD 2.0 dev question texts (deduplicated): encyclopaedic questions
  neg_near_<name>      test queries of each OTHER collection among scifact / nfcorpus / scidocs: near-domain
                       negatives (not checked for answerability against the indexed collection)
  fiqa_train           FiQA *train* queries disjoint from the FiQA test sample, for fitting a classifier only

``build_groups`` returns the query sets and a description (seed, sizes, sources) for the output JSON.

Round seven adds FiQA as a main collection: its off-topic group comes from SciFact (``offtopic_group``) and
only ``quora`` and ``squad`` apply (``near`` and ``fiqa_train`` need a scientific collection / FiQA as the source).
"""
import re

from evaluation import beir, squad

SEED = 13
SIZE = 300
COLLECTIONS = ("scifact", "nfcorpus", "scidocs")
NEGATIVE_DATASETS = (*COLLECTIONS, "fiqa")  # collections --negatives can run on
KINDS = ("quora", "squad", "near", "fiqa_train")
TRAINING_ONLY = ("fiqa_train",)


def normalize(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def dedupe(queries):
    """Keep the first query (in id order) of every distinct normalized text."""
    seen, kept = set(), {}
    for qid in sorted(queries):
        key = normalize(queries[qid])
        if key and key not in seen:
            seen.add(key)
            kept[qid] = queries[qid]
    return kept


def parse_kinds(text):
    """``"quora,squad"`` -> ``["quora", "squad"]``; ``"all"`` selects every kind; unknown kinds are an error."""
    kinds = [part.strip() for part in (text or "").split(",") if part.strip()]
    if kinds == ["all"]:
        return list(KINDS)
    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown:
        raise ValueError(f"unknown negative group(s) {unknown}; choose from {list(KINDS)} or 'all'")
    return list(dict.fromkeys(kinds))


def group_names(kinds, dataset):
    names = []
    for kind in kinds:
        if kind == "near":
            names += [f"neg_near_{other}" for other in COLLECTIONS if other != dataset]
        elif kind == "fiqa_train":
            names.append("fiqa_train")
        else:
            names.append(f"neg_{kind}")
    return names


def fiqa_train_sample(offtopic, n=SIZE, seed=SEED, data_dir=None):
    """FiQA train queries sharing no id and no text with the FiQA test split (so none with the off-topic sample)."""
    folder = beir.ensure_beir("fiqa", *([data_dir] if data_dir else []))
    test = beir.load_split(folder, "test")[0]
    train = beir.load_split(folder, "train")[0]
    blocked_texts = {normalize(text) for text in test.values()} | {normalize(text) for text in offtopic.values()}
    pool = {qid: text for qid, text in train.items()
            if qid not in test and qid not in offtopic and normalize(text) not in blocked_texts}
    return beir.sample(dedupe(pool), n, seed), len(pool)


def near_group(other, n=SIZE, seed=SEED, data_dir=None):
    """(sample, pool size): ``n`` deduplicated test queries of collection ``other``, the ``neg_near_<other>`` group."""
    pool = dedupe(beir.load_split(beir.ensure_beir(other, *([data_dir] if data_dir else [])), "test")[0])
    return beir.sample(pool, n, seed), len(pool)


def offtopic_group(dataset, n=SIZE, seed=SEED, data_dir=None):
    """(queries, source description) of the ``offtopic`` row group: FiQA test queries, or SciFact test claims for FiQA itself."""
    other = "scifact" if dataset == "fiqa" else "fiqa"
    folder = beir.ensure_beir(other, *([data_dir] if data_dir else []))
    return beir.sample(beir.load_split(folder, "test")[0], n, seed), f"BEIR {other} test queries (seed {seed})"


def build_groups(kinds, dataset, offtopic, n=SIZE, seed=SEED, data_dir=None):
    """Return ``({group: {query_id: text}}, info)`` for the requested ``kinds``."""
    if dataset not in COLLECTIONS and "near" in kinds:
        raise ValueError(f"near-domain negatives need one of {COLLECTIONS}, not {dataset!r}")
    if dataset == "fiqa" and "fiqa_train" in kinds:
        raise ValueError("fiqa_train negatives are FiQA queries; they do not apply when FiQA is the collection")
    extra = [data_dir] if data_dir else []
    groups, sources = {}, {}
    for kind in kinds:
        if kind == "quora":
            pool = dedupe(beir.load_split(beir.ensure_beir("quora", *extra), "test")[0])
            groups["neg_quora"] = beir.sample(pool, n, seed)
            sources["neg_quora"] = {"source": "BEIR quora test queries", "pool": len(pool)}
        elif kind == "squad":
            questions = squad.load_squad(squad.ensure_squad(*extra))[1]
            pool = dedupe({item["id"]: item["question"] for item in questions})
            groups["neg_squad"] = beir.sample(pool, n, seed)
            sources["neg_squad"] = {"source": "SQuAD 2.0 dev questions (deduplicated)", "pool": len(pool)}
        elif kind == "near":
            for other in COLLECTIONS:
                if other != dataset:
                    groups[f"neg_near_{other}"], pool = near_group(other, n, seed, data_dir)
                    sources[f"neg_near_{other}"] = {"source": f"BEIR {other} test queries", "pool": pool}
        elif kind == "fiqa_train":
            sample, pool = fiqa_train_sample(offtopic, n, seed, data_dir)
            groups["fiqa_train"] = sample
            sources["fiqa_train"] = {"source": "BEIR fiqa train queries, disjoint from the FiQA test split",
                                     "pool": pool, "training_only": True}
    for name, queries in groups.items():
        sources[name]["n"] = len(queries)
    return groups, {"seed": seed, "size": n, "offtopic_seed": seed, "groups": sources}


def rejection_summary(rows, names, groups):
    """Per group and configuration: how many queries returned no document (the gate rejected them)."""
    from evaluation import stats
    out = {}
    for group in groups:
        group_rows = rows.get(group) or {}
        if not group_rows:
            continue
        out[group] = {"n": len(group_rows)}
        for name in names:
            rejected = sum(not row[name] for row in group_rows.values())
            out[group][name] = {"rejection": rejected / len(group_rows), "ci": stats.wilson(rejected, len(group_rows))}
    return out
