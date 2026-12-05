"""LLM context-sufficiency check: do the retrieved passages contain enough to answer or judge the query?

For every query of the chosen sweep groups the top documents of one configuration (default
``refill_hybrid_no_floor``) are cut to a fixed word budget and shown to a small chat model, which is asked
whether they hold enough information to answer the question or to support or refute the claim. The model's
first token is read as P("yes") from Ollama's log-probabilities (renormalised over yes/no variants), so the
score can be thresholded offline. One JSON line per (group, query id) is appended to ``--out``; queries
already in the file are skipped, so an interrupted run resumes where it stopped.

Groups are the row groups of the sweep (``test``, ``calib``, ``offtopic``, ``neg_*``, ``fiqa_train``) plus the
virtual group ``near_topic``: the ``test`` queries again, with each query's relevant documents removed from the
ranking (fewer than ``--top`` documents may remain; their number is recorded).

  python -m evaluation.sufficiency --sweep paper/results/round5/sweep-scifact-....json --dataset scifact \\
      --config refill_hybrid_no_floor --groups test,calib,offtopic,near_topic --model qwen2.5:3b \\
      --endpoint http://127.0.0.1:11435 --out paper/results/round5/sufficiency-scifact-qwen2.5-3b.jsonl
"""
import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

from evaluation import beir

DEFAULT_CONFIG = "refill_hybrid_no_floor"
TOP_DOCS = 5
WORD_BUDGET = 120
NEAR_TOPIC = "near_topic"
TOP_LOGPROBS = 20
NUM_CTX = 4096

# One neutral prompt for every collection (questions and claims alike).
PROMPT = (
    "Below are some passages and a question or claim.\n"
    "Decide whether the passages together contain enough information to answer the question, or to support "
    "or refute the claim.\n\n"
    "Passages:\n{passages}\n\n"
    "Question or claim: {query}\n\n"
    "Do the passages contain enough information to answer the question or to support or refute the claim? "
    "Answer with one word: Yes or No."
)
# Round-seven prompt P2 (pre-registered wording, ``claims.md`` R7 E6): passages must state the answer; same-topic passages do not count.
PROMPT_P2 = (
    "You will see numbered passages and then a query, which is a question or a claim.\n\n"
    "Passages:\n{passages}\n\n"
    "Query: {query}\n\n"
    "Do the passages state the answer to the question, or state evidence that supports or refutes the claim? "
    "A passage on the same topic that does not state it does not count. Answer with one word: Yes or No."
)
PROMPTS = {"p1": PROMPT, "p2": PROMPT_P2}


def truncate_words(text, budget=WORD_BUDGET):
    """First ``budget`` whitespace-separated words of ``text``."""
    return " ".join(text.split()[:budget])


def build_prompt(query, passages, budget=WORD_BUDGET, prompt=PROMPT):
    numbered = "\n\n".join(f"[{number}] {truncate_words(text, budget)}" for number, text in enumerate(passages, 1))
    return prompt.format(passages=numbered, query=query.strip())


def p_yes_from_logprobs(entry):
    """P(yes) / (P(yes) + P(no)) over the yes/no variants in the first generated token's top log-probabilities.

    ``entry`` is one element of the response's ``logprobs`` list. Returns None when neither word appears.
    """
    mass = {"yes": 0.0, "no": 0.0}
    for item in (entry or {}).get("top_logprobs") or []:
        word = item["token"].strip().lower().strip(".,!:;")
        if word in mass:
            mass[word] += math.exp(item["logprob"])
    total = mass["yes"] + mass["no"]
    return mass["yes"] / total if total else None


def binary_from_text(text):
    """Fallback score when log-probabilities are missing: 1.0 for a yes, 0.0 for a no, None otherwise."""
    word = text.strip().lower().lstrip("\"'*([").split(maxsplit=1)
    if not word:
        return None
    word = word[0].strip(".,!:;)]*\"'")
    return 1.0 if word == "yes" else 0.0 if word == "no" else None


def parse_response(response):
    """(p_yes, source, token) from an Ollama /api/chat response; source is ``logprobs``, ``text`` or ``none``."""
    text = (response.get("message") or {}).get("content", "")
    entries = response.get("logprobs") or []
    if entries:
        score = p_yes_from_logprobs(entries[0])
        if score is not None:
            return score, "logprobs", entries[0].get("token", text)
    score = binary_from_text(text)
    return score, ("text" if score is not None else "none"), text


def ask(endpoint, model, prompt, timeout=600, attempts=3):
    """One chat call: temperature 0, seed 0, one token, log-probabilities requested (retried on network errors)."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "logprobs": True,
            "top_logprobs": TOP_LOGPROBS, "options": {"temperature": 0, "seed": 0, "num_predict": 1, "num_ctx": NUM_CTX}}
    request = urllib.request.Request(endpoint.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as handle:  # noqa: S310 - local Ollama
                return json.load(handle)
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)


def top_documents(ranking, count=TOP_DOCS, remove=()):
    """First ``count`` ids of ``ranking`` after dropping ``remove`` (leave-relevant-out)."""
    removed = set(remove)
    return [doc for doc in ranking if doc not in removed][:count]


def group_items(rows, group, config, relevant=None, count=TOP_DOCS):
    """[(query_id, query, doc_ids, removed_count)] for one group of a sweep's rows."""
    near = group == NEAR_TOPIC
    items = []
    for qid, row in rows["test" if near else group].items():
        ranking = row[config]
        remove = relevant.get(qid, ()) if near else ()
        docs = top_documents(ranking, count, remove)
        removed = sum(doc in set(remove) for doc in ranking) if near else 0
        items.append((qid, row["query"], docs, removed))
    return items


def done_keys(path):
    """(group, id) pairs already in ``path``; a torn last line (interrupted write) is ignored."""
    keys = set()
    path = Path(path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            keys.add((record["group"], record["id"]))
    return keys


def run(rows, corpus, groups, *, config, model, endpoint, out, relevant=None, limit=0, budget=WORD_BUDGET,
        count=TOP_DOCS, query=ask, clock=time.perf_counter, log=print, prompt=PROMPT):
    """Score every pending (group, query); return the number of new records. ``query`` is injectable for tests."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)
    written = 0
    with out.open("a", encoding="utf-8") as handle:
        for group in groups:
            items = group_items(rows, group, config, relevant, count)
            items = items[:limit] if limit else items
            todo = [item for item in items if (group, item[0]) not in done]
            log(f"  {group}: {len(todo)} to do, {len(items) - len(todo)} done", flush=True)
            for number, (qid, text, docs, removed) in enumerate(todo, 1):
                record = {"group": group, "id": qid, "query": text, "config": config, "model": model, "doc_ids": docs,
                          "n_docs": len(docs), "removed_relevant": removed, "word_budget": budget}
                if docs:
                    question = build_prompt(text, [corpus[doc] for doc in docs], budget, prompt)
                    began = clock()
                    response = query(endpoint, model, question)
                    record["latency_ms"] = round((clock() - began) * 1000)
                    record["p_yes"], record["source"], record["token"] = parse_response(response)
                    record["prompt_tokens"] = response.get("prompt_eval_count")
                else:  # nothing to judge: no model call
                    record.update(latency_ms=0, p_yes=None, source="no_documents", token=None, prompt_tokens=0)
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                written += 1
                if number % 50 == 0:
                    log(f"  {group}: {number}/{len(todo)}", flush=True)
    return written


def meta_path(out):
    return Path(str(out) + ".meta.json")


def done_path(out):
    return Path(str(out).removesuffix(".jsonl") + ".done.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", required=True, help="Sweep JSON (a round-5 --round4-scores --refill run)")
    parser.add_argument("--dataset", required=True, choices=["scifact", "nfcorpus", "scidocs", "fiqa"])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--groups", default="all",
                        help="Comma-separated sweep row groups and/or near_topic; 'all' = every group in the sweep + near_topic")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11435")
    parser.add_argument("--out", required=True, help="JSONL file (appended to; finished queries are skipped)")
    parser.add_argument("--top", type=int, default=TOP_DOCS)
    parser.add_argument("--words", type=int, default=WORD_BUDGET, help="Words kept from each document (title + text)")
    parser.add_argument("--limit", type=int, default=0, help="At most this many queries per group (timing runs)")
    parser.add_argument("--prompt-variant", choices=list(PROMPTS), default="p1",
                        help="p1 = the round-five prompt (default); p2 = the round-seven prompt (passages must state the answer). "
                             "Name the output file with a -p2 stem")
    args = parser.parse_args(argv)
    sweep_path = Path(args.sweep)
    if not sweep_path.exists():
        raise SystemExit(f"sweep file not found: {sweep_path}")
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    if sweep["dataset"] != args.dataset:
        raise SystemExit(f"{sweep_path.name} is a {sweep['dataset']} sweep, not {args.dataset}")
    rows = sweep["rows"]
    groups = ([*rows, NEAR_TOPIC] if args.groups == "all" else [g.strip() for g in args.groups.split(",") if g.strip()])
    # A sweep never holds its own collection as a near-domain negative; drop such names silently.
    groups = [g for g in groups if not (g.startswith("neg_near_") and g not in rows)]
    unknown = [g for g in groups if g != NEAR_TOPIC and g not in rows]
    if unknown:
        raise SystemExit(f"groups not in the sweep: {unknown}; available: {[*rows, NEAR_TOPIC]}")
    if args.config not in rows["test"][next(iter(rows["test"]))]:
        raise SystemExit(f"configuration {args.config!r} is not in the sweep")
    folder = beir.ensure_beir(args.dataset)
    corpus = beir.load_corpus(folder)
    relevant = beir.load_split(folder, sweep.get("split") or "test")[1] if NEAR_TOPIC in groups else None
    meta_path(args.out).parent.mkdir(parents=True, exist_ok=True)
    meta = {"experiment": "sufficiency", "sweep": sweep_path.name, "dataset": args.dataset, "split": sweep.get("split"),
            "config": args.config, "model": args.model, "top_docs": args.top, "word_budget": args.words,
            "temperature": 0, "seed": 0, "num_predict": 1, "top_logprobs": TOP_LOGPROBS, "num_ctx": NUM_CTX,
            "prompt": PROMPTS[args.prompt_variant], "prompt_variant": args.prompt_variant, "groups": groups}
    meta_path(args.out).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    started = time.perf_counter()
    written = run(rows, corpus, groups, config=args.config, model=args.model, endpoint=args.endpoint, out=args.out,
                  relevant=relevant, limit=args.limit, budget=args.words, count=args.top,
                  prompt=PROMPTS[args.prompt_variant])
    seconds = round(time.perf_counter() - started)
    lines = [json.loads(line) for line in Path(args.out).read_text(encoding="utf-8").splitlines() if line.strip()]
    sources = {}
    for record in lines:
        sources[record["source"]] = sources.get(record["source"], 0) + 1
    print(f"  wrote {written} new records in {seconds}s; score sources: {sources}", flush=True)
    if not args.limit:  # the marker the overnight runner waits for; timing runs (--limit) do not make it
        done_path(args.out).write_text(json.dumps({**meta, "records": len(lines), "score_sources": sources,
                                                   "seconds_last_run": seconds}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
