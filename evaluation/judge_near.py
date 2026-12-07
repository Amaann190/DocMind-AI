"""Round eight, E9: are the near-topic queries really unanswerable? Two judge models read the top documents of each near-topic list.

Pre-registration: "R8 pre-registration" in ``.claude/plans/claims.md``. For every collection the near-topic list of a test query is its
``refill_hybrid_no_floor`` ranking from the nomic sweep with the judged (qrels-relevant) documents removed, exactly as
``evaluation.sufficiency`` builds the ``near_topic`` group. The top 5 documents (300 words each) and the query go into the fixed prompt
below; a judge (qwen3:8b with thinking off, gemma3:4b; temperature 0) answers Yes or No. A near-topic query is *verified unanswerable*
when both judges answer No. The validation group is a seeded sample of 100 answerable test queries per collection (``beir.sample``, seed 13)
whose top 5 documents are shown with the judged documents present; the judges' Yes rate there shows whether they can recognise
an answer. One JSON line per (group, query id) is appended to ``--out`` (raw reply and parsed Yes/No); finished queries are skipped.

  python -m evaluation.judge_near --sweep paper/results/round5/sweep-scifact-nomic-embed-text-latest-round4-refill.json \\
      --dataset scifact --model qwen3:8b --endpoint http://127.0.0.1:11435 --out paper/results/round8/judge-scifact-qwen3-8b.jsonl
"""
import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

from evaluation import beir, sufficiency

CONFIG = sufficiency.DEFAULT_CONFIG
TOP_DOCS = 5
WORD_BUDGET = 300
VALIDATION_N = 100
SAMPLE_SEED = 13
NUM_CTX = 4096
NUM_PREDICT = 16  # the reply is one word; room for "Yes." and a stray newline
MODELS = ("qwen3:8b", "gemma3:4b")
GROUPS = ("near_topic", "validation")
THINKING_OFF = ("qwen3",)  # model families sent ``think: false``
# Fixed in the pre-registration (``claims.md``, "R8 pre-registration", E9).
PROMPT = (
    "You will see numbered passages and then a query (a question or a claim).\n\n"
    "Passages:\n{passages}\n\n"
    "Query: {query}\n\n"
    "Using only the passages, can the query be answered, or the claim be supported or refuted? "
    "Answer Yes only if a passage states the needed information; a passage on a related topic that does not state it does not count. "
    "Answer with one word: Yes or No."
)
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_LEAD = " \t\r\n*#>-_`'\"‘’“”([ "


def build_prompt(query, passages, budget=WORD_BUDGET):
    """The fixed prompt with numbered passages of at most ``budget`` words each."""
    return sufficiency.build_prompt(query, passages, budget, PROMPT)


def strip_thinking(text):
    """``text`` without ``<think>...</think>`` blocks; None when a block is opened and never closed (the answer never came)."""
    text = _THINK.sub("", text or "")
    return None if re.search(r"<think>", text, re.I) else text


def parse_reply(text):
    """"Yes" or "No" from the first word of the reply (case, markdown, quotes and trailing punctuation ignored; a thinking block is skipped); else None."""
    body = strip_thinking(text)
    if body is None:
        return None
    word = body.lstrip(_LEAD).split(maxsplit=1)
    if not word:
        return None
    word = word[0].strip(".,!:;)]*\"'`’”").lower()
    return "Yes" if word == "yes" else "No" if word == "no" else None


def chat_body(model, prompt, num_ctx=NUM_CTX, num_predict=NUM_PREDICT):
    """Ollama /api/chat request body: temperature 0, seed 0, no streaming; thinking switched off for the models that think."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_predict": num_predict, "num_ctx": num_ctx}}
    if model.lower().startswith(THINKING_OFF):
        body["think"] = False
    return body


def ask(endpoint, model, prompt, num_ctx=NUM_CTX, timeout=900, attempts=3):
    """One chat call (retried on network errors); returns the parsed JSON response."""
    request = urllib.request.Request(endpoint.rstrip("/") + "/api/chat", data=json.dumps(chat_body(model, prompt, num_ctx)).encode(),
                                     headers={"Content-Type": "application/json"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as handle:  # noqa: S310 - local Ollama
                return json.load(handle)
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)


def validation_items(rows, config=CONFIG, n=VALIDATION_N, seed=SAMPLE_SEED, count=TOP_DOCS):
    """[(query id, query, doc ids, 0)] for ``n`` seeded answerable test queries, judged documents kept."""
    chosen = beir.sample(rows["test"], n, seed)
    return [(qid, row["query"], sufficiency.top_documents(row[config], count), 0) for qid, row in chosen.items()]


def items_for(group, rows, relevant, config=CONFIG, count=TOP_DOCS):
    """Query items of one judge group: ``near_topic`` (judged documents removed) or ``validation``."""
    if group == "near_topic":
        return sufficiency.group_items(rows, "near_topic", config, relevant, count)
    if group == "validation":
        return validation_items(rows, config, count=count)
    raise ValueError(f"unknown judge group {group!r}; choose from {GROUPS}")


def judge_record(group, qid, query, model, docs, removed, response, latency_ms, words=WORD_BUDGET, num_ctx=NUM_CTX):
    """The stored record of one judge call (see the module docstring)."""
    message = response.get("message") or {}
    reply = message.get("content", "")
    tokens = response.get("prompt_eval_count")
    return {"group": group, "id": qid, "query": query, "model": model, "doc_ids": docs, "n_docs": len(docs), "removed_relevant": removed,
            "word_budget": words, "reply": reply, "thinking_chars": len(message.get("thinking") or ""), "answer": parse_reply(reply),
            "latency_ms": latency_ms, "prompt_tokens": tokens, "eval_tokens": response.get("eval_count"),
            "truncated": bool(tokens is not None and tokens >= num_ctx - 1)}


def run(rows, corpus, groups, *, model, endpoint, out, relevant=None, config=CONFIG, limit=0, words=WORD_BUDGET, count=TOP_DOCS,
        num_ctx=NUM_CTX, query=ask, clock=time.perf_counter, log=print):
    """Judge every pending (group, query); returns the number of new records. ``query`` is injectable for tests."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = sufficiency.done_keys(out)
    written = 0
    with out.open("a", encoding="utf-8") as handle:
        for group in groups:
            items = items_for(group, rows, relevant, config, count)
            items = items[:limit] if limit else items
            todo = [item for item in items if (group, item[0]) not in done]
            log(f"  {group}: {len(todo)} to do, {len(items) - len(todo)} done", flush=True)
            for number, (qid, text, docs, removed) in enumerate(todo, 1):
                if docs:
                    prompt = build_prompt(text, [corpus[doc] for doc in docs], words)
                    began = clock()
                    response = query(endpoint, model, prompt, num_ctx)
                    record = judge_record(group, qid, text, model, docs, removed, response, round((clock() - began) * 1000), words, num_ctx)
                else:  # no document to show: no call, and no answer (counted as not verified)
                    record = {"group": group, "id": qid, "query": text, "model": model, "doc_ids": [], "n_docs": 0, "removed_relevant": removed,
                              "word_budget": words, "reply": "", "thinking_chars": 0, "answer": None, "latency_ms": 0, "prompt_tokens": 0,
                              "eval_tokens": 0, "truncated": False}
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                written += 1
                if number % 50 == 0:
                    log(f"  {group}: {number}/{len(todo)}", flush=True)
    return written


def summarize(path):
    """{group: {"n", "yes", "no", "unparsed", "truncated"}} of a judge jsonl."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        row = out.setdefault(record["group"], {"n": 0, "yes": 0, "no": 0, "unparsed": 0, "truncated": 0})
        row["n"] += 1
        row["yes" if record["answer"] == "Yes" else "no" if record["answer"] == "No" else "unparsed"] += 1
        row["truncated"] += bool(record.get("truncated"))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", required=True, help="Nomic sweep JSON (round-5 SciFact/NFCorpus/SciDocs or round-7 FiQA)")
    parser.add_argument("--dataset", required=True, choices=["scifact", "nfcorpus", "scidocs", "fiqa"])
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--endpoint", default="http://127.0.0.1:11435")
    parser.add_argument("--out", required=True, help="JSONL file (appended to; finished queries are skipped)")
    parser.add_argument("--groups", default=",".join(GROUPS))
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--num-ctx", type=int, default=NUM_CTX)
    parser.add_argument("--limit", type=int, default=0, help="At most this many queries per group (timing runs)")
    args = parser.parse_args(argv)
    sweep_path = Path(args.sweep)
    if not sweep_path.exists():
        raise SystemExit(f"sweep file not found: {sweep_path}")
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))
    if sweep["dataset"] != args.dataset:
        raise SystemExit(f"{sweep_path.name} is a {sweep['dataset']} sweep, not {args.dataset}")
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    bad = [g for g in groups if g not in GROUPS]
    if bad:
        raise SystemExit(f"unknown groups {bad}; choose from {list(GROUPS)}")
    folder = beir.ensure_beir(args.dataset)
    corpus = beir.load_corpus(folder)
    relevant = beir.load_split(folder, sweep.get("split") or "test")[1]
    out = Path(args.out)
    meta = {"experiment": "judge-near", "sweep": sweep_path.name, "dataset": args.dataset, "model": args.model, "config": args.config,
            "top_docs": TOP_DOCS, "word_budget": WORD_BUDGET, "temperature": 0, "seed": 0, "num_predict": NUM_PREDICT, "num_ctx": args.num_ctx,
            "think": False if args.model.lower().startswith(THINKING_OFF) else None, "prompt": PROMPT, "groups": groups,
            "validation": {"n": VALIDATION_N, "seed": SAMPLE_SEED}}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    started = time.perf_counter()
    written = run(sweep["rows"], corpus, groups, model=args.model, endpoint=args.endpoint, out=out, relevant=relevant, config=args.config,
                  limit=args.limit, num_ctx=args.num_ctx)
    seconds = round(time.perf_counter() - started)
    summary = summarize(out)
    print(f"  wrote {written} new records in {seconds}s; {json.dumps(summary)}", flush=True)
    if not args.limit:  # the marker the overnight runner waits for
        Path(str(out).removesuffix(".jsonl") + ".done.json").write_text(json.dumps({**meta, "summary": summary, "seconds_last_run": seconds}, indent=1),
                                                                         encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
