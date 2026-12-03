"""Local llama3.1:8b judge for the SQuAD repeat-run responses. Resume-safe; stdlib only.

Reads ``out/judge_items_r5.jsonl`` (written by judge_r5.py), takes the unique (model, id, response) triples, skips the ones
whose response equals the response judged in round four (labels in round4/out/judge_llama.jsonl) and those already written,
and appends the rest to ``out/judge_llama_r5.jsonl`` as {id, model, response_sha1, label, raw}.

The prompt, options and endpoint are the round-four judge's (``round4/judge_llama.py`` is imported, not copied).
Usage: python paper/analysis/round5/judge_llama_r5.py [limit]
"""
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
R4 = HERE.parent / "round4"
sys.path.insert(0, str(R4))
import judge_llama as base  # noqa: E402  (ask, parse, URL, MODEL, SYSTEM of the round-four judge)


def sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pending(items=None, done=None):
    """Unique triples from the repeat items that still need a llama label."""
    if items is None:
        items = read_jsonl(OUT / "judge_items_r5.jsonl")
    judged_r4 = {(r["id"], r["model"]): r["response"] for r in read_jsonl(R4 / "out" / "judge_items.jsonl")}
    if done is None:
        path = OUT / "judge_llama_r5.jsonl"
        done = {(r["id"], r["model"], r["response_sha1"]) for r in read_jsonl(path)} if path.exists() else set()
    todo, seen = [], set()
    for item in items:
        key = (item["id"], item["model"], sha(item["response"]))
        if key in seen or key in done or judged_r4.get((item["id"], item["model"])) == item["response"]:
            continue
        seen.add(key)
        todo.append(item)
    return todo


def main(limit=None):
    todo = pending()
    print(f"{len(todo)} unique triples to judge", flush=True)
    if limit:
        todo = todo[:limit]
    with (OUT / "judge_llama_r5.jsonl").open("a", encoding="utf-8", newline="\n") as out:
        for n, item in enumerate(todo, 1):
            label = raw = None
            for _ in range(2):
                raw = base.ask(item)
                label = base.parse(raw)
                if label:
                    break
            out.write(json.dumps({"id": item["id"], "model": item["model"], "response_sha1": sha(item["response"]),
                                  "label": label or "UNPARSED", "raw": raw}, ensure_ascii=False) + "\n")
            out.flush()
            if n % 50 == 0:
                print(n, len(todo), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
