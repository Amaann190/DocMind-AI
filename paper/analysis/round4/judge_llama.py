"""Second judge: local llama3.1:8b via Ollama (stdlib only). Resume-safe."""
import json
import pathlib
import re
import sys
import urllib.request

OUT = pathlib.Path(__file__).parent / "out"
URL = "http://127.0.0.1:11435/api/chat"
MODEL = "llama3.1:8b"
LABELS = ("CORRECT_ANSWER", "CORRECT_ABSTAIN", "WRONG_ANSWER", "WRONG_ABSTAIN", "PARTIAL")
SYSTEM = (OUT / "judge_rubric.md").read_text(encoding="utf-8") + (
    '\n\nReply with only a JSON object of the form {"label": "<one of the five labels>"}, '
    "where the label is exactly one of: " + ", ".join(LABELS) + "."
)


def ask(item):
    user = (
        f"Question: {item['question']}\n"
        f"Corrected label: {item['corrected_label']}\n"
        f"Accepted gold answers: {json.dumps(item['gold_answers'], ensure_ascii=False)}\n"
        f"Response to judge: {item['response']}"
    )
    body = json.dumps({
        "model": MODEL, "stream": False, "format": "json",
        "options": {"temperature": 0, "seed": 0},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["message"]["content"]


def parse(raw):
    try:
        label = json.loads(raw).get("label")
        if label in LABELS:
            return label
    except Exception:
        pass
    found = {m for m in LABELS if re.search(rf"\b{m}\b", raw)}
    return found.pop() if len(found) == 1 else None


def main(limit=None):
    items = [json.loads(l) for l in (OUT / "judge_items.jsonl").read_text(encoding="utf-8").splitlines() if l]
    path = OUT / "judge_llama.jsonl"
    done = set()
    if path.exists():
        done = {(r["id"], r["model"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines() if path.exists() else []) if r}
    todo = [i for i in items if (i["id"], i["model"]) not in done]
    if limit:
        todo = todo[:limit]
    with path.open("a", encoding="utf-8", newline="\n") as out:
        for n, item in enumerate(todo, 1):
            label = raw = None
            for _ in range(2):
                raw = ask(item)
                label = parse(raw)
                if label:
                    break
            out.write(json.dumps({"id": item["id"], "model": item["model"], "label": label or "UNPARSED", "raw": raw}, ensure_ascii=False) + "\n")
            out.flush()
            if n % 50 == 0:
                print(n, len(todo), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
