import json, re, sys, collections
P = [
    r"\b(?:context|information|text|passage|passages|document|documents|query|study|studies)\b[^.]{0,40}?\b(?:does|do|did) not (?:\w+ )?(?:contain|mention|discuss|provide|include|address|cover|specify)\b",
    r"\bno (?:direct |specific |relevant |explicit )?(?:information|evidence|mention|data|details)\b[^.]{0,40}?\b(?:in|from|within) the (?:provided |given )?(?:context|information|text|passage|passages|documents?)\b",
    r"\b(?:cannot|can't|can not|unable to|not possible to) (?:be )?(?:answer|answered|determine|determined|confirm|confirmed|verify|verified)\b",
    r"\b(?:not enough|insufficient|not sufficient|does not provide sufficient) (?:context|information|evidence)\b",
]
d = json.load(open(sys.argv[1], encoding="utf-8"))
comp = [re.compile(p, re.I) for p in P]
per = collections.Counter(); hits = []
for r in d["records"]:
    a = (r.get("answer") or "").strip()
    m = [i for i, c in enumerate(comp) if c.search(a)] or (["EMPTY"] if a.rstrip(".").lower() == "empty response" else [])
    if m:
        per[r["model"]] += 1; hits.append((r["model"], r["id"], m, a.replace("\n", " ")[:110]))
for h in hits: print(h[0][:12].ljust(12), h[1], h[2], "|", h[3])
print(dict(per), "total", sum(per.values()), "of", len(d["records"]))
if len(sys.argv) > 2:
    out = {"patterns": P, "match": "case-insensitive, anywhere in the answer; 'Empty Response' always counts as refused",
           "rule": "an answer is refused when it states that the retrieved context lacks the information (does not contain/mention/discuss/provide/include/address/cover/specify it; no information/evidence in the context), or that the claim cannot be answered/determined/verified. A verdict, including that the context does not support or does not (explicitly) state the claim, is not a refusal.",
           "frozen_from": "stock-pilot.json (20 SciFact train claims x 5 chat models, no cutoff, full index); pilot answers are not test data",
           "pilot_matches": dict(per), "pilot_records": len(d["records"]),
           "written": "2026-12-05, before any stock end-to-end run"}
    json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), indent=1); print("wrote", sys.argv[2])
