"""End-to-end gate experiment: does the evidence floor save model calls without hurting answers?

100 answerable SciFact test claims and 100 off-topic FiQA questions go through the full DocMind
answer path (retrieval gate, then generation) under three gate settings: the default floor
0.50, the calibrated floor 0.60 and no floor. Per item: retrieved passages (``retrieved``, in
citation order, and ``retrieved_docs``, the distinct documents), whether retrieval returned
nothing (so the model was never called), the answer, whether it refused, whether it cites a
relevant document (SciFact claims, via qrels) and latency.

``--query-form question`` (round six) sends each SciFact claim as "Is it true that <claim>?" (fixed template,
no LLM rewrite); every SciFact record also carries the parsed yes/no ``verdict`` of the answer and, when the
SciFact release file is present, the ``gold_label`` (SUPPORT / CONTRADICT / None) of the claim.

Round seven adds two modes (pre-registration "R7 pre-registration" in ``.claude/plans/claims.md``):

* ``--wording-mix SEED`` (E4): no floor; each of the 100 SciFact claims is sent as written, as a question and as
  a question again, all 300 calls in one list shuffled with SEED, so both wordings run interleaved in one session.
  Output ``endtoend-<model>-wordmix.json`` (one flat list of records with ``form`` and ``copy``).
* ``--remove-judged`` (E3): the judged (qrels-relevant) documents of the sampled claims are removed from the indexed
  corpus (ids saved in the output); ``--near-nfcorpus N`` adds N NFCorpus test queries (the seeded sample of the
  300-query ``neg_near_nfcorpus`` group) as items of kind ``nfcorpus_near``; ``--gates`` picks the conditions.
  Output ``endtoend-<model>-noevidence.json``. Both modes store the verdict by rule v2 (``verdict``) and rule v1.

Round eight (E7, "R8 pre-registration" in ``.claude/plans/claims.md``) reuses ``--remove-judged`` with 300 claims and adds three
options: ``--save-chunks`` stores, per item, the chunks DocMind passed to the model plus the pre-floor candidate list
(``evaluation.e7.ChunkRecorder``), so gates can be decided offline; ``--shuffle-items SEED`` shuffles the order of the calls inside
each condition (the one-condition E7 run has no condition order to shuffle); ``--output-variant`` names the output file (``e7``).
"""
import json
import random
import re
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from evaluation import beir, negatives, squad, stats

GATES = (("floor_0.50", 0.50), ("floor_0.60", 0.60), ("no_floor", None))
FALLBACK = squad.FALLBACK
QUERY_FORMS = ("claim", "question")
WORDMIX, NOEVIDENCE = "wordmix", "noevidence"
NFCORPUS_NEAR = "nfcorpus_near"
SCIFACT_LABELS = Path(__file__).resolve().parents[1] / "data" / "scifact-release" / "x" / "data" / "claims_dev.jsonl"


def add_arguments(p):
    p.add_argument("--endpoint", default="http://localhost:11434")
    p.add_argument("--model", default="nomic-embed-text:latest", help="Embedding model")
    p.add_argument("--out", default="output/research")
    p.add_argument("--chat-model", required=True)
    p.add_argument("--n-claims", type=int, default=100, help="Answerable SciFact test claims")
    p.add_argument("--n-offtopic", type=int, default=100, help="Off-topic FiQA questions")
    p.add_argument("--sample-seed", type=int, default=13)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=None, help="Ollama sampling seed (default: not set)")
    p.add_argument("--randomise-order", type=int, default=None, metavar="SEED",
                   help="Run the gate conditions in an order shuffled with this seed (default: floor_0.50, floor_0.60, no_floor)")
    p.add_argument("--query-form", choices=QUERY_FORMS, default="claim",
                   help="Send SciFact claims as written (claim) or as 'Is it true that <claim>?' (question)")
    p.add_argument("--scifact-labels", default=str(SCIFACT_LABELS),
                   help="SciFact release claims_dev.jsonl (gold SUPPORT/CONTRADICT labels); missing file = no gold labels")
    p.add_argument("--wording-mix", type=int, default=None, metavar="SEED",
                   help="E4: no floor, 100 claims x (claim, question, question again) as one list shuffled with SEED")
    p.add_argument("--remove-judged", action="store_true",
                   help="E3: remove the judged documents of the sampled claims from the indexed SciFact corpus")
    p.add_argument("--near-nfcorpus", type=int, default=0, metavar="N",
                   help="E3: also ask N NFCorpus test queries (sample of the neg_near_nfcorpus group, --sample-seed) of the index")
    p.add_argument("--gates", default=None, help="Comma-separated conditions to run (default: all of floor_0.50, floor_0.60, no_floor)")
    p.add_argument("--save-chunks", action="store_true",
                   help="E7: store per item the retrieved chunks (text, document, dense similarity, keyword flag) and the pre-floor candidates")
    p.add_argument("--shuffle-items", type=int, default=None, metavar="SEED",
                   help="E7: shuffle the order of the items within each condition with this seed (default: fixed order)")
    p.add_argument("--output-variant", default="", help="Output file suffix replacing the query-form suffix (e.g. e7)")


def select_gates(labels=None):
    """The conditions named in the comma-separated ``labels`` (all when empty), in canonical order."""
    wanted = [part.strip() for part in (labels or "").split(",") if part.strip()]
    unknown = [label for label in wanted if label not in dict(GATES)]
    if unknown:
        raise SystemExit(f"unknown gate(s) {unknown}; choose from {[label for label, _ in GATES]}")
    return [gate for gate in GATES if not wanted or gate[0] in wanted]


def item_order(items, seed=None):
    """``items`` in a fixed order, or shuffled with ``seed`` (a copy; the input list is not changed)."""
    items = list(items)
    if seed is not None:
        random.Random(seed).shuffle(items)
    return items


def gate_order(seed=None, gates=GATES):
    """The gate conditions in run order: the fixed order, or shuffled with ``seed``."""
    gates = list(gates)
    if seed is not None:
        random.Random(seed).shuffle(gates)
    return gates


def claim_to_question(text):
    """'Is it true that <claim>?': whitespace and trailing periods removed, first letter lowercased only when the second is lowercase."""
    claim = text.strip().rstrip(".?").rstrip()
    if len(claim) > 1 and claim[1].islower():
        claim = claim[0].lower() + claim[1:]
    return f"Is it true that {claim}?"


def parse_verdict(answer):
    """SUPPORT when the answer opens with the word yes, CONTRADICT when it opens with no, else None (leading markdown and quotes ignored)."""
    opening = answer.lstrip(" \t\r\n*#>-_`'\"\u2018\u2019\u201c\u201d")
    if re.match(r"yes\b", opening, re.IGNORECASE):
        return "SUPPORT"
    if re.match(r"no\b", opening, re.IGNORECASE):
        return "CONTRADICT"
    return None


_LEAD = " \t\r\n*#>-_`'\"‘’“”"
_ATTRIBUTION = re.compile(r"^(according to|based on|from)\b[^,]{0,80},\s*", re.I)
_CONTRADICT_PHRASES = re.compile(r"\b(not true|is false|are false|incorrect|not supported|not the case)\b", re.I)
_SUPPORT_PHRASES = re.compile(r"\b(it is true|is true|this is true)\b", re.I)
_NEGATED_VERB = re.compile(r"\b(?:(?:is|are|was|were|does|do|did|has|have|can) not|isn't|aren't|doesn't|don't|didn't)\b", re.I)


def parse_verdict_v2(answer):
    """Rule v2 (round-six amendment): leading yes/no after stripping markdown, quotes and one attribution clause; else phrase rules on the first sentence."""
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


def load_scifact_labels(path):
    """{claim id (str): "SUPPORT" | "CONTRADICT" | "MIXED" | None} from the evidence labels of the SciFact release file."""
    labels = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found = {sentence["label"] for sets in (row.get("evidence") or {}).values() for sentence in sets}
        labels[str(row["id"])] = None if not found else next(iter(found)) if len(found) == 1 else "MIXED"
    return labels


def is_refused(answer):
    """The model (or the retrieval gate) said the documents do not contain the answer."""
    return squad.is_refusal(answer) or squad.normalize_answer(FALLBACK) in squad.normalize_answer(answer)


def cited_documents(answer, source_files):
    """Documents the answer cites: ``[n]`` marks (also inside "(from [n])") mapped to the numbered sources."""
    cited = []
    for number in dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", answer)):
        if 1 <= number <= len(source_files) and source_files[number - 1] not in cited:
            cited.append(source_files[number - 1])
    return cited


def cites_relevant(answer, source_files, relevant):
    return any(doc in relevant for doc in cited_documents(answer, source_files))


def gate_label(floor):
    return "no_floor" if floor is None else f"floor_{floor:.2f}"


def summarize_gate(records):
    """Gate-level numbers from per-item records (see ``run``)."""
    def rate(items, key):
        hits = sum(bool(i[key]) for i in items)
        return {"k": hits, "n": len(items), "rate": hits / len(items) if items else 0.0,
                "ci": stats.wilson(hits, len(items))}

    def mean_ms(items):
        return sum(i["ms"] for i in items) / len(items) if items else 0.0
    claims = [r for r in records if r["kind"] == "scifact"]
    offtopic = [r for r in records if r["kind"] == "fiqa"]
    near = [r for r in records if r["kind"] == NFCORPUS_NEAR]
    answered = [r for r in claims if not r["refused"]]
    for r in claims:
        r["supported"] = (not r["refused"]) and bool(r["cites_relevant"])
    summary = {"appropriate_refusals_fiqa": rate(offtopic, "refused"),
               "unnecessary_refusals_scifact": rate(claims, "refused"),
               "supported_answers_scifact": rate(claims, "supported"),
               "scifact_answered_cites_relevant": {"k": sum(bool(r["cites_relevant"]) for r in answered), "n": len(answered)},
               "retrieved_relevant_scifact": rate(claims, "retrieved_relevant"),
               "model_calls_avoided_all": rate(records, "retrieved_none"),
               "model_calls_avoided_fiqa": rate(offtopic, "retrieved_none"),
               "model_calls_avoided_scifact": rate(claims, "retrieved_none"),
               "mean_ms_all": mean_ms(records), "mean_ms_scifact": mean_ms(claims), "mean_ms_fiqa": mean_ms(offtopic),
               "errors": sum(bool(r.get("error")) for r in records)}
    if near:  # E3: NFCorpus queries asked of the SciFact index
        summary.update(refusals_nfcorpus_near=rate(near, "refused"), model_calls_avoided_nfcorpus_near=rate(near, "retrieved_none"),
                       mean_ms_nfcorpus_near=mean_ms(near))
    return summary


def build_items(claims, qrels, fiqa, query_form="claim", gold=None):
    """Query items: SciFact claims (as written, or as questions with the claim kept in ``claim``) then FiQA questions."""
    scifact = []
    for qid, text in claims.items():
        item = {"kind": "scifact", "id": qid, "query": claim_to_question(text) if query_form == "question" else text,
                "relevant": sorted(qrels[qid])}
        if query_form == "question":
            item["claim"] = text
        item["gold_label"] = None if gold is None else gold.get(str(qid))
        scifact.append(item)
    return scifact + [{"kind": "fiqa", "id": f"fiqa_{qid}", "query": text, "relevant": []} for qid, text in fiqa.items()]


def wordmix_calls(claims, qrels, gold, seed):
    """E4: three calls per claim (as written, as a question, as a question again), the whole list shuffled with ``seed``."""
    calls = []
    for qid, text in claims.items():
        base = {"kind": "scifact", "id": qid, "claim": text, "relevant": sorted(qrels[qid]),
                "gold_label": None if gold is None else gold.get(str(qid))}
        question = claim_to_question(text)
        calls += [{**base, "form": "claim", "copy": 1, "query": text}, {**base, "form": "question", "copy": 1, "query": question},
                  {**base, "form": "question", "copy": 2, "query": question}]
    random.Random(seed).shuffle(calls)
    return calls


def remove_judged(corpus, qrels, claim_ids):
    """E3: (corpus without the union of the claims' judged documents, sorted ids of that union)."""
    union = sorted({doc for qid in claim_ids for doc in qrels[qid]})
    gone = set(union)
    return {doc: text for doc, text in corpus.items() if doc not in gone}, union


def nfcorpus_near_items(count, seed=negatives.SEED):
    """E3 second item set: ``count`` NFCorpus test queries, ``beir.sample(<neg_near_nfcorpus group of the SciFact sweeps>, count, seed)``.

    The 300-query group is the one ``negatives.build_groups`` stores for SciFact (same pool, same seed), so the saved
    gate scores of the round-5 sweep cover these ids. Not checked for answerability against the SciFact index.
    """
    group, _ = negatives.near_group("nfcorpus")
    return [{"kind": NFCORPUS_NEAR, "id": qid, "query": text, "relevant": []} for qid, text in beir.sample(group, count, seed).items()]


def verdict_fields(answer, refused):
    """Verdict by rule v2 (``verdict``, none for a refused answer) and by rule v1 (``verdict_v1``)."""
    return {"verdict": None if refused else parse_verdict_v2(answer), "verdict_v1": None if refused else parse_verdict(answer)}


def answer_item(st, context_chat, item, rules="v1", recorder=None):
    """One call through the DocMind answer path; returns the per-item record (see the module docstring).

    ``rules`` = ``v1`` keeps the rounds-four-to-six record (SciFact items carry ``verdict`` by the first-word rule);
    ``v2`` stores the round-seven verdicts (``verdict_fields``). ``recorder`` (``e7.ChunkRecorder``) adds ``retrieval``.
    """
    st.session_state.update(messages=[], rag_history_start=0, last_doc_sources=[], last_doc_passages=[])
    if recorder is not None:
        recorder.last = None
    begun = time.perf_counter()
    answer = "".join(context_chat(item["query"], query_engine=None))
    ms = round((time.perf_counter() - begun) * 1000)
    files = [name.removesuffix(".txt") for name, _ in st.session_state.get("last_doc_sources") or []]
    refused = is_refused(answer)
    record = {**item, "retrieved": files, "retrieved_docs": list(dict.fromkeys(files)), "retrieved_none": not files, "model_called": bool(files),
              "answer": answer, "refused": refused, "error": answer.lstrip().startswith("⚠"), "cited": cited_documents(answer, files),
              "cites_relevant": cites_relevant(answer, files, set(item["relevant"])) if item["kind"] == "scifact" else None,
              "retrieved_relevant": bool(set(files) & set(item["relevant"])), "ms": ms}
    if item["kind"] == "scifact":
        record.update(verdict_fields(answer, refused) if rules == "v2" else {"verdict": parse_verdict(answer)})
    elif rules == "v2":
        record.update(verdict_fields(answer, refused))
    if recorder is not None:
        record["retrieval"] = recorder.last
    return record


@contextmanager
def pipeline(args, corpus, started):
    """Isolated DocMind session with ``corpus`` indexed and the hybrid retriever installed; yields (state, retriever, context_chat, index seconds)."""
    from llama_index.core import Document

    from evaluation import research
    from utils.llama_index import build_hybrid_retriever, create_index
    from utils.ollama import context_chat, verify_chat_model
    with ExitStack() as stack, research.live_state(args.endpoint, args.model, args.chat_model) as st:
        if args.seed is not None:
            stack.enter_context(patch("utils.ollama.create_llm", research.seeded_create_llm(args.seed)))
        if not verify_chat_model(args.chat_model, args.endpoint):
            raise SystemExit(f"Chat model {args.chat_model!r} is not installed at {args.endpoint}")
        st.session_state.update(selected_model=args.chat_model, temperature=args.temperature, eco_mode=False,
                                top_k=3, similarity_cutoff=research.CUTOFF,
                                system_prompt="Answer briefly and cite the supplied document passages.")
        index = create_index([Document(text=text, metadata={"file_name": f"{doc_id}.txt"})
                              for doc_id, text in corpus.items()])
        index_seconds = time.perf_counter() - started
        print(f"  indexed in {index_seconds:.0f}s", flush=True)
        hybrid = build_hybrid_retriever(index.as_retriever(similarity_top_k=3), index, top_k=3,
                                        similarity_cutoff=research.CUTOFF)
        st.session_state["retriever"] = hybrid
        yield st, hybrid, context_chat, index_seconds


def load_items(args):
    """(claims, qrels, corpus, gold, labels path) shared by every mode."""
    claims, qrels = beir.load_split(beir.ensure_beir("scifact"), "test")
    claims = beir.sample(claims, args.n_claims, args.sample_seed)
    corpus = beir.load_corpus(beir.ensure_beir("scifact"))
    labels_path = Path(args.scifact_labels)
    gold = load_scifact_labels(labels_path) if labels_path.exists() else None
    if gold is None:
        print(f"  warning: {labels_path} not found; gold_label is None for every claim", file=sys.stderr, flush=True)
    return claims, qrels, corpus, gold, labels_path


def run(args):
    from evaluation import research
    if args.wording_mix is not None:
        return run_wordmix(args)
    started = time.perf_counter()
    claims, qrels, corpus, gold, labels_path = load_items(args)
    fiqa = beir.sample(beir.load_split(beir.ensure_beir("fiqa"), "test")[0], args.n_offtopic, args.sample_seed) if args.n_offtopic else {}
    items = build_items(claims, qrels, fiqa, args.query_form, gold)
    extra = {}
    rules = "v1"
    if args.remove_judged:  # E3: the judged documents are not in the index
        corpus, removed = remove_judged(corpus, qrels, list(claims))
        extra["removed_judged"] = {"count": len(removed), "ids": removed, "corpus_docs": len(corpus)}
        print(f"  removed {len(removed)} judged documents; {len(corpus)} indexed", flush=True)
        rules = "v2"
    if args.near_nfcorpus:
        near = nfcorpus_near_items(args.near_nfcorpus, args.sample_seed)
        items += near
        extra["nfcorpus_near"] = {"n": len(near), "ids": [i["id"] for i in near], "sample_seed": args.sample_seed,
                                  "source": "beir.sample(neg_near_nfcorpus group of the SciFact sweeps, n, seed); not verified unanswerable"}
    gates = select_gates(args.gates)
    results = {}
    with pipeline(args, corpus, started) as (st, hybrid, context_chat, index_seconds):
        recorder = None
        if args.save_chunks:
            from evaluation import e7
            recorder = e7.ChunkRecorder(hybrid)
            st.session_state["retriever"] = recorder  # context_chat only calls .retrieve; the floor is still set on ``hybrid``
        run_order = gate_order(args.randomise_order, gates)
        print("  condition order: " + ", ".join(label for label, _ in run_order), flush=True)
        for label, floor in run_order:
            hybrid.evidence_floor = floor
            records = []
            call_order = item_order(items, args.shuffle_items)
            for number, item in enumerate(call_order, 1):
                records.append(answer_item(st, context_chat, item, rules, recorder))
                if number % 50 == 0:
                    print(f"  {label}: {number}/{len(items)}", flush=True)
            if args.shuffle_items is not None:  # the file lists the items in their canonical order whatever the call order was
                canonical = {item["id"]: number for number, item in enumerate(items)}
                records.sort(key=lambda record: canonical[record["id"]])
            results[label] = {"floor": floor, "summary": summarize_gate(records), "records": records}
            s = results[label]["summary"]
            print(f"  {label:11s} FiQA refused {s['appropriate_refusals_fiqa']['rate']:.0%}  SciFact refused "
                  f"{s['unnecessary_refusals_scifact']['rate']:.0%}  supported {s['supported_answers_scifact']['rate']:.0%}  "
                  + (f"NFCorpus refused {s['refusals_nfcorpus_near']['rate']:.0%}  " if "refusals_nfcorpus_near" in s else "")
                  + f"calls avoided {s['model_calls_avoided_all']['rate']:.0%}  {s['mean_ms_all']:.0f} ms", flush=True)
    payload = {"experiment": "endtoend", "chat_model": args.chat_model, "embedding": args.model, "temperature": args.temperature,
               "claims": len(claims), "offtopic": len(fiqa), "sample_seed": args.sample_seed, "index_seconds": round(index_seconds, 1),
               "seconds": round(time.perf_counter() - started), "gates": results,
               "generated": time.strftime("%Y-%m-%d %H:%M"), "query_form": args.query_form,
               "scifact_labels": str(labels_path) if gold is not None else None, **extra}
    if args.remove_judged:
        payload["experiment"] = "endtoend-noevidence"
    if args.seed is not None:
        payload["seed"] = args.seed
    if args.shuffle_items is not None:
        payload["item_order_seed"] = args.shuffle_items
        payload["call_order"] = [item["id"] for item in item_order(items, args.shuffle_items)]
    if args.save_chunks:
        payload["chunks_saved"] = True
    if args.randomise_order is not None:
        payload["condition_order"] = [label for label, _ in run_order]
        payload["condition_order_seed"] = args.randomise_order
        payload["gates"] = {label: results[label] for label, _ in gates}  # canonical key order
    research.write(args.out, endtoend_output_name(args.chat_model, args.temperature, args.seed, args.query_form,
                                                  args.output_variant or (NOEVIDENCE if args.remove_judged else "")), payload)


def run_wordmix(args):
    """E4: one shuffled list of (claim, form, copy) calls without a floor, all in one session."""
    from evaluation import research
    started = time.perf_counter()
    claims, qrels, corpus, gold, labels_path = load_items(args)
    calls = wordmix_calls(claims, qrels, gold, args.wording_mix)
    with pipeline(args, corpus, started) as (st, hybrid, context_chat, index_seconds):
        hybrid.evidence_floor = None
        records = []
        for number, call in enumerate(calls, 1):
            records.append(answer_item(st, context_chat, call, "v2"))
            if number % 25 == 0:
                print(f"  {number}/{len(calls)}", flush=True)
    summary = {}
    for form, copy in (("claim", 1), ("question", 1), ("question", 2)):
        part = [r for r in records if r["form"] == form and r["copy"] == copy]
        refused = sum(r["refused"] for r in part)
        summary[f"{form}_{copy}"] = {"n": len(part), "refused": refused, "ci": stats.wilson(refused, len(part)),
                                     "mean_ms": sum(r["ms"] for r in part) / len(part) if part else 0.0}
    payload = {"experiment": "endtoend-wordmix", "chat_model": args.chat_model, "embedding": args.model, "temperature": args.temperature,
               "claims": len(claims), "calls": len(records), "sample_seed": args.sample_seed, "order_seed": args.wording_mix,
               "floor": None, "index_seconds": round(index_seconds, 1), "seconds": round(time.perf_counter() - started),
               "summary": summary, "records": records, "generated": time.strftime("%Y-%m-%d %H:%M"),
               "verdict_rule": "v2 (verdict), v1 (verdict_v1); none for refused answers",
               "scifact_labels": str(labels_path) if gold is not None else None}
    if args.seed is not None:
        payload["seed"] = args.seed
    research.write(args.out, endtoend_output_name(args.chat_model, args.temperature, args.seed, variant=WORDMIX), payload)
    for key, s in summary.items():
        print(f"  {key:10s} refused {s['refused']}/{s['n']}  {s['mean_ms']:.0f} ms", flush=True)


def endtoend_output_name(chat_model, temperature=0.0, seed=None, query_form="claim", variant=""):
    """``variant`` (``wordmix``, ``noevidence``) replaces the query-form suffix."""
    from evaluation.research import slug
    return (f"endtoend-{slug(chat_model)}" + (f"-t{temperature}" if temperature else "") + (f"-s{seed}" if seed is not None else "")
            + (f"-{variant}" if variant else "-question" if query_form == "question" else "") + ".json")
