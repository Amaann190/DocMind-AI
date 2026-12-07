"""Round-eight pieces: E7 chunk capture / floor emulation / offline sufficiency scoring, E9 judges, E10 helpers, job lists.
No network and no model calls."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import beir, e7, e10, endtoend, judge_near, overnight, research, round8_jobs, sufficiency

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "benchmarks"
CLAIMS_MD = ROOT.parent / ".claude" / "plans" / "claims.md"


def node(node_id, doc, text, score):
    return SimpleNamespace(node=SimpleNamespace(node_id=node_id, metadata={"file_name": f"{doc}.txt"}, get_content=lambda: text), score=score)


class FakeHybrid:
    """Stands in for ``HybridRetriever``: ``retrieve`` calls ``_rank_candidates`` the way the real one does."""

    def __init__(self, ranked, vector_scores, hits, selected):
        self._ranked, self._vector, self._hits, self._selected = ranked, vector_scores, hits, selected
        self.docstore = SimpleNamespace(get_node=lambda node_id: SimpleNamespace(metadata={"file_name": f"{node_id.split('-')[0]}.txt"}))

    def _rank_candidates(self, query, rewritten, rrf, vector_scores, hits, *, apply_gate=True):
        return self._ranked

    def retrieve(self, query):
        self._rank_candidates(query, query, {}, self._vector, self._hits)
        return self._selected


def sample_hybrid():
    ranked = [("d1-0", 0.03), ("d2-0", 0.02), ("d3-0", 0.01), ("d4-0", 0.009), ("d5-0", 0.008)]
    vector = {"d1-0": 0.72, "d2-0": 0.55, "d3-0": 0.41, "d4-0": 0.33}
    hits = {"d3-0", "d5-0"}
    selected = [node("d1-0", "d1", "first chunk text", 0.72), node("d2-0", "d2", "second chunk", 0.55), node("d3-0", "d3", "third", 0.41)]
    return FakeHybrid(ranked, vector, hits, selected)


class ChunkRecorderTests(unittest.TestCase):
    def test_records_returned_chunks_candidates_and_survivor_counts(self):
        recorder = e7.ChunkRecorder(sample_hybrid())
        nodes = recorder.retrieve("Is it true that x?")
        self.assertEqual(len(nodes), 3)  # the retriever's own answer is passed through untouched
        info = recorder.last
        self.assertEqual([c["doc"] for c in info["chunks"]], ["d1", "d2", "d3"])
        self.assertEqual([c["rank"] for c in info["chunks"]], [1, 2, 3])
        self.assertEqual([c["sim"] for c in info["chunks"]], [0.72, 0.55, 0.41])
        self.assertEqual([c["kw"] for c in info["chunks"]], [False, False, True])
        self.assertEqual(info["chunks"][0]["text"], "first chunk text")
        self.assertEqual(info["query"], "Is it true that x?")
        self.assertEqual(info["n_ranked"], 5)
        self.assertEqual([c["doc"] for c in info["candidates"]], ["d1", "d2", "d3", "d4", "d5"])
        self.assertEqual(info["candidates"][4]["sim"], 0.0)  # keyword-only candidate: no dense similarity
        self.assertFalse(info["empty"])
        json.dumps(info)  # storable

    def test_spy_is_removed_after_the_call(self):
        hybrid = sample_hybrid()
        recorder = e7.ChunkRecorder(hybrid)
        recorder.retrieve("q")
        self.assertNotIn("_rank_candidates", vars(hybrid))
        recorder.retrieve("q again")  # reusable
        self.assertEqual(recorder.last["query"], "q again")

    def test_wrapper_exposes_the_wrapped_retriever_attributes(self):
        hybrid = sample_hybrid()
        hybrid.evidence_floor = 0.6
        self.assertEqual(e7.ChunkRecorder(hybrid).evidence_floor, 0.6)

    def test_empty_retrieval(self):
        recorder = e7.ChunkRecorder(FakeHybrid([], {}, set(), []))
        self.assertEqual(recorder.retrieve("q"), [])
        self.assertTrue(recorder.last["empty"])
        self.assertTrue(e7.floor_empty(recorder.last))
        self.assertIsNone(e7.max_sim(recorder.last))


class FloorEmulationTests(unittest.TestCase):
    def setUp(self):
        recorder = e7.ChunkRecorder(sample_hybrid())
        recorder.retrieve("q")
        self.info = recorder.last

    def test_survivor_counts_per_floor(self):
        # d1 0.72 passes every floor; d2 0.55 passes up to 0.55; d3 and d5 are keyword hits; d4 0.33 never passes (below the grid)
        self.assertEqual(self.info["n_pass"]["0.35"], 4)
        self.assertEqual(self.info["n_pass"]["0.60"], 3)
        self.assertEqual(self.info["n_pass"]["0.70"], 3)
        counts = [self.info["n_pass"][e7.floor_key(f)] for f in e7.FLOOR_GRID]
        self.assertEqual(counts, sorted(counts, reverse=True))

    def test_floor_rule_equals_dense_retrievers_credibility_rule(self):
        from utils.llama_index.retrieval import HybridRetriever
        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever.similarity_cutoff = 0.3
        for floor in (None, 0.35, 0.5, 0.6, 0.7):
            retriever.evidence_floor = floor
            for sim in (0.0, 0.29, 0.3, 0.35, 0.49, 0.5, 0.59, 0.6, 0.61, 0.75):
                for kw in (False, True):
                    real = retriever._is_credible("n", {"n": sim}, {"n"} if kw else set())
                    if floor is None:
                        continue
                    emulated = e7.survives(sim, kw, floor) and (kw or sim >= 0.3)
                    self.assertEqual(emulated, real, (floor, sim, kw))

    def test_floor_empty_when_nothing_credible(self):
        ranked = [("a-0", 0.1), ("b-0", 0.05)]
        hybrid = FakeHybrid(ranked, {"a-0": 0.45, "b-0": 0.4}, set(), [node("a-0", "a", "t", 0.45), node("b-0", "b", "t", 0.4)])
        recorder = e7.ChunkRecorder(hybrid)
        recorder.retrieve("q")
        self.assertTrue(e7.floor_empty(recorder.last, 0.60))
        self.assertTrue(e7.floor_empty(recorder.last, 0.50))
        self.assertFalse(e7.floor_empty(recorder.last, 0.40))
        self.assertFalse(e7.chunks_survive(recorder.last, 0.50))
        self.assertTrue(e7.chunks_survive(recorder.last, 0.40))

    def test_emulated_documents_skip_rejected_candidates(self):
        self.assertEqual(e7.emulate_floor(self.info, 0.70), ["d1", "d3", "d5"])  # d2 (0.55, no keyword) dropped, rank order kept
        self.assertEqual(e7.emulate_floor(self.info, 0.50), ["d1", "d2", "d3"])

    def test_deeper_survivor_decides_emptiness_not_the_chunks(self):
        ranked = [("a-0", 0.1), ("b-0", 0.05), ("c-0", 0.04), ("d-0", 0.03)]
        sims = {"a-0": 0.45, "b-0": 0.4, "c-0": 0.4, "d-0": 0.65}
        selected = [node(n, n[0], "t", sims[n]) for n in ("a-0", "b-0", "c-0")]
        recorder = e7.ChunkRecorder(FakeHybrid(ranked, sims, set(), selected))
        recorder.retrieve("q")
        self.assertFalse(e7.floor_empty(recorder.last, 0.60))  # DocMind at floor 0.60 would still retrieve d
        self.assertFalse(e7.chunks_survive(recorder.last, 0.60))  # none of the three chunks given to the model survives

    def test_max_sim_and_judged(self):
        self.assertEqual(e7.max_sim(self.info), 0.72)
        self.assertTrue(e7.has_judged(self.info, ["d2"]))
        self.assertFalse(e7.has_judged(self.info, ["d9"]))
        self.assertEqual(e7.passages(self.info), ["first chunk text", "second chunk", "third"])


class CalibrationTests(unittest.TestCase):
    def test_highest_threshold_keeps_98_percent_of_flagged(self):
        scores = [0.9 - 0.001 * i for i in range(100)]  # 0.900 ... 0.801
        flags = [True] * 100
        t = e7.highest_threshold(scores, flags)
        self.assertAlmostEqual(t, scores[97])  # 98 of 100 flagged claims at or above t
        self.assertEqual(sum(s >= t for s in scores), 98)

    def test_unflagged_claims_do_not_count(self):
        scores = [0.8, 0.7, 0.1, 0.05]
        self.assertEqual(e7.highest_threshold(scores, [True, True, False, False]), 0.7)

    def test_missing_scores_never_pass_and_no_flag_gives_none(self):
        self.assertEqual(e7.highest_threshold([0.9, None, 0.8], [True, True, True], keep=0.6), 0.8)
        self.assertIsNone(e7.highest_threshold([0.9], [False]))
        self.assertIsNone(e7.highest_threshold([None, None], [True, True]))


class EndToEndOptionTests(unittest.TestCase):
    def test_item_order_is_fixed_or_seeded_and_does_not_change_the_input(self):
        items = [{"id": str(i)} for i in range(50)]
        self.assertEqual(endtoend.item_order(items), items)
        shuffled = endtoend.item_order(items, 20261205)
        self.assertEqual(shuffled, endtoend.item_order(items, 20261205))
        self.assertNotEqual(shuffled, items)
        self.assertEqual(sorted(i["id"] for i in shuffled), sorted(i["id"] for i in items))
        self.assertEqual(items[0]["id"], "0")

    def test_answer_item_stores_the_retrieval_of_the_recorder(self):
        state = SimpleNamespace(session_state={})
        recorder = SimpleNamespace(last="stale")

        def context_chat(query, query_engine=None):
            state.session_state["last_doc_sources"] = [("d1.txt", 0.7)]
            recorder.last = {"chunks": [{"doc": "d1"}]}
            yield "Yes [1]."
        item = {"kind": "scifact", "id": "7", "query": "Is it true that x?", "relevant": ["d1"], "gold_label": None}
        record = endtoend.answer_item(state, context_chat, item, "v2", recorder)
        self.assertEqual(record["retrieval"], {"chunks": [{"doc": "d1"}]})
        self.assertNotIn("retrieval", endtoend.answer_item(state, context_chat, item, "v2"))

    def test_output_name_for_the_e7_variant(self):
        self.assertEqual(endtoend.endtoend_output_name("qwen2.5:1.5b", variant="e7"), "endtoend-qwen2.5-1.5b-e7.json")

    def test_arguments_exist(self):
        import argparse
        parser = argparse.ArgumentParser()
        endtoend.add_arguments(parser)
        args = parser.parse_args(["--chat-model", "m", "--save-chunks", "--shuffle-items", "5", "--output-variant", "e7"])
        self.assertTrue(args.save_chunks)
        self.assertEqual((args.shuffle_items, args.output_variant), (5, "e7"))


def chunk_file(index, groups):
    return {"experiment": "e7-chunks", "index": index, "groups": {
        name: {"n": len(items), "items": {qid: {"id": qid, "query": f"Is it true that {qid}?", "retrieval": {"chunks": [
            {"doc": f"d{qid}", "text": " ".join(["word"] * 200)}, {"doc": "dx", "text": "other passage"}][:n_chunks]}} for qid, n_chunks in items.items()}}
        for name, items in groups.items()}}


class ChunkSufficiencyTests(unittest.TestCase):
    def write_chunks(self, folder):
        for index, groups in (("noevidence", {"test": {"1": 2, "2": 0}}), ("full", {"test": {"1": 2}, "calib": {"9": 2}})):
            (Path(folder) / e7.CHUNK_FILES[index]).write_text(json.dumps(chunk_file(index, groups)), encoding="utf-8")

    def test_items_cover_both_indexes_and_the_calibration_group(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write_chunks(folder)
            items = e7.suff_items(folder)
            self.assertEqual(sorted({i[0] for i in items}), ["full_calib", "full_test", "noevidence_test"])
            self.assertEqual(len(items), 4)
            self.assertEqual(len(e7.suff_items(folder, ["full_calib"])), 1)
            (Path(folder) / e7.CHUNK_FILES["full"]).unlink()
            self.assertEqual(len(e7.suff_items(folder, ["noevidence_test"])), 2)  # a subset reads only the files it needs
            with self.assertRaises(SystemExit):
                e7.suff_items(folder)

    def test_scoring_uses_numbered_120_word_passages_and_resumes(self):
        prompts = []

        def fake_ask(endpoint, model, prompt, **kwargs):
            prompts.append(prompt)
            return {"message": {"content": "Yes"}, "logprobs": [{"token": "Yes", "top_logprobs": [{"token": "Yes", "logprob": -0.1}, {"token": "No", "logprob": -2.4}]}],
                    "prompt_eval_count": 321}
        with tempfile.TemporaryDirectory() as folder:
            self.write_chunks(folder)
            out = Path(folder) / "scores.jsonl"
            args = SimpleNamespace(suff_out=str(out), groups="", out=folder, limit=0, prompt_variant="p2", words=120, model="qwen2.5:7b",
                                   endpoint="http://x")
            with patch.object(sufficiency, "ask", fake_ask):
                e7.run_suff(args)
                rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), 4)
                empty = [r for r in rows if r["n_docs"] == 0]
                self.assertEqual([(r["group"], r["source"], r["p_yes"]) for r in empty], [("noevidence_test", "no_documents", None)])
                scored = [r for r in rows if r["n_docs"]]
                self.assertTrue(all(r["source"] == "logprobs" and 0.9 < r["p_yes"] < 1 for r in scored))
                self.assertEqual(len(prompts), 3)
                self.assertIn("[1] " + " ".join(["word"] * 120) + "\n\n[2] other passage", prompts[0])
                self.assertNotIn(" ".join(["word"] * 121), prompts[0])
                self.assertIn("A passage on the same topic that does not state it does not count.", prompts[0])  # prompt p2
                e7.run_suff(args)  # nothing left to do
                self.assertEqual(len(prompts), 3)
            self.assertTrue(sufficiency.done_path(out).exists())
            self.assertEqual(json.loads(sufficiency.meta_path(out).read_text(encoding="utf-8"))["prompt_variant"], "p2")

    def test_gate_models_are_the_registered_ones(self):
        self.assertEqual(e7.SUFF_GATES, {"g3": ("llama3.1:8b", "p1"), "g4": ("qwen2.5:7b", "p2")})


class EmulationReportTests(unittest.TestCase):
    def test_report_counts_agreement_with_the_live_retrieval(self):
        recorder = e7.ChunkRecorder(sample_hybrid())
        recorder.retrieve("q")
        info = recorder.last
        info["live_floor"] = {"0.60": {"empty": False, "docs": ["d1", "d3", "d5"]}, "0.50": {"empty": False, "docs": ["d1", "d2", "d3"]}}
        report = e7.emulation_report({"1": {"retrieval": info}})
        self.assertEqual(report["0.60"]["agree_empty_decision"], 1)
        self.assertEqual(report["0.60"]["docs_agree"], 1)
        info["live_floor"]["0.60"] = {"empty": True, "docs": []}
        self.assertEqual(e7.emulation_report({"1": {"retrieval": info}})["0.60"]["agree_empty_decision"], 0)


@unittest.skipUnless((DATA / "scifact" / "queries.jsonl").exists(), "SciFact data not downloaded")
class E7ItemTests(unittest.TestCase):
    def test_calibration_claims_are_the_round5_sample_of_train(self):
        claims = e7.calibration_items(100)
        train = beir.load_split(beir.ensure_beir("scifact"), "train")[0]
        self.assertEqual([c["id"] for c in claims], list(beir.sample(train, 100, 13)))
        self.assertTrue(all(c["query"].startswith("Is it true that ") and c["query"].endswith("?") for c in claims))
        self.assertTrue(all(c["relevant"] for c in claims))

    def test_test_items_are_all_300_claims_as_questions(self):
        items, qrels, corpus = e7.test_items(300)
        self.assertEqual(len(items), 300)
        self.assertEqual(len({i["id"] for i in items}), 300)
        self.assertTrue(all(i["id"] in qrels for i in items))
        self.assertGreater(len(corpus), 5000)

    def test_e10_negatives_are_train_claims_disjoint_from_test(self):
        train = e10.scifact_train_claims()
        test = beir.load_split(beir.ensure_beir("scifact"), "test")[0]
        self.assertEqual(len(train), 300)
        self.assertFalse(set(train) & set(test))
        self.assertEqual(list(train)[:100], [c["id"] for c in e7.calibration_items(100)])


# ---------------------------------------------------------------- E9

PROMPT_E9 = ("You will see numbered passages and then a query (a question or a claim).\n\nPassages:\n{passages}\n\nQuery: {query}\n\n"
             "Using only the passages, can the query be answered, or the claim be supported or refuted? Answer Yes only if a passage states "
             "the needed information; a passage on a related topic that does not state it does not count. Answer with one word: Yes or No.")


class JudgePromptTests(unittest.TestCase):
    def test_prompt_is_the_registered_text(self):
        self.assertEqual(judge_near.PROMPT, PROMPT_E9)

    @unittest.skipUnless(CLAIMS_MD.exists(), "claims.md not next to the repository")
    def test_prompt_matches_claims_md(self):
        text = CLAIMS_MD.read_text(encoding="utf-8")
        section = text[text.index("## R8 pre-registration"):]
        registered = section.split('Prompt fixed now: "', 1)[1].split('"\n', 1)[0].replace("\\n", "\n")
        self.assertEqual(judge_near.PROMPT, registered)

    def test_build_prompt_numbers_passages_and_cuts_at_300_words(self):
        prompt = judge_near.build_prompt("Is it true that x?", ["a " * 400, "short"])
        self.assertIn("[1] " + " ".join(["a"] * 300) + "\n\n[2] short", prompt)
        self.assertNotIn(" ".join(["a"] * 301), prompt)
        self.assertIn("Query: Is it true that x?", prompt)
        self.assertTrue(prompt.endswith("Answer with one word: Yes or No."))

    def test_request_body_switches_thinking_off_for_qwen3_only(self):
        body = judge_near.chat_body("qwen3:8b", "p")
        self.assertIs(body["think"], False)
        self.assertEqual((body["options"]["temperature"], body["options"]["seed"], body["stream"]), (0, 0, False))
        self.assertNotIn("think", judge_near.chat_body("gemma3:4b", "p"))
        self.assertEqual(judge_near.chat_body("gemma3:4b", "p")["messages"], [{"role": "user", "content": "p"}])

    def test_parse_reply(self):
        parse = judge_near.parse_reply
        self.assertEqual([parse(t) for t in ("Yes", "yes.", " No\n", "**No**", "\"Yes\"", "Yes, the passage states it", "NO.")],
                         ["Yes", "Yes", "No", "No", "Yes", "Yes", "No"])
        self.assertIsNone(parse(""))
        self.assertIsNone(parse("Maybe"))
        self.assertIsNone(parse("Not sure"))
        self.assertIsNone(parse("Yesterday it rained"))

    def test_parse_reply_skips_a_thinking_block(self):
        self.assertEqual(judge_near.parse_reply("<think>\nThe passages mention yes and no things.\n</think>\n\nNo"), "No")
        self.assertEqual(judge_near.parse_reply("<think></think>Yes"), "Yes")
        self.assertIsNone(judge_near.parse_reply("<think>The first passage says yes, but"))  # never closed: no answer
        self.assertIsNone(judge_near.parse_reply("<think>reasoning</think>"))

    def test_models_are_the_registered_judges(self):
        self.assertEqual(judge_near.MODELS, ("qwen3:8b", "gemma3:4b"))
        self.assertEqual((judge_near.TOP_DOCS, judge_near.WORD_BUDGET, judge_near.VALIDATION_N, judge_near.SAMPLE_SEED), (5, 300, 100, 13))


def sweep_rows(n=150):
    return {"test": {str(i): {"query": f"query {i}", "refill_hybrid_no_floor": [f"d{i}", f"e{i}", "x1", "x2", "x3", "x4", "x5"]} for i in range(n)}}


class JudgeRunTests(unittest.TestCase):
    def test_near_topic_removes_judged_documents_and_validation_keeps_them(self):
        rows = sweep_rows()
        relevant = {str(i): {f"d{i}": 1} for i in range(150)}
        near = judge_near.items_for("near_topic", rows, relevant)
        self.assertEqual(len(near), 150)
        self.assertEqual(near[3][2], ["e3", "x1", "x2", "x3", "x4"])
        self.assertEqual(near[3][3], 1)
        valid = judge_near.items_for("validation", rows, relevant)
        self.assertEqual(len(valid), 100)
        self.assertEqual(valid, judge_near.items_for("validation", rows, relevant))
        self.assertEqual([v[0] for v in valid], list(beir.sample(rows["test"], 100, 13)))
        self.assertTrue(all(v[2][0] == f"d{v[0]}" and len(v[2]) == 5 for v in valid))
        with self.assertRaises(ValueError):
            judge_near.items_for("other", rows, relevant)

    def test_run_is_resumable_and_stores_reply_and_parsed_answer(self):
        replies = iter(["No", "<think>x</think>Yes", "No", "Maybe"] * 100)
        sent = []

        def fake_query(endpoint, model, prompt, num_ctx):
            sent.append(prompt)
            return {"message": {"content": next(replies), "thinking": "abc"}, "prompt_eval_count": 4095 if len(sent) == 2 else 900, "eval_count": 2}
        rows = sweep_rows(6)
        relevant = {str(i): {f"d{i}": 1} for i in range(6)}
        corpus = {doc: f"text of {doc}" for i in range(6) for doc in (f"d{i}", f"e{i}", "x1", "x2", "x3", "x4", "x5")}
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "judge.jsonl"
            first = judge_near.run(rows, corpus, ["near_topic"], model="qwen3:8b", endpoint="http://x", out=out, relevant=relevant, limit=3, query=fake_query,
                                   log=lambda *a, **k: None)
            self.assertEqual(first, 3)
            second = judge_near.run(rows, corpus, ["near_topic"], model="qwen3:8b", endpoint="http://x", out=out, relevant=relevant, query=fake_query,
                                    log=lambda *a, **k: None)
            self.assertEqual(second, 3)
            records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len({r["id"] for r in records}), 6)
            self.assertEqual([r["answer"] for r in records][:4], ["No", "Yes", "No", None])
            self.assertEqual(records[3]["reply"], "Maybe")
            self.assertTrue(records[1]["truncated"])
            self.assertFalse(records[0]["truncated"])
            self.assertEqual(records[0]["thinking_chars"], 3)
            self.assertEqual(records[0]["group"], "near_topic")
            summary = judge_near.summarize(out)["near_topic"]
            self.assertEqual((summary["n"], summary["yes"] + summary["no"] + summary["unparsed"], summary["truncated"]), (6, 6, 1))

    def test_query_without_documents_is_not_sent(self):
        rows = {"test": {"1": {"query": "q", "refill_hybrid_no_floor": ["d1"]}}}
        calls = []
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "j.jsonl"
            judge_near.run(rows, {"d1": "t"}, ["near_topic"], model="gemma3:4b", endpoint="x", out=out, relevant={"1": {"d1": 1}},
                           query=lambda *a: calls.append(a), log=lambda *a, **k: None)
            record = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual((calls, record["n_docs"], record["answer"]), ([], 0, None))


# ---------------------------------------------------------------- E10

class E10Tests(unittest.TestCase):
    def test_embedder_labels_match_the_round5_analysis(self):
        self.assertEqual((e10.embedder_label("nomic-embed-text:latest"), e10.embedder_label("all-minilm:latest")), ("nomic", "minilm"))

    def test_pool_is_the_top_50_of_the_plain_rrf_list(self):
        dense = [(f"d{i}", 1.0 - i / 200) for i in range(100)]
        sparse = [(f"s{i}", 50.0 - i) for i in range(100)]
        full, pool = e10.pool_of(dense, sparse)
        self.assertEqual(len(full), 200)
        self.assertEqual(pool, full[:50])
        self.assertEqual(full[:2], ["d0", "s0"])  # equal RRF score: ties by id

    def test_reorder_sorts_descending_and_keeps_pool_order_on_ties(self):
        self.assertEqual(e10.reorder(["a", "b", "c", "d"], [0.1, 2.0, 0.1, 1.0]), ["b", "d", "a", "c"])

    def test_ce_work_uses_distinct_documents_of_the_listed_groups(self):
        rows = {"test": {"1": {"query": "q1", "refill_hybrid_no_floor": ["a", "b", "a"]}}, "calib": {"2": {"query": "q2", "refill_hybrid_no_floor": []}},
                "neg_quora": {"3": {"query": "q3", "refill_hybrid_no_floor": ["c"]}}, "fiqa_train": {"4": {"query": "q4", "refill_hybrid_no_floor": ["z"]}}}
        work = e10.ce_work(rows)
        self.assertEqual([(g, q, d) for g, q, _, d in work], [("test", "1", ["a", "b"]), ("calib", "2", []), ("neg_quora", "3", ["c"])])

    def test_ce_records_done_ignores_a_torn_last_line(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ce.jsonl"
            path.write_text(json.dumps({"group": "test", "qid": "1"}) + "\n" + '{"group": "te', encoding="utf-8")
            self.assertEqual(e10.ce_records_done(path), {("test", "1")})
            self.assertEqual(e10.ce_records_done(Path(folder) / "none.jsonl"), set())

    def test_limit_corpus_keeps_the_judged_documents(self):
        corpus = {f"d{i}": "t" for i in range(100)}
        small = e10.limit_corpus(corpus, {"q": {"d90": 1, "d95": 1}}, 10)
        self.assertEqual(len(small), 10)
        self.assertIn("d90", small)
        self.assertIn("d95", small)

    def test_document_text_matches_the_round5_script_input(self):
        self.assertEqual(e10.document_text({"title": " T ", "text": " body "}), "T body")
        self.assertEqual(e10.document_text({"text": "body"}), " body")
        self.assertEqual(e10.CROSS_ENCODER, "cross-encoder/ms-marco-MiniLM-L-6-v2")


# ---------------------------------------------------------------- jobs

class JobListTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(round8_jobs, "stock_module", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def all_jobs(self):
        return {queue: round8_jobs.document(queue)["jobs"] for queue in round8_jobs.QUEUES}

    def test_every_job_has_a_24_hour_timeout_and_unique_name_across_queues(self):
        jobs = self.all_jobs()
        names = [j["name"] for queue in jobs.values() for j in queue]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(j["timeout_minutes"] == 1440 for queue in jobs.values() for j in queue))

    def test_gpu_order_is_chunks_then_chat_then_sufficiency_then_judges_then_e10(self):
        names = [j["name"] for j in self.all_jobs()["gpu"]]
        self.assertEqual(names[:3], ["e7-chunks-noevidence", "e7-chunks-full", "e7-validate-round7"])
        self.assertEqual(names[3:8], [f"endtoend-{research.slug(m)}-e7" for m in round8_jobs.E7_MODELS])
        self.assertEqual(names[8:10], ["e7-sufficiency-llama3.1-8b-p1", "e7-sufficiency-qwen2.5-7b-p2"])
        self.assertEqual(len([n for n in names if n.startswith("judge-")]), 8)
        self.assertEqual(names[-1], "e10-fiqa-nomic-embed-text-latest")
        self.assertLess(max(i for i, n in enumerate(names) if n.startswith("e7-")), min(i for i, n in enumerate(names) if n.startswith("judge-")))

    def test_five_chat_models_run_the_registered_variant(self):
        chat = [j for j in self.all_jobs()["gpu"] if j["name"].startswith("endtoend-")]
        self.assertEqual([j["args"][2] for j in chat], list(round8_jobs.E7_MODELS))
        for j in chat:
            args = j["args"]
            self.assertEqual(args[args.index("--n-claims") + 1], "300")
            self.assertEqual(args[args.index("--gates") + 1], "no_floor")
            self.assertEqual(args[args.index("--query-form") + 1], "question")
            self.assertEqual(args[args.index("--shuffle-items") + 1], "20261205")
            self.assertEqual(args[args.index("--randomise-order") + 1], "20261205")
            self.assertIn("--remove-judged", args)
            self.assertIn("--save-chunks", args)
            self.assertEqual(args[args.index("--endpoint") + 1], "http://localhost:11435")
            self.assertTrue(j["output"].endswith("-e7.json"))

    def test_chunk_files_feed_the_sufficiency_jobs_and_outputs_are_distinct(self):
        gpu = self.all_jobs()["gpu"]
        outputs = [j["output"] for q in self.all_jobs().values() for j in q]
        self.assertEqual(len(outputs), len(set(outputs)))
        self.assertIn(e7_names("noevidence"), outputs)
        suff = [j for j in gpu if j["name"].startswith("e7-sufficiency")]
        self.assertEqual([(j["args"][j["args"].index("--model") + 1], j["args"][j["args"].index("--prompt-variant") + 1]) for j in suff],
                         [("llama3.1:8b", "p1"), ("qwen2.5:7b", "p2")])

    def test_cpu_queue_has_no_fiqa_index_job(self):
        jobs = self.all_jobs()
        self.assertEqual([j["name"] for j in jobs["cpu"]], ["e10-ce-gate-fiqa-nomic", "e10-ce-gate-fiqa-minilm"])
        self.assertEqual([j["name"] for j in jobs["cpu_after"]], ["e10-fiqa-all-minilm-latest"])
        self.assertTrue(all(j["args"][0] == "ce-gate" for j in jobs["cpu"]))
        self.assertEqual(jobs["cpu_after"][0]["args"][jobs["cpu_after"][0]["args"].index("--endpoint") + 1], "http://localhost:11434")

    def test_judge_jobs_read_the_nomic_sweeps(self):
        judges = [j for j in self.all_jobs()["gpu"] if j["name"].startswith("judge-")]
        fiqa = [j for j in judges if "fiqa" in j["name"]]
        self.assertTrue(all("paper/results/round7/sweep-fiqa-nomic" in j["args"][1] for j in fiqa))
        others = [j for j in judges if "fiqa" not in j["name"]]
        self.assertTrue(all("paper/results/round5/sweep-" in j["args"][1] for j in others))
        self.assertEqual({j["requires"][0] for j in judges}, set(round8_jobs.JUDGE_MODELS))

    def test_generated_files_load_in_the_overnight_driver(self):
        with tempfile.TemporaryDirectory() as folder:
            for queue, path in round8_jobs.FILES.items():
                target = Path(folder) / path.name
                target.write_text(json.dumps(round8_jobs.document(queue)), encoding="utf-8")
                jobs = overnight.load_jobs(target)
                self.assertTrue(jobs)
                for j in jobs:
                    command = overnight.command_for(j, "python")
                    self.assertEqual(command.count("--out"), 1)

    def test_stock_jobs_are_appended_when_the_module_exists(self):
        fake = SimpleNamespace(gpu_jobs=lambda: [{"name": "stock-gpu", "args": ["x"], "output": "s.json"}],
                               cpu_jobs=lambda: [{"name": "stock-sweep-scifact-all-minilm", "args": ["sweep", "--dataset", "scifact"], "output": "a.json"},
                                                 {"name": "stock-sweep-fiqa-all-minilm", "args": ["sweep", "--dataset", "fiqa"], "output": "b.json"}])
        with patch.object(round8_jobs, "stock_module", return_value=fake):
            names = [j["name"] for j in round8_jobs.gpu_jobs()]
            self.assertLess(names.index("e7-sufficiency-qwen2.5-7b-p2"), names.index("stock-gpu"))
            self.assertLess(names.index("stock-gpu"), names.index("judge-scifact-qwen3-8b"))
            self.assertIn("stock-sweep-scifact-all-minilm", [j["name"] for j in round8_jobs.cpu_jobs()])
            self.assertNotIn("stock-sweep-fiqa-all-minilm", [j["name"] for j in round8_jobs.cpu_jobs()])
            self.assertIn("stock-sweep-fiqa-all-minilm", [j["name"] for j in round8_jobs.cpu_after_jobs()])

    def test_checked_in_files_match_the_generator(self):
        for queue, path in round8_jobs.FILES.items():
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual([j["name"] for j in saved["jobs"]][:3 if queue == "gpu" else 1],
                                 [j["name"] for j in round8_jobs.document(queue)["jobs"]][:3 if queue == "gpu" else 1])


def e7_names(index):
    return e7.CHUNK_FILES[index]


if __name__ == "__main__":
    unittest.main()
