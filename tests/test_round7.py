"""Round-seven pieces: E4 shuffled wording list, E3 judged-document removal and NFCorpus items, FiQA as a main collection,
sufficiency prompt P2, job list. No network and no model calls."""
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import beir, endtoend, negatives, overnight, research, round5_jobs, round7_jobs, sufficiency

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "benchmarks"
CLAIMS = {str(i): f"Claim number {i} holds." for i in range(1, 101)}
QRELS = {str(i): {f"d{i}": 1, f"d{i + 1}": 1} for i in range(1, 101)}


def have(*names):
    return all((DATA / name / "queries.jsonl").exists() for name in names)


class WordmixTests(unittest.TestCase):
    def test_three_calls_per_claim_in_a_seeded_shuffle(self):
        calls = endtoend.wordmix_calls(CLAIMS, QRELS, {"1": "SUPPORT"}, 20261204)
        self.assertEqual(len(calls), 300)
        self.assertEqual(calls, endtoend.wordmix_calls(CLAIMS, QRELS, {"1": "SUPPORT"}, 20261204))
        self.assertNotEqual([(c["id"], c["form"], c["copy"]) for c in calls],
                            [(c["id"], c["form"], c["copy"]) for c in endtoend.wordmix_calls(CLAIMS, QRELS, None, 7)])
        self.assertEqual(sorted({(c["form"], c["copy"]) for c in calls}), [("claim", 1), ("question", 1), ("question", 2)])
        # not grouped by claim or by form: the wordings are interleaved
        self.assertNotEqual([c["id"] for c in calls[:3]], [calls[0]["id"]] * 3)
        self.assertGreater(len({c["form"] for c in calls[:10]}), 1)

    def test_each_claim_appears_as_written_and_twice_as_question(self):
        calls = endtoend.wordmix_calls(CLAIMS, QRELS, {"1": "SUPPORT"}, 1)
        mine = [c for c in calls if c["id"] == "1"]
        self.assertEqual(sorted((c["form"], c["copy"]) for c in mine), [("claim", 1), ("question", 1), ("question", 2)])
        queries = {(c["form"], c["copy"]): c["query"] for c in mine}
        self.assertEqual(queries[("claim", 1)], "Claim number 1 holds.")
        self.assertEqual(queries[("question", 1)], queries[("question", 2)])
        self.assertEqual(queries[("question", 1)], "Is it true that claim number 1 holds?")
        self.assertTrue(all(c["gold_label"] == "SUPPORT" and c["relevant"] == ["d1", "d2"] for c in mine))

    def test_run_stores_form_copy_and_verdict_per_record(self):
        answers = iter(["Yes, it is true [1].", endtoend.FALLBACK, "No."] * 2)

        state = SimpleNamespace(session_state={})

        def context_chat(query, query_engine=None):
            state.session_state["last_doc_sources"] = [("d1.txt", 0.9)]  # the app sets this while answering
            yield next(answers)

        @contextmanager
        def pipeline(args, corpus, started):
            yield state, SimpleNamespace(evidence_floor="unset"), context_chat, 1.5
        args = SimpleNamespace(wording_mix=3, chat_model="m", model="e", temperature=0.0, seed=None, sample_seed=13, out="unused")
        written = {}
        with patch.object(endtoend, "load_items", return_value=({"1": "A holds."}, {"1": {"d1": 1}}, {"d1": "t"}, {"1": "SUPPORT"}, Path("x"))), \
                patch.object(endtoend, "pipeline", pipeline), \
                patch("evaluation.research.write", lambda out, name, payload: written.update(name=name, payload=payload)):
            endtoend.run_wordmix(args)
        self.assertEqual(written["name"], "endtoend-m-wordmix.json")
        records = written["payload"]["records"]
        self.assertEqual(len(records), 3)
        for r in records:
            for key in ("form", "copy", "answer", "refused", "verdict", "gold_label", "retrieved", "retrieved_relevant", "ms"):
                self.assertIn(key, r)
            self.assertEqual(r["verdict"] is None, r["refused"])
            self.assertEqual(r["retrieved"], ["d1"])
            self.assertTrue(r["retrieved_relevant"])
        self.assertEqual(written["payload"]["floor"], None)
        self.assertEqual(written["payload"]["order_seed"], 3)
        self.assertEqual(sum(r["refused"] for r in records), 1)


class VerdictV2Tests(unittest.TestCase):
    def test_rule_v2_lives_in_evaluation_and_reads_attributions(self):
        self.assertEqual(endtoend.parse_verdict_v2("According to the text, yes, it is true that X."), "SUPPORT")
        self.assertEqual(endtoend.parse_verdict_v2("This is not true according to [2]."), "CONTRADICT")
        self.assertIsNone(endtoend.parse_verdict_v2("Source [1] reports an increase."))
        self.assertEqual(endtoend.verdict_fields("Yes.", False), {"verdict": "SUPPORT", "verdict_v1": "SUPPORT"})
        self.assertEqual(endtoend.verdict_fields("Yes.", True), {"verdict": None, "verdict_v1": None})
        self.assertEqual(endtoend.verdict_fields("According to [1], no.", False), {"verdict": "CONTRADICT", "verdict_v1": None})


class MissingEvidenceTests(unittest.TestCase):
    def test_union_of_judged_documents_is_removed_once(self):
        corpus = {f"d{i}": f"text {i}" for i in range(1, 8)}
        kept, removed = endtoend.remove_judged(corpus, QRELS, ["1", "2", "3"])
        self.assertEqual(removed, ["d1", "d2", "d3", "d4"])  # d2 and d3 are judged for two claims each
        self.assertEqual(sorted(kept), ["d5", "d6", "d7"])
        self.assertEqual(corpus["d1"], "text 1")  # the input is not changed

    def test_only_listed_claims_count_and_unknown_ids_in_corpus_are_ignored(self):
        kept, removed = endtoend.remove_judged({"d1": "a", "x": "b"}, QRELS, ["1"])
        self.assertEqual((sorted(kept), removed), (["x"], ["d1", "d2"]))

    @unittest.skipUnless(have("nfcorpus"), "NFCorpus not on disk")
    def test_nfcorpus_items_are_a_seeded_sample_of_the_neg_near_group(self):
        group, pool = negatives.near_group("nfcorpus")
        self.assertEqual(len(group), 300)
        items = endtoend.nfcorpus_near_items(100)
        self.assertEqual(len(items), 100)
        self.assertEqual([i["id"] for i in items], list(beir.sample(group, 100, 13)))
        self.assertEqual(items, endtoend.nfcorpus_near_items(100))
        self.assertTrue(set(i["id"] for i in items) <= set(group))
        self.assertEqual({i["kind"] for i in items}, {endtoend.NFCORPUS_NEAR})
        self.assertTrue(all(i["relevant"] == [] and i["query"] == group[i["id"]] for i in items))

    @unittest.skipUnless(have("nfcorpus", "scidocs"), "datasets not on disk")
    def test_group_is_the_one_build_groups_stores_for_scifact(self):
        built, _ = negatives.build_groups(["near"], "scifact", {})
        self.assertEqual(list(built["neg_near_nfcorpus"]), list(negatives.near_group("nfcorpus")[0]))

    def test_ids_match_the_saved_round5_scifact_sweep(self):
        path = ROOT / "paper" / "results" / "round5" / "sweep-scifact-nomic-embed-text-latest-round4-refill.json"
        if not path.exists() or not have("nfcorpus"):
            self.skipTest("sweep or NFCorpus not on disk")
        saved = json.loads(path.read_text(encoding="utf-8"))["rows"]["neg_near_nfcorpus"]
        self.assertEqual(list(negatives.near_group("nfcorpus")[0]), list(saved))
        self.assertTrue({i["id"] for i in endtoend.nfcorpus_near_items(100)} <= set(saved))

    def test_gate_selection_and_order(self):
        chosen = endtoend.select_gates("no_floor,floor_0.60")
        self.assertEqual([label for label, _ in chosen], ["floor_0.60", "no_floor"])  # canonical order
        self.assertEqual(endtoend.select_gates(None), list(endtoend.GATES))
        with self.assertRaises(SystemExit):
            endtoend.select_gates("floor_0.99")
        first = endtoend.gate_order(20261204, chosen)
        self.assertEqual(first, endtoend.gate_order(20261204, chosen))
        self.assertEqual(sorted(label for label, _ in first), ["floor_0.60", "no_floor"])
        self.assertEqual(endtoend.gate_order(None, chosen), chosen)
        self.assertEqual(endtoend.gate_order(5), endtoend.gate_order(5, endtoend.GATES))  # default unchanged

    def test_output_names(self):
        self.assertEqual(endtoend.endtoend_output_name("llama3:latest", variant="wordmix"), "endtoend-llama3-latest-wordmix.json")
        self.assertEqual(endtoend.endtoend_output_name("qwen2.5:7b", query_form="question", variant="noevidence"), "endtoend-qwen2.5-7b-noevidence.json")
        self.assertEqual(endtoend.endtoend_output_name("qwen2.5:7b", query_form="question"), "endtoend-qwen2.5-7b-question.json")
        self.assertEqual(endtoend.endtoend_output_name("qwen2.5:7b"), "endtoend-qwen2.5-7b.json")

    def test_summary_reports_nfcorpus_items(self):
        def record(kind, refused, none=False):
            return {"kind": kind, "refused": refused, "retrieved_none": none, "retrieved_relevant": False, "cites_relevant": False, "ms": 10}
        summary = endtoend.summarize_gate([record("scifact", False), record("nfcorpus_near", True, True), record("nfcorpus_near", False)])
        self.assertEqual(summary["refusals_nfcorpus_near"]["k"], 1)
        self.assertEqual(summary["refusals_nfcorpus_near"]["n"], 2)
        self.assertEqual(summary["model_calls_avoided_nfcorpus_near"]["k"], 1)
        self.assertNotIn("refusals_nfcorpus_near", endtoend.summarize_gate([record("scifact", False)]))

    def test_cli_flags(self):
        with patch.object(endtoend, "run") as run:
            research.main(["endtoend", "--chat-model", "m", "--remove-judged", "--near-nfcorpus", "100", "--gates", "no_floor",
                           "--wording-mix", "5", "--n-offtopic", "0"])
            args = run.call_args.args[0]
            self.assertTrue(args.remove_judged)
            self.assertEqual((args.near_nfcorpus, args.gates, args.wording_mix, args.n_offtopic), (100, "no_floor", 5, 0))
            research.main(["endtoend", "--chat-model", "m"])
            args = run.call_args.args[0]
            self.assertEqual((args.remove_judged, args.near_nfcorpus, args.gates, args.wording_mix), (False, 0, None, None))


class FiqaCollectionTests(unittest.TestCase):
    def test_calibration_split_is_dev_for_fiqa_test(self):
        self.assertEqual(research.calibration_split("fiqa", "test"), "dev")
        self.assertEqual(research.calibration_split("fiqa", "dev"), "train")
        self.assertEqual(research.calibration_split("scidocs", "test"), None)  # unchanged

    def test_cli_accepts_fiqa_and_negatives_flags(self):
        with patch.object(research, "sweep") as sweep:
            research.main(["sweep", "--dataset", "fiqa", "--round4-scores", "--refill", "--negatives", "quora,squad"])
            args = sweep.call_args.args[0]
            self.assertEqual((args.dataset, args.split, args.negatives, args.calib), ("fiqa", "test", "quora,squad", 100))
            research.main(["sweep", "--dataset", "fiqa", "--plain", "--skip-rerank"])
            self.assertTrue(sweep.call_args.args[0].skip_rerank)

    def test_only_quora_and_squad_apply_to_fiqa(self):
        self.assertIn("fiqa", negatives.NEGATIVE_DATASETS)
        self.assertEqual(negatives.group_names(["quora", "squad"], "fiqa"), ["neg_quora", "neg_squad"])
        with self.assertRaises(ValueError):
            negatives.build_groups(["near"], "fiqa", {})
        with self.assertRaises(ValueError):
            negatives.build_groups(["fiqa_train"], "fiqa", {})
        # the scientific collections keep every kind, group names unchanged
        self.assertEqual(negatives.group_names(list(negatives.KINDS), "scifact"),
                         ["neg_quora", "neg_squad", "neg_near_nfcorpus", "neg_near_scidocs", "fiqa_train"])

    @unittest.skipUnless(have("fiqa", "scifact"), "FiQA / SciFact not on disk")
    def test_offtopic_group_is_scifact_claims_for_fiqa_and_fiqa_questions_elsewhere(self):
        queries, source = negatives.offtopic_group("fiqa")
        claims = beir.load_split(beir.ensure_beir("scifact"), "test")[0]
        self.assertEqual(set(queries), set(claims))
        self.assertEqual(len(queries), 300)
        self.assertEqual(queries, beir.sample(claims, 300, 13))
        self.assertIn("scifact", source)
        fiqa_queries, fiqa_source = negatives.offtopic_group("scifact")
        self.assertEqual(fiqa_queries, beir.sample(beir.load_split(beir.ensure_beir("fiqa"), "test")[0], 300))  # the old behaviour
        self.assertEqual(negatives.offtopic_group("nfcorpus")[0], fiqa_queries)
        self.assertIn("fiqa", fiqa_source)

    @unittest.skipUnless(have("fiqa"), "FiQA not on disk")
    def test_fiqa_test_split_and_dev_calibration_sample(self):
        folder = beir.ensure_beir("fiqa")
        test, qrels = beir.load_split(folder, "test")
        self.assertEqual((len(test), len(qrels)), (648, 648))
        dev = beir.load_split(folder, research.calibration_split("fiqa", "test"))[0]
        calib = beir.sample(dev, 100)
        self.assertEqual(len(calib), 100)
        self.assertFalse(set(calib) & set(test))


class PromptTwoTests(unittest.TestCase):
    P2 = ("You will see numbered passages and then a query, which is a question or a claim.\n\nPassages:\n{passages}\n\n"
          "Query: {query}\n\nDo the passages state the answer to the question, or state evidence that supports or refutes the claim? "
          "A passage on the same topic that does not state it does not count. Answer with one word: Yes or No.")

    def test_p2_text_is_the_pre_registered_one(self):
        self.assertEqual(sufficiency.PROMPT_P2, self.P2)
        self.assertEqual(sufficiency.PROMPTS, {"p1": sufficiency.PROMPT, "p2": self.P2})

    def test_p1_prompt_is_unchanged(self):
        self.assertTrue(sufficiency.PROMPT.startswith("Below are some passages and a question or claim.\n"))
        self.assertTrue(sufficiency.build_prompt("Q?", ["a b"]).endswith("Answer with one word: Yes or No."))
        self.assertEqual(sufficiency.build_prompt("Q?", ["a b"]), sufficiency.build_prompt("Q?", ["a b"], prompt=sufficiency.PROMPT))
        self.assertIn("Question or claim: Q?", sufficiency.build_prompt("Q?", ["a b"]))

    def test_p2_prompt_is_built_with_the_same_passages_and_budget(self):
        text = sufficiency.build_prompt("  Is it true?  ", ["w " * 200, "short"], budget=120, prompt=sufficiency.PROMPT_P2)
        self.assertEqual(text, self.P2.format(passages="[1] " + " ".join(["w"] * 120) + "\n\n[2] short", query="Is it true?"))

    def test_run_passes_the_chosen_prompt_to_the_model(self):
        rows = {"test": {"q1": {"query": "Does X work?", "cfg": ["d1"]}}}
        seen = []

        def fake(endpoint, model, prompt):
            seen.append(prompt)
            return {"message": {"content": "Yes"}, "logprobs": [], "prompt_eval_count": 1}
        with tempfile.TemporaryDirectory() as folder:
            for variant in ("p1", "p2"):
                sufficiency.run(rows, {"d1": "doc text"}, ["test"], config="cfg", model="m", endpoint="e",
                                out=Path(folder) / f"{variant}.jsonl", query=fake, log=lambda *a, **k: None,
                                prompt=sufficiency.PROMPTS[variant])
        self.assertTrue(seen[0].startswith("Below are some passages"))
        self.assertTrue(seen[1].startswith("You will see numbered passages"))

    def test_cli_default_is_p1_and_fiqa_is_a_dataset(self):
        from evaluation.sufficiency import main
        with tempfile.TemporaryDirectory() as folder:
            sweep = Path(folder) / "s.json"
            sweep.write_text(json.dumps({"dataset": "fiqa", "split": "test", "rows": {"test": {"q": {"query": "x", "cfg": []}}}}),
                             encoding="utf-8")
            with patch("evaluation.sufficiency.beir.ensure_beir", return_value=Path(folder)), \
                    patch("evaluation.sufficiency.beir.load_corpus", return_value={}), \
                    patch("evaluation.sufficiency.beir.load_split", return_value=({}, {})):
                for variant, expected in ((None, "p1"), ("p2", "p2")):
                    out = Path(folder) / f"o-{expected}.jsonl"
                    main(["--sweep", str(sweep), "--dataset", "fiqa", "--config", "cfg", "--groups", "test", "--out", str(out),
                          *(["--prompt-variant", variant] if variant else [])])
                    meta = json.loads(Path(str(out) + ".meta.json").read_text(encoding="utf-8"))
                    self.assertEqual(meta["prompt_variant"], expected)
                    self.assertEqual(meta["prompt"], sufficiency.PROMPTS[expected])


class RoundSevenJobTests(unittest.TestCase):
    def document(self, queue):
        return json.loads(round7_jobs.FILES[queue].read_text(encoding="utf-8"))

    def test_files_match_the_generator_and_load(self):
        for queue in ("gpu", "cpu"):
            self.assertEqual(self.document(queue), round7_jobs.document(queue))
            overnight.load_jobs(round7_jobs.FILES[queue])
        self.assertEqual(self.document("gpu")["out"], "paper/results/round7")
        self.assertEqual(self.document("gpu")["endpoint"], "http://localhost:11435")
        self.assertEqual(self.document("cpu")["endpoint"], "http://localhost:11434")
        self.assertIn("overnight --jobs evaluation/round7_jobs_gpu.json", self.document("gpu")["_comment"])
        self.assertIn("--endpoint http://localhost:11434", self.document("cpu")["_comment"])

    def test_gpu_order_and_names(self):
        jobs = overnight.load_jobs(round7_jobs.FILES["gpu"])
        self.assertEqual([j["name"] for j in jobs], [
            "endtoend-llama3-latest-wordmix", "endtoend-qwen2.5-7b-wordmix", "endtoend-llama3.2-3b-wordmix",
            "endtoend-llama3-latest-noevidence", "endtoend-qwen2.5-7b-noevidence", "endtoend-llama3.2-3b-noevidence",
            "sweep-fiqa-nomic-negatives", "sweep-fiqa-nomic-plain", "sufficiency-fiqa-qwen2.5-7b",
            "sufficiency-scifact-qwen2.5-7b-p2", "sufficiency-nfcorpus-qwen2.5-7b-p2", "sufficiency-scidocs-qwen2.5-7b-p2"])
        self.assertEqual(len({j["output"] for j in jobs}), len(jobs))
        self.assertEqual(overnight.load_jobs(round7_jobs.FILES["cpu"])[0]["name"], "sweep-fiqa-all-minilm-negatives")
        self.assertEqual([j["name"] for j in overnight.load_jobs(round7_jobs.FILES["cpu"])],
                         ["sweep-fiqa-all-minilm-negatives", "sweep-fiqa-all-minilm-plain"])

    def test_endtoend_jobs(self):
        jobs = overnight.load_jobs(round7_jobs.FILES["gpu"])
        for job in jobs[:6]:
            args = job["args"]
            self.assertEqual(args[0], "endtoend")
            self.assertEqual(args[args.index("--endpoint") + 1], "http://localhost:11435")
        mix, evidence = jobs[:3], jobs[3:6]
        self.assertEqual([j["output"] for j in mix], ["endtoend-llama3-latest-wordmix.json", "endtoend-qwen2.5-7b-wordmix.json",
                                                      "endtoend-llama3.2-3b-wordmix.json"])
        for job in mix:
            self.assertEqual(job["args"][job["args"].index("--wording-mix") + 1], "20261204")
            self.assertNotIn("--gates", job["args"])
        for job in evidence:
            a = job["args"]
            self.assertIn("--remove-judged", a)
            self.assertEqual(a[a.index("--near-nfcorpus") + 1], "100")
            self.assertEqual(a[a.index("--gates") + 1], "no_floor,floor_0.60")
            self.assertEqual(a[a.index("--randomise-order") + 1], "20261204")
            self.assertEqual(a[a.index("--query-form") + 1], "question")
            self.assertEqual(a[a.index("--n-offtopic") + 1], "0")
            self.assertTrue(job["output"].endswith("-noevidence.json"))

    def test_fiqa_jobs(self):
        jobs = {j["name"]: j for j in overnight.load_jobs(round7_jobs.FILES["gpu"])}
        sweep = jobs["sweep-fiqa-nomic-negatives"]
        self.assertEqual(sweep["args"], ["sweep", "--dataset", "fiqa", "--model", "nomic-embed-text:latest", "--endpoint",
                                         "http://localhost:11435", "--negatives", "quora,squad", "--round4-scores", "--refill"])
        self.assertEqual(sweep["output"], "sweep-fiqa-nomic-embed-text-latest-round4-refill.json")
        plain = jobs["sweep-fiqa-nomic-plain"]
        self.assertIn("--plain", plain["args"])
        self.assertIn("--skip-rerank", plain["args"])
        self.assertEqual(plain["output"], "sweep-fiqa-nomic-embed-text-latest-plain-round4-refill.json")
        suff = jobs["sufficiency-fiqa-qwen2.5-7b"]["args"]
        self.assertEqual(suff[suff.index("--sweep") + 1], "{out}/" + sweep["output"])  # reads the round-7 sweep
        self.assertEqual(suff[suff.index("--groups") + 1], "test,calib,offtopic,neg_quora,neg_squad,near_topic")
        self.assertEqual(suff[suff.index("--model") + 1], "qwen2.5:7b")
        self.assertNotIn("--prompt-variant", suff)
        self.assertEqual(jobs["sufficiency-fiqa-qwen2.5-7b"]["output"], "sufficiency-fiqa-qwen2.5-7b.done.json")
        cpu = {j["name"]: j for j in overnight.load_jobs(round7_jobs.FILES["cpu"])}
        for job in cpu.values():
            self.assertEqual(job["args"][job["args"].index("--endpoint") + 1], "http://localhost:11434")
            self.assertEqual(job["args"][job["args"].index("--model") + 1], "all-minilm:latest")
        self.assertEqual(cpu["sweep-fiqa-all-minilm-negatives"]["output"], "sweep-fiqa-all-minilm-latest-round4-refill.json")
        self.assertIn("--negatives", cpu["sweep-fiqa-all-minilm-negatives"]["args"])
        self.assertIn("--skip-rerank", cpu["sweep-fiqa-all-minilm-plain"]["args"])

    def test_e6_jobs_read_round5_sweeps_and_use_p2(self):
        jobs = overnight.load_jobs(round7_jobs.FILES["gpu"])[-3:]
        sweeps = {j["output"] for j in overnight.load_jobs(round5_jobs.FILES["gpu"])}
        round5 = {j["name"].split("-")[1]: j for j in overnight.load_jobs(round5_jobs.FILES["suff"])}
        for job in jobs:
            a = job["args"]
            dataset = a[a.index("--dataset") + 1]
            self.assertTrue(a[a.index("--sweep") + 1].startswith("paper/results/round5/"))
            self.assertIn(a[a.index("--sweep") + 1].removeprefix("paper/results/round5/"), sweeps)
            self.assertEqual(a[a.index("--prompt-variant") + 1], "p2")
            self.assertEqual(a[a.index("--out") + 1], f"{{out}}/sufficiency-{dataset}-qwen2.5-7b-p2.jsonl")
            self.assertEqual(job["output"], f"sufficiency-{dataset}-qwen2.5-7b-p2.done.json")
            old = round5[dataset]["args"]  # identical to the round-5 prompt-1 job except sweep folder, prompt and output name
            for flag in ("--config", "--groups", "--dataset", "--endpoint", "--model"):
                self.assertEqual(a[a.index(flag) + 1], old[old.index(flag) + 1])

    def test_every_job_has_a_timeout(self):
        for queue in ("gpu", "cpu"):
            for job in overnight.load_jobs(round7_jobs.FILES[queue]):
                self.assertGreater(job.get("timeout_minutes", 0), 0, job["name"])


if __name__ == "__main__":
    unittest.main()
