"""Round-five experiment pieces: negative query groups, sufficiency check, condition shuffling, job lists."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evaluation import beir, endtoend, negatives, overnight, research, round5_jobs, sufficiency


def write_split(root, name, queries, splits):
    """A tiny BEIR-shaped folder: ``queries`` {id: text}, ``splits`` {split: [query ids]}."""
    folder = Path(root) / name
    (folder / "qrels").mkdir(parents=True)
    (folder / "queries.jsonl").write_text(
        "".join(json.dumps({"_id": qid, "text": text, "metadata": {}}) + "\n" for qid, text in queries.items()),
        encoding="utf-8")
    (folder / "corpus.jsonl").write_text(
        "".join(json.dumps({"_id": f"d{i}", "title": f"T{i}", "text": f"text {i} " * 5}) + "\n" for i in range(12)),
        encoding="utf-8")
    for split, ids in splits.items():
        (folder / "qrels" / f"{split}.tsv").write_text(
            "query-id\tcorpus-id\tscore\n" + "".join(f"{qid}\td1\t1\n" for qid in ids), encoding="utf-8")
    return folder


class FakeData:
    """Temporary benchmark folder with every source the negative groups read."""

    def __enter__(self):
        self.directory = tempfile.TemporaryDirectory()
        root = self.directory.name
        fiqa = {f"f{i}": f"fiqa question number {i}" for i in range(40)}
        fiqa["f_dup"] = "FiQA   question number 3!"          # train query repeating a test text
        write_split(root, "fiqa", fiqa, {"test": [f"f{i}" for i in range(20)] + [],
                                         "train": [f"f{i}" for i in range(15, 40)] + ["f_dup"]})
        write_split(root, "quora", {f"q{i}": f"quora question {i % 30}" for i in range(50)}, {"test": [f"q{i}" for i in range(50)]})
        for name in ("scifact", "nfcorpus", "scidocs"):
            write_split(root, name, {f"{name}{i}": f"{name} query {i}" for i in range(30)},
                        {"test": [f"{name}{i}" for i in range(30)], "train": [f"{name}{i}" for i in range(10)]})
        self.root = root
        questions = [{"id": f"s{i}", "question": f"squad question {i % 25}"} for i in range(40)]
        self.patches = [patch.object(negatives.squad, "ensure_squad", return_value="unused"),
                        patch.object(negatives.squad, "load_squad", return_value=({}, questions))]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()
        self.directory.cleanup()


class NegativeGroupTests(unittest.TestCase):
    def test_kinds_and_group_names(self):
        self.assertEqual(negatives.parse_kinds("quora, squad,quora"), ["quora", "squad"])
        self.assertEqual(negatives.parse_kinds("all"), list(negatives.KINDS))
        self.assertEqual(negatives.parse_kinds(""), [])
        with self.assertRaises(ValueError):
            negatives.parse_kinds("quora,wiki")
        self.assertEqual(negatives.group_names(list(negatives.KINDS), "scifact"),
                         ["neg_quora", "neg_squad", "neg_near_nfcorpus", "neg_near_scidocs", "fiqa_train"])

    def test_dedupe_is_by_normalized_text_and_stable(self):
        kept = negatives.dedupe({"b": "What is  X?", "a": "what is x", "c": "other"})
        self.assertEqual(kept, {"a": "what is x", "c": "other"})

    def test_groups_are_seeded_capped_and_deduplicated(self):
        with FakeData() as data:
            offtopic = beir.sample(beir.load_split(Path(data.root) / "fiqa", "test")[0], 10)
            first, info = negatives.build_groups(list(negatives.KINDS), "nfcorpus", offtopic, n=12, data_dir=data.root)
            again, _ = negatives.build_groups(list(negatives.KINDS), "nfcorpus", offtopic, n=12, data_dir=data.root)
            self.assertEqual(first, again)
            self.assertEqual(set(first), {"neg_quora", "neg_squad", "neg_near_scifact", "neg_near_scidocs", "fiqa_train"})
            self.assertTrue(all(len(queries) == 12 for queries in first.values()))
            for name in ("neg_quora", "neg_squad"):  # sources hold only 30 and 25 distinct texts
                texts = [negatives.normalize(t) for t in first[name].values()]
                self.assertEqual(len(texts), len(set(texts)))
            self.assertEqual(info["seed"], 13)
            self.assertEqual(info["groups"]["neg_quora"], {"source": "BEIR quora test queries", "pool": 30, "n": 12})
            self.assertTrue(info["groups"]["fiqa_train"]["training_only"])

    def test_fiqa_train_is_disjoint_from_the_test_sample_and_split(self):
        with FakeData() as data:
            test = beir.load_split(Path(data.root) / "fiqa", "test")[0]
            offtopic = beir.sample(test, 10)
            train, _ = negatives.fiqa_train_sample(offtopic, 10, data_dir=data.root)
            self.assertEqual(len(train), 10)
            self.assertFalse(set(train) & set(test))
            self.assertFalse(set(train) & set(offtopic))
            blocked = {negatives.normalize(t) for t in test.values()}
            self.assertFalse(blocked & {negatives.normalize(t) for t in train.values()})
            self.assertNotIn("f_dup", train)

    def test_near_negatives_need_a_known_collection(self):
        with FakeData() as data, self.assertRaises(ValueError):
            negatives.build_groups(["near"], "labelled", {}, data_dir=data.root)

    def test_rejection_summary(self):
        rows = {"neg_a": {"1": {"cfg": []}, "2": {"cfg": ["d"]}, "3": {"cfg": []}, "4": {"cfg": []}}}
        summary = negatives.rejection_summary(rows, ["cfg"], ["neg_a", "missing"])
        self.assertEqual(summary["neg_a"]["n"], 4)
        self.assertEqual(summary["neg_a"]["cfg"]["rejection"], 0.75)
        self.assertNotIn("missing", summary)

    def test_sweep_stores_extra_groups_and_the_seeds(self):
        """The real ``sweep`` with fake indexing: groups reach the rows, the summary and the output JSON."""
        captured = {}

        def fake_run_queries(index, query_sets, qrels, k, refill):
            return {kind: {qid: {"query": text, "scores": {"max_dense_similarity": 0.5, "keyword_evidence": False},
                                 "vector_only": ["d1"], "bm25_only": ["d1"],
                                 "hybrid_no_floor": [] if kind.startswith("neg") else ["d1"],
                                 "floor_0.50": [] if kind != "test" else ["d1"]}
                           for qid, text in queries.items()} for kind, queries in query_sets.items()}

        @contextlib.contextmanager
        def fake_state(*_args, **_kwargs):
            yield SimpleNamespace(session_state={"embedding_model": object()})

        with FakeData() as data:
            args = research_args(negatives="quora,near,fiqa_train", out="unused")
            with patch.object(research, "live_state", fake_state), \
                    patch.object(research.beir, "ensure_beir", lambda name, *a: Path(data.root) / name), \
                    patch("evaluation.round4.run_queries", fake_run_queries), \
                    patch("evaluation.round4.limit_embedding_threads"), \
                    patch.object(research, "cache_query_embeddings"), \
                    patch("utils.llama_index.create_index", return_value=object()), \
                    patch.object(research, "write", lambda out, name, payload: captured.update(name=name, payload=payload)):
                with contextlib.redirect_stdout(io.StringIO()):
                    research.sweep(args)
        payload = captured["payload"]
        groups = {"test", "offtopic", "calib", "neg_quora", "neg_near_nfcorpus", "neg_near_scidocs", "fiqa_train"}
        self.assertEqual(set(payload["rows"]), groups)
        self.assertEqual(payload["offtopic_seed"], 13)
        self.assertEqual(payload["negatives"]["seed"], 13)
        self.assertEqual(payload["negatives"]["groups"]["neg_quora"]["n"], len(payload["rows"]["neg_quora"]))
        self.assertEqual(payload["summary"]["negative_rejection"]["neg_quora"]["hybrid_no_floor"]["rejection"], 1.0)
        self.assertEqual(captured["name"], "sweep-scifact-nomic-embed-text-latest-round4-refill.json")
        self.assertFalse(set(payload["rows"]["fiqa_train"]) & set(payload["rows"]["offtopic"]))


def research_args(**overrides):
    values = dict(dataset="scifact", split="test", model="nomic-embed-text:latest", endpoint="http://x", plain=False,
                  skip_rerank=False, keyword_min_terms=1, nomic_prefixes=False, offtopic=10, calib=5, max_queries=0,
                  round4_scores=True, refill=True, negatives="", negatives_n=300, out="unused")
    values.update(overrides)
    return SimpleNamespace(**values)


class SufficiencyTests(unittest.TestCase):
    def test_prompt_truncates_documents_and_is_neutral(self):
        long_text = " ".join(f"w{i}" for i in range(300))
        prompt = sufficiency.build_prompt("Is it true?", [long_text, "short doc"], budget=120)
        self.assertIn("w119", prompt)
        self.assertNotIn("w120", prompt)
        self.assertIn("[2] short doc", prompt)
        self.assertIn("Question or claim: Is it true?", prompt)
        self.assertEqual(sufficiency.truncate_words("a  b\nc", 2), "a b")

    def test_p_yes_is_normalised_over_yes_and_no_variants(self):
        entry = {"token": "Yes", "top_logprobs": [
            {"token": "Yes", "logprob": -0.1}, {"token": " yes", "logprob": -3.0}, {"token": "No", "logprob": -2.0},
            {"token": "no", "logprob": -4.0}, {"token": "Maybe", "logprob": -1.0}]}
        import math
        yes, no = math.exp(-0.1) + math.exp(-3.0), math.exp(-2.0) + math.exp(-4.0)
        self.assertAlmostEqual(sufficiency.p_yes_from_logprobs(entry), yes / (yes + no))
        self.assertIsNone(sufficiency.p_yes_from_logprobs({"top_logprobs": [{"token": "Maybe", "logprob": -1}]}))
        self.assertIsNone(sufficiency.p_yes_from_logprobs(None))

    def test_parse_response_uses_logprobs_then_falls_back_to_text(self):
        with_probs = {"message": {"content": "Yes"}, "logprobs": [{"token": "Yes", "top_logprobs": [
            {"token": "Yes", "logprob": -0.01}, {"token": "No", "logprob": -4.6}]}]}
        score, source, token = sufficiency.parse_response(with_probs)
        self.assertEqual((source, token), ("logprobs", "Yes"))
        self.assertGreater(score, 0.98)
        self.assertEqual(sufficiency.parse_response({"message": {"content": "No."}})[:2], (0.0, "text"))
        self.assertEqual(sufficiency.parse_response({"message": {"content": " Yes, because"}})[:2], (1.0, "text"))
        self.assertEqual(sufficiency.parse_response({"message": {"content": "Hmm"}})[:2], (None, "none"))

    def test_near_topic_removes_relevant_documents_and_records_the_count(self):
        rows = {"test": {"q1": {"query": "c1", "cfg": ["a", "b", "c", "d", "e", "f", "g"]},
                         "q2": {"query": "c2", "cfg": ["a", "b"]}}}
        self.assertEqual(sufficiency.group_items(rows, "test", "cfg", count=5)[0],
                         ("q1", "c1", ["a", "b", "c", "d", "e"], 0))
        near = sufficiency.group_items(rows, sufficiency.NEAR_TOPIC, "cfg", {"q1": {"a": 1, "c": 1}, "q2": {"a": 1, "b": 1}}, 5)
        self.assertEqual(near[0], ("q1", "c1", ["b", "d", "e", "f", "g"], 2))
        self.assertEqual(near[1], ("q2", "c2", [], 2))  # fewer than five remain: use what is left

    def test_run_is_resumable_and_skips_queries_without_documents(self):
        rows = {"test": {"q1": {"query": "one", "cfg": ["d1", "d2"]}, "q2": {"query": "two", "cfg": ["d1"]}},
                "offtopic": {"o1": {"query": "off", "cfg": []}}}
        corpus = {"d1": "alpha", "d2": "beta"}
        calls = []

        def fake(endpoint, model, prompt):
            calls.append(prompt)
            return {"message": {"content": "Yes"}, "prompt_eval_count": 7,
                    "logprobs": [{"token": "Yes", "top_logprobs": [{"token": "Yes", "logprob": 0.0}]}]}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "s.jsonl"
            kwargs = dict(config="cfg", model="m", endpoint="e", out=out, query=fake, log=lambda *a, **k: None)
            self.assertEqual(sufficiency.run(rows, corpus, ["test", "offtopic"], limit=1, **kwargs), 2)
            self.assertEqual(sufficiency.run(rows, corpus, ["test", "offtopic"], **kwargs), 1)  # only q2 left
            with out.open("a", encoding="utf-8") as handle:
                handle.write('{"group": "test", "id": "tor')  # an interrupted write
            self.assertEqual(sufficiency.run(rows, corpus, ["test", "offtopic"], **kwargs), 0)
            records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.startswith('{"group": "test", "id": "q') or line.startswith('{"group": "off')]
            by_key = {(r["group"], r["id"]): r for r in records}
            self.assertEqual(set(by_key), {("test", "q1"), ("test", "q2"), ("offtopic", "o1")})
            self.assertEqual(by_key[("test", "q1")]["p_yes"], 1.0)
            self.assertEqual(by_key[("test", "q1")]["n_docs"], 2)
            self.assertEqual(by_key[("offtopic", "o1")]["source"], "no_documents")
            self.assertIsNone(by_key[("offtopic", "o1")]["p_yes"])
        self.assertEqual(len(calls), 2)  # the document-less query made no model call


class ConditionOrderTests(unittest.TestCase):
    def test_default_order_is_unchanged_and_seeded_order_is_a_reproducible_permutation(self):
        self.assertEqual(endtoend.gate_order(None), list(endtoend.GATES))
        shuffled = endtoend.gate_order(20261202)
        self.assertEqual(shuffled, endtoend.gate_order(20261202))
        self.assertEqual(sorted(shuffled), sorted(endtoend.GATES))
        self.assertTrue(any(endtoend.gate_order(seed) != list(endtoend.GATES) for seed in range(10)))

    def test_cli_accepts_the_option_and_the_output_name_is_unchanged(self):
        with patch.object(endtoend, "run") as run:
            research.main(["endtoend", "--chat-model", "llama3.2:3b", "--randomise-order", "5"])
        self.assertEqual(run.call_args.args[0].randomise_order, 5)
        self.assertEqual(endtoend.endtoend_output_name("llama3.2:3b"), "endtoend-llama3.2-3b.json")


class RoundFiveJobTests(unittest.TestCase):
    def test_job_files_match_the_generator(self):
        for queue, path in round5_jobs.FILES.items():
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), round5_jobs.document(queue), queue)

    def test_job_lists_are_valid_and_complete(self):
        gpu = overnight.load_jobs(round5_jobs.FILES["gpu"])
        cpu = overnight.load_jobs(round5_jobs.FILES["cpu"])
        names = {job["name"] for job in gpu}
        self.assertEqual(len(gpu), 16)
        self.assertEqual(len(overnight.load_jobs(round5_jobs.FILES["suff"])), 3)
        self.assertEqual(len(cpu), 3)
        for model in round5_jobs.SINGLE_RUN_MODELS:
            for repeat in (1, 2):
                self.assertIn(f"answers-{research.slug(model)}-full-r{repeat}", names)
        answers = [job for job in gpu if job["args"][0] == "answers"]
        self.assertTrue(all("--skip-injection" in job["args"] and round5_jobs.GPU in job["args"] for job in answers))
        sweeps = [job for job in gpu + cpu if job["args"][0] == "sweep"]
        self.assertTrue(all("--round4-scores" in job["args"] and "--refill" in job["args"] for job in sweeps))
        self.assertTrue(all(job["args"][job["args"].index("--endpoint") + 1] == round5_jobs.CPU for job in cpu))
        outputs = [job["output"] for job in gpu + cpu]
        self.assertEqual(len(outputs), len(set(outputs)))

    def test_sufficiency_follows_its_sweep_and_commands_are_well_formed(self):
        gpu = overnight.load_jobs(round5_jobs.FILES["gpu"])
        suff = overnight.load_jobs(round5_jobs.FILES["suff"])
        sweep_outputs = {job["output"] for job in gpu}
        for job in suff:
            if job.get("module") == "evaluation.sufficiency":
                sweep_file = job["args"][1].removeprefix("{out}/")
                self.assertIn(sweep_file, sweep_outputs)
                command = overnight.command_for(job, python="py")
                self.assertEqual(command[:3], ["py", "-m", "evaluation.sufficiency"])
                self.assertEqual(command.count("--out"), 1)
        sweep = next(job for job in gpu if job["args"][0] == "sweep")
        self.assertEqual(overnight.command_for(sweep, python="py")[-2:], ["--out", "{out}"])

    def test_order_is_seeded(self):
        self.assertEqual([j["name"] for j in round5_jobs.gpu_jobs(7)], [j["name"] for j in round5_jobs.gpu_jobs(7)])
        self.assertNotEqual([j["name"] for j in round5_jobs.gpu_jobs(7)], [j["name"] for j in round5_jobs.gpu_jobs(8)])
        self.assertEqual(round5_jobs.document("gpu")["seed"], round5_jobs.SEED)


if __name__ == "__main__":
    unittest.main()
