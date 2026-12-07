"""Tests for the round-eight stock LlamaIndex second system (pure functions only: no Ollama, no downloads)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation import endtoend, overnight, round8_stock_jobs, stock


def row(top1, docs=()):
    return {"query": "q", "top1": top1, "docs": [[d, s] for d, s in docs]}


class LibraryDefaultsTests(unittest.TestCase):
    def test_preregistered_defaults_hold_in_the_installed_library(self):
        found = stock.verify_defaults()
        self.assertEqual((found["chunk_size"], found["chunk_overlap"]), (1024, 200))
        self.assertEqual(found["similarity_top_k"], 2)
        self.assertEqual(found["response_mode"], "compact")
        self.assertTrue(found["llama_index_core"].startswith("0.14"))
        self.assertEqual(found["empty_response"], "Empty Response")

    def test_default_qa_prompt_is_recorded(self):
        found = stock.library_defaults()
        self.assertTrue(found["text_qa_template_plain"].startswith("Context information is below."))
        self.assertIn("Given the context information and not prior knowledge, answer the query.", found["text_qa_template_plain"])
        roles = [m["role"] for m in found["text_qa_template_chat"]]
        self.assertEqual(roles, ["system", "user"])
        self.assertIn("{context_str}", found["text_qa_template_chat"][1]["text"])

    def test_a_changed_default_is_refused(self):
        with self.assertRaises(SystemExit):
            stock.verify_defaults({**stock.library_defaults(), "chunk_size": 512})

    def test_default_retriever_is_top_two(self):
        from llama_index.core import VectorStoreIndex
        from llama_index.core.embeddings import MockEmbedding
        from llama_index.core.schema import TextNode
        index = VectorStoreIndex(nodes=[TextNode(text="a", embedding=[1.0, 0.0])], embed_model=MockEmbedding(embed_dim=2))
        self.assertEqual(index.as_retriever()._similarity_top_k, 2)

    def test_stock_query_engine_default_mode_and_empty_path(self):
        from llama_index.core import VectorStoreIndex
        from llama_index.core.embeddings import MockEmbedding
        from llama_index.core.llms import MockLLM
        from llama_index.core.schema import TextNode
        embed = MockEmbedding(embed_dim=2)
        nodes = [TextNode(text="a", embedding=[1.0, 0.0]), TextNode(text="b", embedding=[0.6, 0.8]), TextNode(text="c", embedding=[0.0, 1.0])]
        index = VectorStoreIndex(nodes=nodes, embed_model=embed)
        recorder = stock.recording_retriever(index.as_retriever())
        engine = stock.build_engine(recorder, MockLLM())
        self.assertEqual(type(engine._response_synthesizer).__name__, "CompactAndRefine")
        result = stock.ask(engine, recorder, "question")
        self.assertEqual(len(result["retrieved"]), 2)
        self.assertEqual(len(result["used"]), 2)
        self.assertFalse(result["empty_path"])
        given = stock.ask(engine, recorder, "question", [1.0, 0.0])  # a precomputed query vector is used as given
        self.assertEqual([n["node_id"] for n in given["retrieved"]][0], nodes[0].node_id)
        self.assertAlmostEqual(given["retrieved"][0]["score"], 1.0)
        # a cutoff above every similarity empties the answer path: no model call, the library's "Empty Response"
        cut = stock.build_engine(recorder, MockLLM(), 1.5)
        empty = stock.ask(cut, recorder, "question")
        self.assertTrue(empty["empty_path"])
        self.assertEqual(empty["answer"], "Empty Response")
        self.assertEqual(len(empty["retrieved"]), 2)  # what was retrieved before the cutoff is still recorded


class ChunkingTests(unittest.TestCase):
    def test_short_documents_are_one_chunk_with_stable_ids(self):
        nodes = stock.chunk_corpus({"d1": "Title\n\nShort text.", "d2": "Other\n\nMore text."})
        self.assertEqual([n.node_id for n in nodes], ["d1#0", "d2#0"])
        self.assertEqual([n.ref_doc_id for n in nodes], ["d1", "d2"])
        self.assertEqual(stock.node_text(nodes[0]), "Title\n\nShort text.")  # raw text: no metadata, no prefix

    def test_long_document_is_split_with_the_default_splitter_and_links_follow_the_new_ids(self):
        nodes = stock.chunk_corpus({"long": "Title\n\n" + "A sentence about a topic. " * 600})
        self.assertGreater(len(nodes), 1)
        self.assertEqual([n.node_id for n in nodes], [f"long#{i}" for i in range(len(nodes))])
        self.assertEqual({n.ref_doc_id for n in nodes}, {"long"})
        nxt = nodes[0].relationships.get(next(r for r in nodes[0].relationships if r.name == "NEXT"))
        self.assertEqual(nxt.node_id, "long#1")

    def test_claim_template_equals_the_endtoend_template(self):
        for text in ("Cats purr.", "  A claim without period  ", "IL-6 is raised.", "x", "A claim?", "Is a question."):
            self.assertEqual(stock.claim_to_question(text), endtoend.claim_to_question(text))


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.5, 0.5]])
        self.docs = ["a", "a", "b", "c"]
        # four chunks of three documents, a DenseIndex built without chunking
        self.dense = stock.DenseIndex.__new__(stock.DenseIndex)
        self.dense.doc_of = self.docs
        self.dense.node_ids = ["a#0", "a#1", "b#0", "c#0"]
        self.dense.matrix = self.vectors
        self.dense.norms = np.linalg.norm(self.vectors, axis=1)
        self.dense.chunks_of = {"a": [0, 1], "b": [2], "c": [3]}

    def test_search_is_cosine_best_first(self):
        hits = self.dense.search([1.0, 0.0], depth=3)
        self.assertEqual([i for i, _ in hits], [0, 1, 3])
        self.assertAlmostEqual(hits[0][1], 1.0)
        self.assertAlmostEqual(hits[2][1], 2 ** -0.5, places=6)

    def test_search_excludes_documents(self):
        hits = self.dense.search([1.0, 0.0], depth=10, exclude_docs=["a"])
        self.assertEqual([i for i, _ in hits], [3, 2])

    def test_collapse_keeps_first_chunk_per_document_in_rank_order(self):
        hits = self.dense.search([1.0, 0.0], depth=10)
        collapsed = stock.collapse_to_documents(hits, self.docs)
        self.assertEqual([d for d, _ in collapsed], ["a", "c", "b"])
        self.assertAlmostEqual(collapsed[0][1], 1.0)  # the best chunk of "a", not the second one
        self.assertEqual(stock.collapse_to_documents(hits, self.docs, limit=2), collapsed[:2])

    def test_collapse_can_return_fewer_documents_than_chunks(self):
        self.assertEqual(stock.collapse_to_documents([(0, 0.9), (1, 0.8)], self.docs), [("a", 0.9)])

    def test_row_for_has_top1_and_rounded_docs(self):
        out = stock.row_for(self.dense, "q", [1.0, 0.0])
        self.assertEqual(out["docs"][0], ["a", 1.0])
        self.assertAlmostEqual(out["top1"], 1.0)
        self.assertEqual(stock.row_for(self.dense, "q", [1.0, 0.0], ["a"])["docs"][0][0], "c")


class CutoffTests(unittest.TestCase):
    def test_cutoff_decision_matches_the_similarity_postprocessor(self):
        from llama_index.core.postprocessor import SimilarityPostprocessor
        from llama_index.core.schema import NodeWithScore, TextNode
        for top1 in (0.1, 0.5, 0.5000001, 0.8):
            kept = SimilarityPostprocessor(similarity_cutoff=0.5).postprocess_nodes([NodeWithScore(node=TextNode(text="t"), score=top1)])
            self.assertEqual(bool(kept), stock.passes_cutoff(top1, 0.5))
        self.assertTrue(stock.passes_cutoff(0.5, 0.5))  # >= keeps the node
        self.assertFalse(stock.passes_cutoff(0.4999, 0.5))
        self.assertTrue(stock.passes_cutoff(0.01, None))
        self.assertFalse(stock.passes_cutoff(None, None))

    def test_rejection_rate(self):
        rows = {"1": row(0.3), "2": row(0.5), "3": row(0.9), "4": row(None)}
        self.assertEqual(stock.rejection_rate(rows, 0.5), 0.5)
        self.assertEqual(stock.rejection_rate({}, 0.5), 0.0)

    def test_calibrate_cutoff_keeps_98_percent_of_hit_at_10(self):
        rows, qrels = {}, {}
        for i in range(100):  # 100 answerable queries, top-1 similarity 0.30 + 0.005 i, all hit at rank 1
            rows[str(i)] = row(0.30 + 0.005 * i, [("rel", 0.3), ("x", 0.2)])
            qrels[str(i)] = {"rel": 1}
        got = stock.calibrate_cutoff(rows, qrels)
        self.assertAlmostEqual(got["hit@10_no_cutoff"], 1.0)
        # at most 2 of 100 queries may fall below the cutoff: the 3rd lowest similarity is 0.31, so t = 0.31 (continuous)
        self.assertAlmostEqual(got["continuous"], 0.31, places=6)
        self.assertIsNone(got["grid"])  # even 0.35 loses 10 of 100 queries (0.30 .. 0.345): 0.90 < 0.98

    def test_calibrate_cutoff_counts_only_queries_that_hit(self):
        rows = {"a": row(0.4, [("rel", 0.4)]), "b": row(0.9, [("zzz", 0.9)])}  # b never hits, so its high similarity is irrelevant
        got = stock.calibrate_cutoff(rows, {"a": {"rel": 1}, "b": {"rel": 1}}, keep=1.0)
        self.assertAlmostEqual(got["hit@10_no_cutoff"], 0.5)
        self.assertEqual(got["continuous"], 0.4)
        self.assertEqual(got["grid"], 0.4)

    def test_calibrate_cutoff_with_no_rows(self):
        self.assertIsNone(stock.calibrate_cutoff({}, {})["grid"])

    def test_read_cutoff_fails_clearly_when_absent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stock-cutoff.json"
            with self.assertRaises(SystemExit) as error:
                stock.read_cutoff(path)
            self.assertIn("is missing", str(error.exception))
            path.write_text(json.dumps({"scifact_minilm": 0.4}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                stock.read_cutoff(path)
            path.write_text(json.dumps({"scifact_nomic": 0.55}), encoding="utf-8")
            self.assertEqual(stock.read_cutoff(path), 0.55)

    def test_endtoend_checks_the_cutoff_before_building_anything(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit) as error:
            stock.main(["endtoend", "--chat-model", "llama3:latest", "--cutoff-file", str(Path(folder) / "missing.json"),
                        "--out", folder, "--cache-dir", folder])
        self.assertIn("missing.json", str(error.exception))


class RefusalTests(unittest.TestCase):
    def test_empty_response_always_counts(self):
        self.assertTrue(stock.is_refused("Empty Response"))
        self.assertTrue(stock.is_refused("  empty response.\n"))
        self.assertFalse(stock.is_refused("The empty response of the cell is ..."))

    def test_frozen_patterns_are_applied_case_insensitively(self):
        patterns = [r"does not (contain|mention)", r"\bcannot (answer|determine)\b"]
        self.assertTrue(stock.is_refused("The context DOES NOT contain this.", patterns))
        self.assertTrue(stock.is_refused("I cannot answer that.", patterns))
        self.assertFalse(stock.is_refused("Yes, vitamin D reduces the risk.", patterns))
        self.assertFalse(stock.is_refused("Yes, vitamin D reduces the risk."))
        self.assertFalse(stock.is_refused("", patterns))
        self.assertFalse(stock.is_refused(None, patterns))

    def test_patterns_load_from_json_list_or_object_and_fail_when_absent(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stock-refusal-patterns.json"
            with self.assertRaises(SystemExit) as error:
                stock.load_refusal_patterns(path)
            self.assertIn("freeze the refusal patterns", str(error.exception))
            for payload in (["not (provided|stated)"], {"patterns": ["not (provided|stated)"], "frozen": "2026-12-06"}):
                path.write_text(json.dumps(payload), encoding="utf-8")
                patterns = stock.load_refusal_patterns(path)
                self.assertTrue(stock.is_refused("This is not stated.", patterns))
            path.write_text(json.dumps({"patterns": [1]}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                stock.load_refusal_patterns(path)


class OrderAndNamesTests(unittest.TestCase):
    def test_run_order_is_a_seeded_shuffle_of_claims_times_conditions(self):
        ids = [str(i) for i in range(30)]
        order = stock.run_order(ids)
        self.assertEqual(len(order), 60)
        self.assertEqual(sorted(order), sorted((i, c) for i in ids for c in stock.CONDITIONS))
        self.assertEqual(order, stock.run_order(list(reversed(ids))))  # independent of the input order
        self.assertNotEqual(order, stock.run_order(ids, seed=1))
        self.assertEqual(stock.ORDER_SEED, 20261205)

    def test_output_names(self):
        self.assertEqual(stock.sweep_output_name("scifact", "nomic-embed-text:latest"), "stock-sweep-scifact-nomic-embed-text-latest.json")
        self.assertEqual(stock.sweep_output_name("fiqa", "all-minilm:latest", 2000), "stock-sweep-fiqa-all-minilm-latest-first2000.json")
        self.assertEqual(stock.endtoend_output_name("qwen2.5:7b"), "stock-endtoend-qwen2.5-7b.json")


class JobListTests(unittest.TestCase):
    def check(self, jobs):
        names = [j["name"] for j in jobs]
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(len({j["output"] for j in jobs}), len(jobs))
        for job in jobs:
            self.assertEqual(job["timeout_minutes"], 1440)
            self.assertEqual(job["module"], "evaluation.stock")
            self.assertEqual(job["args"][job["args"].index("--out") + 1], "{out}")
            self.assertTrue(job["requires"])
        with tempfile.TemporaryDirectory() as folder:  # the driver's own loader accepts the format
            path = Path(folder) / "jobs.json"
            path.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
            self.assertEqual(len(overnight.load_jobs(path)), len(jobs))
            command = overnight.command_for(jobs[0], python="python")
            self.assertEqual(command[:4], ["python", "-m", "evaluation.stock", jobs[0]["args"][0]])
            self.assertEqual(command.count("--out"), 1)

    def test_gpu_jobs(self):
        jobs = round8_stock_jobs.gpu_jobs()
        self.check(jobs)
        self.assertEqual([j["name"] for j in jobs], [
            "stock-sweep-scifact-nomic", "stock-pilot", "stock-sweep-nfcorpus-nomic", "stock-sweep-scidocs-nomic",
            "stock-sweep-fiqa-nomic", "stock-endtoend-llama3-latest", "stock-endtoend-qwen2.5-7b", "stock-endtoend-llama3.2-3b",
            "stock-endtoend-qwen2.5-1.5b", "stock-endtoend-llama3.2-1b"])
        for job in jobs:
            self.assertEqual(job["args"][job["args"].index("--endpoint") + 1], "http://localhost:11435")
        pilot = jobs[1]
        self.assertEqual(pilot["output"], "stock-pilot.json")
        self.assertEqual(pilot["args"][pilot["args"].index("--models") + 1], "llama3:latest,qwen2.5:7b,llama3.2:3b,qwen2.5:1.5b,llama3.2:1b")
        self.assertEqual(jobs[0]["output"], "stock-sweep-scifact-nomic-embed-text-latest.json")
        self.assertEqual(jobs[-1]["requires"], ["llama3.2:1b", "nomic-embed-text:latest"])

    def test_cpu_jobs(self):
        jobs = round8_stock_jobs.cpu_jobs()
        self.check(jobs)
        self.assertEqual([j["name"] for j in jobs], [f"stock-sweep-{d}-all-minilm" for d in ("scifact", "nfcorpus", "scidocs", "fiqa")])
        for job in jobs:
            self.assertEqual(job["args"][job["args"].index("--endpoint") + 1], "http://localhost:11434")
            self.assertEqual(job["requires"], ["all-minilm:latest"])

    def test_outputs_go_under_round8(self):
        self.assertEqual(round8_stock_jobs.OUT, "paper/results/round8")
        self.assertEqual(stock.CUTOFF_FILE, "paper/results/round8/stock-cutoff.json")
        self.assertEqual(stock.PATTERNS_FILE, "paper/results/round8/stock-refusal-patterns.json")

    def test_every_job_argument_list_parses(self):
        parser = stock.build_parser()
        for job in round8_stock_jobs.gpu_jobs() + round8_stock_jobs.cpu_jobs():
            args = parser.parse_args([part.replace("{out}", "somewhere") for part in job["args"]])
            self.assertEqual(args.command, job["args"][0])
            self.assertEqual(args.out, "somewhere")


class CollectionTests(unittest.TestCase):
    def test_calibration_rules_match_the_sweeps(self):
        from evaluation import research
        self.assertEqual(research.calibration_split("scifact", "test"), "train")
        self.assertEqual(research.calibration_split("nfcorpus", "test"), "dev")
        self.assertEqual(research.calibration_split("fiqa", "test"), "dev")
        self.assertIsNone(research.calibration_split("scidocs", "test"))
        self.assertEqual(stock.NEGATIVE_KINDS["fiqa"], "quora,squad")
        self.assertEqual(stock.DEFAULT_NEGATIVE_KINDS, "quora,squad,near,fiqa_train")


if __name__ == "__main__":
    unittest.main()
