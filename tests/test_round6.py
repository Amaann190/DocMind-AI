"""Round-six pieces: question wording, verdict parsing, gold labels, job list, McNemar/Holm helpers, sufficiency-gate naming."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from evaluation import endtoend, overnight, research, round5_jobs, round6_jobs

ROOT = Path(__file__).resolve().parents[1]


def load_script(name, path):
    """Import an analysis script by path (the folders are not packages); its own sys.path tweaks apply."""
    folder = str(path.parent)
    sys.path.insert(0, folder)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(folder)
    return module


class ClaimToQuestionTests(unittest.TestCase):
    def test_template_lowercases_first_letter_before_a_lowercase_letter(self):
        self.assertEqual(endtoend.claim_to_question("0-dimensional biomaterials show inductive properties."),
                         "Is it true that 0-dimensional biomaterials show inductive properties?")
        self.assertEqual(endtoend.claim_to_question("Ibuprofen reduces fever."), "Is it true that ibuprofen reduces fever?")

    def test_acronyms_keep_their_capitals(self):
        self.assertEqual(endtoend.claim_to_question("ALDH1 expression is associated with poor prognosis."),
                         "Is it true that ALDH1 expression is associated with poor prognosis?")
        self.assertEqual(endtoend.claim_to_question("A mutation causes disease."), "Is it true that A mutation causes disease?")

    def test_whitespace_and_trailing_periods_are_removed_and_no_double_question_mark(self):
        self.assertEqual(endtoend.claim_to_question("  Cells divide...  "), "Is it true that cells divide?")
        self.assertEqual(endtoend.claim_to_question("Does it work?"), "Is it true that does it work?")
        self.assertFalse(endtoend.claim_to_question("Does it work?").endswith("??"))
        self.assertEqual(endtoend.claim_to_question("no trailing mark"), "Is it true that no trailing mark?")


class ParseVerdictTests(unittest.TestCase):
    def test_yes_and_no(self):
        self.assertEqual(endtoend.parse_verdict("Yes"), "SUPPORT")
        self.assertEqual(endtoend.parse_verdict("**No.**"), "CONTRADICT")
        self.assertEqual(endtoend.parse_verdict("  yes,"), "SUPPORT")
        self.assertEqual(endtoend.parse_verdict("> - \"NO, the passages say"), "CONTRADICT")
        self.assertEqual(endtoend.parse_verdict("# Yes\nbecause"), "SUPPORT")

    def test_other_openings_have_no_verdict(self):
        self.assertIsNone(endtoend.parse_verdict("Not enough information"))
        self.assertIsNone(endtoend.parse_verdict("None of the passages"))
        self.assertIsNone(endtoend.parse_verdict("Yesterday it rained"))
        self.assertIsNone(endtoend.parse_verdict("I could not find this in the documents."))
        self.assertIsNone(endtoend.parse_verdict(""))


class LabelTests(unittest.TestCase):
    def test_labels_from_a_tiny_release_file(self):
        rows = [{"id": 1, "claim": "a", "evidence": {}},
                {"id": 3, "claim": "b", "evidence": {"10": [{"sentences": [1], "label": "SUPPORT"}, {"sentences": [4], "label": "SUPPORT"}],
                                                      "11": [{"sentences": [2], "label": "SUPPORT"}]}},
                {"id": 5, "claim": "c", "evidence": {"12": [{"sentences": [0], "label": "CONTRADICT"}]}},
                {"id": 7, "claim": "d", "evidence": {"13": [{"sentences": [0], "label": "SUPPORT"}], "14": [{"sentences": [1], "label": "CONTRADICT"}]}}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "claims_dev.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n", encoding="utf-8")
            self.assertEqual(endtoend.load_scifact_labels(path), {"1": None, "3": "SUPPORT", "5": "CONTRADICT", "7": "MIXED"})

    def test_items_carry_question_claim_and_gold_label(self):
        claims, qrels, fiqa = {"3": "ALDH1 is a marker."}, {"3": {"d1": 1}}, {"9": "How do taxes work?"}
        question = endtoend.build_items(claims, qrels, fiqa, "question", {"3": "SUPPORT"})
        self.assertEqual(question[0], {"kind": "scifact", "id": "3", "query": "Is it true that ALDH1 is a marker?",
                                       "relevant": ["d1"], "claim": "ALDH1 is a marker.", "gold_label": "SUPPORT"})
        self.assertEqual(question[1], {"kind": "fiqa", "id": "fiqa_9", "query": "How do taxes work?", "relevant": []})
        claim = endtoend.build_items(claims, qrels, fiqa, "claim", None)
        self.assertEqual(claim[0]["query"], "ALDH1 is a marker.")
        self.assertNotIn("claim", claim[0])
        self.assertIsNone(claim[0]["gold_label"])  # file missing: no gold labels, no crash

    def test_the_real_release_file_covers_every_beir_test_claim(self):
        if not endtoend.SCIFACT_LABELS.exists():
            self.skipTest("SciFact release file not downloaded")
        labels = endtoend.load_scifact_labels(endtoend.SCIFACT_LABELS)
        self.assertEqual(set(labels.values()) - {None}, {"SUPPORT", "CONTRADICT"})


class OutputNameTests(unittest.TestCase):
    def test_question_suffix_and_unchanged_claim_names(self):
        self.assertEqual(endtoend.endtoend_output_name("llama3.2:3b"), "endtoend-llama3.2-3b.json")
        self.assertEqual(endtoend.endtoend_output_name("llama3.2:3b", query_form="claim"), "endtoend-llama3.2-3b.json")
        self.assertEqual(endtoend.endtoend_output_name("qwen2.5:7b", query_form="question"), "endtoend-qwen2.5-7b-question.json")
        self.assertEqual(endtoend.endtoend_output_name("qwen2.5:7b", 0.2, 5, "question"), "endtoend-qwen2.5-7b-t0.2-s5-question.json")
        self.assertEqual(endtoend.endtoend_output_name("qwen2.5:7b", 0.2, 5), "endtoend-qwen2.5-7b-t0.2-s5.json")

    def test_cli_defaults_to_claim_wording(self):
        from unittest.mock import patch
        with patch.object(endtoend, "run") as run:
            research.main(["endtoend", "--chat-model", "llama3.2:3b"])
            self.assertEqual(run.call_args.args[0].query_form, "claim")
            research.main(["endtoend", "--chat-model", "llama3.2:3b", "--query-form", "question"])
            self.assertEqual(run.call_args.args[0].query_form, "question")


class RoundSixJobTests(unittest.TestCase):
    def test_file_matches_the_generator_and_loads(self):
        self.assertEqual(json.loads(round6_jobs.FILE.read_text(encoding="utf-8")), round6_jobs.document())
        jobs = overnight.load_jobs(round6_jobs.FILE)
        self.assertEqual(len(jobs), 6)
        document = json.loads(round6_jobs.FILE.read_text(encoding="utf-8"))
        self.assertEqual(document["out"], "paper/results/round6")
        self.assertEqual(document["endpoint"], "http://localhost:11435")
        self.assertIn("overnight --jobs evaluation/round6_jobs_gpu.json", document["_comment"])

    def test_endtoend_jobs(self):
        jobs = overnight.load_jobs(round6_jobs.FILE)
        end = jobs[:3]
        self.assertEqual([j["args"][j["args"].index("--chat-model") + 1] for j in end], ["llama3:latest", "qwen2.5:7b", "llama3.2:3b"])
        self.assertEqual([j["output"] for j in end], ["endtoend-llama3-latest-question.json", "endtoend-qwen2.5-7b-question.json",
                                                     "endtoend-llama3.2-3b-question.json"])
        for job in end:
            self.assertEqual(job["args"][0], "endtoend")
            self.assertEqual(job["args"][job["args"].index("--query-form") + 1], "question")
            self.assertEqual(job["args"][job["args"].index("--randomise-order") + 1], "20261203")
            self.assertEqual(job["args"][job["args"].index("--endpoint") + 1], "http://localhost:11435")

    def test_sufficiency_jobs_read_round5_sweeps_and_write_round6(self):
        jobs = overnight.load_jobs(round6_jobs.FILE)
        sweeps = {job["output"] for job in overnight.load_jobs(round5_jobs.FILES["gpu"])}
        suff = jobs[3:]
        self.assertEqual({j["output"] for j in suff}, {f"sufficiency-{d}-llama3.1-8b.done.json" for d in ("scifact", "nfcorpus", "scidocs")})
        round5_suff = {j["name"].split("-")[1]: j for j in overnight.load_jobs(round5_jobs.FILES["suff"])}
        for job in suff:
            dataset = job["args"][job["args"].index("--dataset") + 1]
            sweep = job["args"][job["args"].index("--sweep") + 1]
            self.assertTrue(sweep.startswith("paper/results/round5/"))
            self.assertIn(sweep.removeprefix("paper/results/round5/"), sweeps)
            self.assertEqual(job["args"][job["args"].index("--model") + 1], "llama3.1:8b")
            self.assertEqual(job["args"][job["args"].index("--out") + 1], f"{{out}}/sufficiency-{dataset}-llama3.1-8b.jsonl")
            self.assertEqual(job["requires"], ["llama3.1:8b"])
            self.assertEqual(job["timeout_minutes"], 240)
            self.assertEqual(job["module"], "evaluation.sufficiency")
            # identical to the round-5 job except the model, the sweep folder and the output name
            old = round5_suff[dataset]["args"]
            new = job["args"]
            for flag in ("--config", "--groups", "--dataset", "--endpoint"):
                self.assertEqual(new[new.index(flag) + 1], old[old.index(flag) + 1])
        self.assertEqual(len({j["output"] for j in jobs}), 6)


class SufficiencyGateNamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate = load_script("sufficiency_gate_under_test", ROOT / "paper" / "analysis" / "round5" / "sufficiency_gate.py")

    def test_default_names_are_unchanged_and_other_models_get_a_tag(self):
        gate = self.gate
        self.assertEqual(gate.output_name(), "sufficiency_gate.md")
        self.assertEqual(gate.output_name("qwen2.5:7b", partial=True), "sufficiency_gate.PARTIAL.md")
        self.assertEqual(gate.output_name("llama3.1:8b"), "sufficiency_gate-llama3.1-8b.md")
        self.assertEqual(gate.jsonl_path("scifact").name, "sufficiency-scifact-qwen2.5-7b.jsonl")
        self.assertEqual(gate.done_path("scifact", "llama3.1:8b", Path("x")), Path("x") / "sufficiency-scifact-llama3.1-8b.done.json")


class McNemarHolmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e6 = load_script("endtoend6_under_test", ROOT / "paper" / "analysis" / "round6" / "endtoend6.py")

    def test_mcnemar_counts_discordant_pairs_over_shared_ids(self):
        first = {"a": True, "b": True, "c": False, "d": True, "e": True, "only": True}
        second = {"a": True, "b": False, "c": True, "d": False, "e": False}
        only_first, only_second, n, p = self.e6.mcnemar(first, second)
        self.assertEqual((only_first, only_second, n), (3, 1, 5))
        self.assertAlmostEqual(p, 0.625)  # 2 * P(X <= 1 | n = 4, 0.5) = 2 * 5/16

    def test_no_discordant_pairs_gives_p_one(self):
        self.assertEqual(self.e6.mcnemar({"a": True, "b": False}, {"a": True, "b": False})[3], 1.0)

    def test_holm_step_down_is_monotone_and_capped(self):
        self.assertEqual(self.e6.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(self.e6.holm([0.5, 0.9]), [1.0, 1.0])
        self.assertAlmostEqual(self.e6.holm([0.001, 0.2, 0.5])[0], 0.003)
        self.assertEqual(self.e6.holm([0.02], family=3), [0.06])

    def test_verdict_stats_exclude_unlabelled_claims(self):
        e6 = self.e6
        gold = {"1": "SUPPORT", "2": "CONTRADICT", "3": "SUPPORT"}  # claim 4 has no gold verdict
        records = [{"kind": "scifact", "id": "1", "answer": "Yes, [1]"}, {"kind": "scifact", "id": "2", "answer": "I could not find it."},
                   {"kind": "scifact", "id": "3", "answer": "No."}, {"kind": "scifact", "id": "4", "answer": "Yes"},
                   {"kind": "fiqa", "id": "fiqa_1", "answer": "Yes"}]
        self.assertEqual(e6.verdict_stats(records, gold), {"claims": 4, "unlabelled": 1, "labelled": 3, "no_verdict": 1,
                                                          "with_verdict": 2, "correct": 1})

    def test_parse_verdict_v2(self):
        v2 = self.e6.parse_verdict_v2
        cases = [("According to the text, yes, it is true that X.", "SUPPORT"),
                 ("According to Source [3], the genomic aberrations found in metastases are not very similar to those found in the primary tumor.",
                  "CONTRADICT"),
                 ("Yes, it is true that ...", "SUPPORT"), ("**No.** The passages ...", "CONTRADICT"),
                 ("The passages show that X is true.", "SUPPORT"), ("This is not true according to [2].", "CONTRADICT"),
                 ("Source [1] reports an increase.", None), ("Notably, the study ...", None), ("From [2], it is true that X.", "SUPPORT")]
        for answer, expected in cases:
            self.assertEqual(v2(answer), expected, answer)

    def test_verdict_of_gives_no_verdict_for_refused(self):
        record = {"answer": "Yes, it is.", "refused": True}
        self.assertIsNone(self.e6.verdict_of(record))
        self.assertIsNone(self.e6.verdict_of(record, "v1"))
        self.assertEqual(self.e6.verdict_of({"answer": "Yes, it is.", "refused": False}), "SUPPORT")

    def test_report_runs_on_toy_data_and_marks_partial(self):
        e6 = self.e6

        def data(refused_first, form):
            recs = []
            for i, ref in enumerate(refused_first):
                recs.append({"kind": "scifact", "id": str(i), "answer": "Yes" if not ref else "I could not find it.", "refused": ref,
                             "retrieved_none": False, "model_called": True, "retrieved_relevant": True, "cites_relevant": not ref,
                             "error": False, "ms": 1000, "gold_label": "SUPPORT" if form == "question" else None})
            recs.append({"kind": "fiqa", "id": "fiqa_0", "answer": "I could not find it.", "refused": True, "retrieved_none": True,
                         "model_called": False, "retrieved_relevant": False, "cites_relevant": None, "error": False, "ms": 10})
            return {"claims": len(refused_first), "offtopic": 1, "generated": "t", "gates": {c: {"records": [dict(r) for r in recs]}
                                                                                            for c in e6.CONDITIONS}}
        question, claim = data([True, False, False], "question"), data([False, False, True], "claim")
        report = e6.build_report([("llama3.2:3b", question, claim, Path("q.json"), Path("c.json"))], True, ["llama3:latest (x)"])
        self.assertIn("PARTIAL", report)
        self.assertIn("Holm p", report)
        self.assertIn("1/3 = 33%", report)


if __name__ == "__main__":
    unittest.main()
