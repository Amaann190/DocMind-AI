"""Round-five job lists for ``evaluation.overnight`` (one GPU queue, one CPU queue).

Writes ``evaluation/round5_jobs_{gpu,suff,cpu}.json``; the files are generated,
so change this module and rerun it instead of editing them by hand:

  python -m evaluation.round5_jobs

Order: the GPU queue shuffles its independent jobs (SQuAD answer repeats, nomic/mxbai sweeps, the end-to-end
run) with ``SEED``; the sufficiency checks need the nomic sweeps and run as a third queue after it (shuffled among themselves).
Run each queue with ``python -m evaluation.overnight --jobs <file> --out paper/results/round5 --endpoint <url>
--log-name <name>`` (see ``LAUNCH``).
"""
import json
import random
from pathlib import Path

from evaluation import endtoend, research

SEED = 20261202
OUT = "paper/results/round5"
GPU = "http://localhost:11435"
CPU = "http://localhost:11434"
NOMIC, MXBAI, MINILM = "nomic-embed-text:latest", "mxbai-embed-large:latest", "all-minilm:latest"
COLLECTIONS = ("scifact", "nfcorpus", "scidocs")
SINGLE_RUN_MODELS = ("llama3.1:8b", "llama3.2:1b", "qwen2.5:0.5b", "qwen2.5:1.5b")
# qwen2.5:7b, not 3b: on a 25-query SciFact probe its log-odds separated test from FiQA at AUROC .989 (3b: .894).
SUFFICIENCY_MODEL = "qwen2.5:7b"
# fiqa_train is training data for the score classifier only; neg_near_<own collection> does not exist and is skipped.
SUFFICIENCY_GROUPS = ("test,calib,offtopic,neg_quora,neg_squad,neg_near_scifact,neg_near_nfcorpus,neg_near_scidocs,"
                      "near_topic")
NEGATIVES = "quora,squad,near,fiqa_train"
HERE = Path(__file__).parent
FILES = {"gpu": HERE / "round5_jobs_gpu.json", "suff": HERE / "round5_jobs_suff.json", "cpu": HERE / "round5_jobs_cpu.json"}
LAUNCH = {
    "gpu": f"python -m evaluation.overnight --jobs evaluation/round5_jobs_gpu.json --out {OUT} --endpoint {GPU} "
           "--log-name overnight-gpu.log",
    "suff": f"python -m evaluation.overnight --jobs evaluation/round5_jobs_suff.json --out {OUT} --endpoint {GPU} "
            "--log-name overnight-suff.log",
    "cpu": f"python -m evaluation.overnight --jobs evaluation/round5_jobs_cpu.json --out {OUT} --endpoint {CPU} "
           "--log-name overnight-cpu.log",
}
# Per-job timeout in minutes (the driver's default is 360): about three times the projected duration from the
# timing runs, so a hung job is caught without cutting a slow one short.
TIMEOUTS = {
    "answers-qwen2.5-0.5b": 60, "answers-qwen2.5-1.5b": 60, "answers-llama3.2-1b": 60, "answers-llama3.1-8b": 120,
    "sweep-scifact-nomic-negatives": 60, "sweep-nfcorpus-nomic-negatives": 45, "sweep-scidocs-nomic-negatives": 150,
    "sweep-scifact-train-mxbai-plain": 90, "sweep-nfcorpus-dev-mxbai-plain": 60, "sweep-scidocs-mxbai-plain": 240,
    "sweep-scidocs-nomic-prefix-plain": 200,
    "sufficiency-scifact-qwen2.5-7b": 150, "sufficiency-nfcorpus-qwen2.5-7b": 150, "sufficiency-scidocs-qwen2.5-7b": 240,
    "endtoend-llama3.2-3b": 150,
    "sweep-scifact-all-minilm-negatives": 90, "sweep-nfcorpus-all-minilm-negatives": 60,
    "sweep-scidocs-all-minilm-negatives": 240,
}


def timeout_for(name):
    """Timeout for a job name: exact entry, else the entry for its model prefix (answers repeats)."""
    if name in TIMEOUTS:
        return TIMEOUTS[name]
    for prefix, minutes in TIMEOUTS.items():
        if name.startswith(prefix):
            return minutes
    return None


def with_timeout(job):
    minutes = timeout_for(job["name"])
    return {**job, "timeout_minutes": minutes} if minutes else job


def sweep_job(name, dataset, model, endpoint, *flags, split="test", plain=False, prefixes=False):
    output = research.round4_output_name(
        research.sweep_output_name(dataset, model, split, plain, 1, prefixes), True)
    args = ["sweep", "--dataset", dataset, "--model", model, "--endpoint", endpoint,
            *(["--split", split] if split != "test" else []), *flags, "--round4-scores", "--refill"]
    return {"name": name, "args": args, "output": output, "requires": [model]}


def answers_job(model, repeat):
    return {"name": f"answers-{research.slug(model)}-full-r{repeat}",
            "args": ["answers", "--chat-model", model, "--repeat", str(repeat), "--skip-injection", "--endpoint", GPU],
            "output": research.answers_output_name(model, "full", 0.0, "default", None, repeat),
            "requires": [model, NOMIC]}


def sufficiency_job(dataset, sweep_output):
    stem = f"sufficiency-{dataset}-{research.slug(SUFFICIENCY_MODEL)}"
    return {"name": stem, "module": "evaluation.sufficiency",
            "args": ["--sweep", f"{{out}}/{sweep_output}", "--dataset", dataset, "--config", "refill_hybrid_no_floor",
                     "--groups", SUFFICIENCY_GROUPS, "--model", SUFFICIENCY_MODEL, "--endpoint", GPU,
                     "--out", f"{{out}}/{stem}.jsonl"],
            "output": f"{stem}.done.json", "requires": [SUFFICIENCY_MODEL]}


def endtoend_job(model):
    return {"name": f"endtoend-{research.slug(model)}",
            "args": ["endtoend", "--chat-model", model, "--endpoint", GPU, "--randomise-order", str(SEED)],
            "output": endtoend.endtoend_output_name(model), "requires": [model, NOMIC]}


def gpu_jobs(seed=SEED):
    independent = [answers_job(model, repeat) for model in SINGLE_RUN_MODELS for repeat in (1, 2)]
    independent += nomic_negative_sweeps()
    independent += [sweep_job("sweep-scifact-train-mxbai-plain", "scifact", MXBAI, GPU, "--plain", "--skip-rerank",
                              split="train", plain=True),
                    sweep_job("sweep-nfcorpus-dev-mxbai-plain", "nfcorpus", MXBAI, GPU, "--plain", "--skip-rerank",
                              split="dev", plain=True),
                    sweep_job("sweep-scidocs-mxbai-plain", "scidocs", MXBAI, GPU, "--plain", "--skip-rerank", plain=True),
                    sweep_job("sweep-scidocs-nomic-prefix-plain", "scidocs", NOMIC, GPU, "--nomic-prefixes", "--plain",
                              "--skip-rerank", plain=True, prefixes=True),
                    endtoend_job("llama3.2:3b")]
    random.Random(seed).shuffle(independent)
    return [with_timeout(job) for job in independent]


def nomic_negative_sweeps():
    return [sweep_job(f"sweep-{d}-nomic-negatives", d, NOMIC, GPU, "--negatives", NEGATIVES) for d in COLLECTIONS]


def sufficiency_jobs(seed=SEED):
    """Run as a separate queue after the GPU queue has written the nomic sweeps they read."""
    checks = [sufficiency_job(job["args"][2], job["output"]) for job in nomic_negative_sweeps()]
    random.Random(seed + 1).shuffle(checks)
    return [with_timeout(job) for job in checks]


def cpu_jobs(seed=SEED):
    jobs = [sweep_job(f"sweep-{d}-all-minilm-negatives", d, MINILM, CPU, "--negatives", NEGATIVES) for d in COLLECTIONS]
    random.Random(seed).shuffle(jobs)
    return [with_timeout(job) for job in jobs]


def document(queue, seed=SEED):
    jobs = {"gpu": gpu_jobs, "suff": sufficiency_jobs, "cpu": cpu_jobs}[queue](seed)
    return {"_comment": f"Round-5 {queue.upper()} queue. Generated by evaluation/round5_jobs.py; run order = list order "
                        f"(shuffled with seed {seed}); a job is skipped when its output file exists in the output folder. "
                        f"Launch: {LAUNCH[queue]}",
            "seed": seed, "out": OUT, "endpoint": CPU if queue == "cpu" else GPU, "jobs": jobs}


def main():
    for queue, path in FILES.items():
        path.write_text(json.dumps(document(queue), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path} ({len(document(queue)['jobs'])} jobs)")


if __name__ == "__main__":
    main()
