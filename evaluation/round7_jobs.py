"""Round-seven job lists for ``evaluation.overnight`` (one GPU queue, one CPU queue).

Writes ``evaluation/round7_jobs_{gpu,cpu}.json``; the files are generated, so change this module and rerun it
instead of editing them by hand:

  python -m evaluation.round7_jobs

GPU order (pre-registration "R7 pre-registration" in ``.claude/plans/claims.md``): E4 same-session wording (three
chat models), E3 missing evidence end to end (three chat models), E5 FiQA as a main collection (nomic sweep with
negatives, nomic plain baselines without the cross-encoder, qwen2.5:7b sufficiency with prompt 1), E6 second
sufficiency prompt (qwen2.5:7b, prompt 2, SciFact / NFCorpus / SciDocs, reading the round-5 nomic sweeps).
CPU queue (endpoint 11434): FiQA all-minilm sweep with negatives, then the all-minilm plain baselines.
Jobs resume/skip by output file, so the per-job timeout only kills a hung launcher. Launch: see ``LAUNCH``.
"""
import json
from pathlib import Path

from evaluation import endtoend, research, round5_jobs

SEED = 20261204
OUT = "paper/results/round7"
SWEEP_DIR = round5_jobs.OUT  # the round-5 nomic sweeps the E6 sufficiency checks read
GPU, CPU = round5_jobs.GPU, round5_jobs.CPU
NOMIC, MINILM = round5_jobs.NOMIC, round5_jobs.MINILM
ENDTOEND_MODELS = ("llama3:latest", "qwen2.5:7b", "llama3.2:3b")
SUFFICIENCY_MODEL = "qwen2.5:7b"
FIQA_NEGATIVES = "quora,squad"  # no near-domain collection and no FiQA-train negatives for FiQA
FIQA_GROUPS = "test,calib,offtopic,neg_quora,neg_squad,near_topic"
NEARBY_NFCORPUS = 100
HERE = Path(__file__).parent
FILES = {"gpu": HERE / "round7_jobs_gpu.json", "cpu": HERE / "round7_jobs_cpu.json"}
LAUNCH = {
    "gpu": f"python -m evaluation.overnight --jobs evaluation/round7_jobs_gpu.json --out {OUT} --endpoint {GPU} --log-name overnight-gpu.log",
    "cpu": f"python -m evaluation.overnight --jobs evaluation/round7_jobs_cpu.json --out {OUT} --endpoint {CPU} --log-name overnight-cpu.log",
}
# Per-job timeout in minutes (the driver's default is 360). A timeout kills only the launcher: the worker keeps running
# while the queue starts the next job, so jobs overlap and the laptop overheats (seen on the first round-7 attempt, when
# 120/90-minute limits expired during heat pauses). Every job therefore gets 24 hours, longer than any job can take.
TIMEOUT_MINUTES = 1440
TIMEOUTS = {name: TIMEOUT_MINUTES for name in (
    "endtoend-llama3-latest-wordmix", "endtoend-qwen2.5-7b-wordmix", "endtoend-llama3.2-3b-wordmix",
    "endtoend-llama3-latest-noevidence", "endtoend-qwen2.5-7b-noevidence", "endtoend-llama3.2-3b-noevidence",
    "sweep-fiqa-nomic-negatives", "sweep-fiqa-nomic-plain", "sufficiency-fiqa-qwen2.5-7b",
    "sufficiency-scifact-qwen2.5-7b-p2", "sufficiency-nfcorpus-qwen2.5-7b-p2", "sufficiency-scidocs-qwen2.5-7b-p2",
    "sweep-fiqa-all-minilm-negatives", "sweep-fiqa-all-minilm-plain")}


def with_timeout(job):
    return {**job, "timeout_minutes": TIMEOUTS[job["name"]]} if job["name"] in TIMEOUTS else job


def wordmix_job(model):
    """E4: no floor, claim / question / question again shuffled in one list."""
    return {"name": f"endtoend-{research.slug(model)}-wordmix",
            "args": ["endtoend", "--chat-model", model, "--endpoint", GPU, "--wording-mix", str(SEED)],
            "output": endtoend.endtoend_output_name(model, variant=endtoend.WORDMIX), "requires": [model, NOMIC]}


def noevidence_job(model):
    """E3: judged documents removed from the index; 100 claims (question wording) + 100 NFCorpus queries; no_floor and floor_0.60."""
    return {"name": f"endtoend-{research.slug(model)}-noevidence",
            "args": ["endtoend", "--chat-model", model, "--endpoint", GPU, "--remove-judged", "--n-offtopic", "0",
                     "--near-nfcorpus", str(NEARBY_NFCORPUS), "--query-form", "question", "--gates", "no_floor,floor_0.60",
                     "--randomise-order", str(SEED)],
            "output": endtoend.endtoend_output_name(model, variant=endtoend.NOEVIDENCE), "requires": [model, NOMIC]}


def fiqa_sweep(name, model, endpoint, *flags, plain=False):
    return round5_jobs.sweep_job(name, "fiqa", model, endpoint, *flags, plain=plain)


def sufficiency_job(dataset, sweep_path, model, groups, prompt_variant="p1"):
    stem = f"sufficiency-{dataset}-{research.slug(model)}" + ("-p2" if prompt_variant == "p2" else "")
    args = ["--sweep", sweep_path, "--dataset", dataset, "--config", "refill_hybrid_no_floor", "--groups", groups,
            "--model", model, "--endpoint", GPU, "--out", f"{{out}}/{stem}.jsonl"]
    if prompt_variant != "p1":
        args += ["--prompt-variant", prompt_variant]
    return {"name": stem, "module": "evaluation.sufficiency", "args": args, "output": f"{stem}.done.json", "requires": [model]}


def gpu_jobs():
    fiqa_nomic = fiqa_sweep("sweep-fiqa-nomic-negatives", NOMIC, GPU, "--negatives", FIQA_NEGATIVES)
    jobs = [wordmix_job(m) for m in ENDTOEND_MODELS] + [noevidence_job(m) for m in ENDTOEND_MODELS]
    jobs += [fiqa_nomic,
             fiqa_sweep("sweep-fiqa-nomic-plain", NOMIC, GPU, "--plain", "--skip-rerank", plain=True),
             sufficiency_job("fiqa", f"{{out}}/{fiqa_nomic['output']}", SUFFICIENCY_MODEL, FIQA_GROUPS)]
    for sweep in round5_jobs.nomic_negative_sweeps():
        dataset = sweep["args"][2]
        jobs.append(sufficiency_job(dataset, f"{SWEEP_DIR}/{sweep['output']}", SUFFICIENCY_MODEL, round5_jobs.SUFFICIENCY_GROUPS, "p2"))
    return [with_timeout(job) for job in jobs]


def cpu_jobs():
    return [with_timeout(job) for job in (
        fiqa_sweep("sweep-fiqa-all-minilm-negatives", MINILM, CPU, "--negatives", FIQA_NEGATIVES),
        fiqa_sweep("sweep-fiqa-all-minilm-plain", MINILM, CPU, "--plain", "--skip-rerank", plain=True))]


def document(queue):
    jobs = {"gpu": gpu_jobs, "cpu": cpu_jobs}[queue]()
    order = ("E4 same-session wording, E3 missing evidence, E5 FiQA nomic sweep / plain / sufficiency, E6 prompt 2" if queue == "gpu"
             else "E5 FiQA all-minilm sweep, then plain")
    return {"_comment": f"Round-7 {queue.upper()} queue. Generated by evaluation/round7_jobs.py; run order = list order ({order}); "
                        f"a job is skipped when its output file exists in the output folder. The E6 jobs read the round-5 sweeps in "
                        f"{SWEEP_DIR}. Launch: {LAUNCH[queue]}",
            "seed": SEED, "out": OUT, "endpoint": CPU if queue == "cpu" else GPU, "jobs": jobs}


def main():
    for queue, path in FILES.items():
        path.write_text(json.dumps(document(queue), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path} ({len(document(queue)['jobs'])} jobs)")


if __name__ == "__main__":
    main()
