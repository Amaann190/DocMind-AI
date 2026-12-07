"""Round-eight job lists for ``evaluation.overnight`` (one GPU queue, one CPU queue, one CPU queue to start after the GPU queue ends).

Writes ``evaluation/round8_jobs_{gpu,cpu,cpu_after}.json``; the files are generated, so change this module and rerun it instead of editing
them by hand:

  python -m evaluation.round8_jobs

Pre-registration: "R8 pre-registration" in ``.claude/plans/claims.md``.

GPU queue order (value first): E7 chunk capture (no chat) on the index without the judged documents of the 300 claims and on the full index
(with the 100 SciFact train calibration claims), the floor-emulation check against round seven, the five E7 chat runs (no floor, chunks saved),
the two E7 offline sufficiency scorings, then the E8 jobs of ``evaluation.round8_stock_jobs`` (when that module exists), the E9 judges (qwen3:8b and
gemma3:4b for SciFact, NFCorpus, SciDocs, FiQA) and the E10 FiQA job for nomic (index on the GPU server, cross-encoder on the CPU).
CPU queue (endpoint 11434): E10 cross-encoder gate scores of the saved round-seven FiQA lists (no index, small memory) and the E8 CPU jobs that do
not index FiQA.
``round8_jobs_cpu_after.json``: FiQA-sized CPU jobs (E10 all-minilm index, E8 all-minilm FiQA). Start this queue only when the GPU queue has finished:
a 57k-document CPU job next to a GPU chat model ran out of memory in round seven.
Jobs resume/skip by output file; every job gets the 24-hour launcher timeout (see ``round7_jobs``). Launch: see ``LAUNCH``.
"""
import json
from pathlib import Path

from evaluation import endtoend, research, round5_jobs

SEED = 20261205
OUT = "paper/results/round8"
GPU, CPU = round5_jobs.GPU, round5_jobs.CPU
NOMIC, MINILM = round5_jobs.NOMIC, round5_jobs.MINILM
E7_MODELS = ("llama3:latest", "qwen2.5:7b", "llama3.2:3b", "qwen2.5:1.5b", "llama3.2:1b")
E7_SUFFICIENCY = (("llama3.1:8b", "p1"), ("qwen2.5:7b", "p2"))
JUDGE_MODELS = ("qwen3:8b", "gemma3:4b")
JUDGE_COLLECTIONS = ("scifact", "nfcorpus", "scidocs", "fiqa")
ROUND5_SWEEPS = round5_jobs.OUT
ROUND7_SWEEPS = "paper/results/round7"
TIMEOUT_MINUTES = 1440  # longer than any job; a timeout would only kill the launcher while the worker keeps running (round7_jobs)
HERE = Path(__file__).parent
QUEUES = ("gpu", "cpu", "cpu_after")
FILES = {queue: HERE / f"round8_jobs_{queue}.json" for queue in QUEUES}
LAUNCH = {
    "gpu": f"python -m evaluation.overnight --jobs evaluation/round8_jobs_gpu.json --out {OUT} --endpoint {GPU} --log-name overnight-gpu.log",
    "cpu": f"python -m evaluation.overnight --jobs evaluation/round8_jobs_cpu.json --out {OUT} --endpoint {CPU} --log-name overnight-cpu.log",
    "cpu_after": f"python -m evaluation.overnight --jobs evaluation/round8_jobs_cpu_after.json --out {OUT} --endpoint {CPU} --log-name overnight-cpu-after.log",
}


def job(name, module, args, output, requires):
    return {"name": name, "module": module, "args": args, "output": output, "requires": requires, "timeout_minutes": TIMEOUT_MINUTES}


# ---------------------------------------------------------------- E7

def chunks_job(index):
    from evaluation import e7
    return job(f"e7-chunks-{index}", "evaluation.e7", ["chunks", "--index", index, "--endpoint", GPU, "--out", "{out}"],
               e7.CHUNK_FILES[index], [NOMIC])


def validate_job():
    from evaluation import e7
    return job("e7-validate-round7", "evaluation.e7", ["validate", "--endpoint", GPU, "--out", "{out}"], e7.VALIDATION_FILE, [NOMIC])


def e7_chat_job(model):
    """No floor, 300 claims as questions, judged documents of all 300 removed, chunks saved, calls shuffled with the order seed."""
    return {"name": f"endtoend-{research.slug(model)}-e7", "args": [
        "endtoend", "--chat-model", model, "--endpoint", GPU, "--n-claims", "300", "--n-offtopic", "0", "--remove-judged",
        "--query-form", "question", "--gates", "no_floor", "--save-chunks", "--randomise-order", str(SEED), "--shuffle-items", str(SEED),
        "--output-variant", "e7"],
        "output": endtoend.endtoend_output_name(model, variant="e7"), "requires": [model, NOMIC], "timeout_minutes": TIMEOUT_MINUTES}


def suff_job(model, variant):
    stem = f"e7-sufficiency-{research.slug(model)}-{variant}"
    return job(stem, "evaluation.e7", ["suff", "--endpoint", GPU, "--out", "{out}", "--model", model, "--prompt-variant", variant,
                                        "--suff-out", f"{{out}}/{stem}.jsonl"], f"{stem}.done.json", [model])


# ---------------------------------------------------------------- E9

def judge_job(dataset, model):
    sweep_dir = ROUND7_SWEEPS if dataset == "fiqa" else ROUND5_SWEEPS
    stem = f"judge-{dataset}-{research.slug(model)}"
    return job(stem, "evaluation.judge_near",
               ["--sweep", f"{sweep_dir}/sweep-{dataset}-nomic-embed-text-latest-round4-refill.json", "--dataset", dataset, "--model", model,
                "--endpoint", GPU, "--out", f"{{out}}/{stem}.jsonl"], f"{stem}.done.json", [model])


# ---------------------------------------------------------------- E10

def e10_fiqa_job(model, endpoint):
    return job(f"e10-fiqa-{research.slug(model)}", "evaluation.e10", ["fiqa", "--endpoint", endpoint, "--model", model, "--out", "{out}"],
               f"e10-rerank-fiqa-{research.slug(model)}.json", [model])


def ce_gate_job(embedder, model):
    return job(f"e10-ce-gate-fiqa-{embedder}", "evaluation.e10",
               ["ce-gate", "--sweep", f"{ROUND7_SWEEPS}/sweep-fiqa-{research.slug(model)}-round4-refill.json", "--out", "{out}"],
               f"ce-gate-fiqa-{embedder}.done.json", [])


# ---------------------------------------------------------------- queues

def stock_module():
    """``evaluation.round8_stock_jobs`` (E8, written separately), or None while it does not exist."""
    try:
        from evaluation import round8_stock_jobs
    except ImportError:
        return None
    return round8_stock_jobs


def is_fiqa_sized(job_):
    """A job that indexes the 57k-document FiQA corpus (its name or arguments say fiqa)."""
    return "fiqa" in job_["name"].lower() or "fiqa" in " ".join(map(str, job_["args"])).lower()


def gpu_jobs():
    jobs = [chunks_job("noevidence"), chunks_job("full"), validate_job()]
    jobs += [e7_chat_job(model) for model in E7_MODELS]
    jobs += [suff_job(model, variant) for model, variant in E7_SUFFICIENCY]
    stock = stock_module()
    if stock is not None:
        jobs += stock.gpu_jobs()
    jobs += [judge_job(dataset, model) for dataset in JUDGE_COLLECTIONS for model in JUDGE_MODELS]
    jobs.append(e10_fiqa_job(NOMIC, GPU))
    return jobs


def cpu_jobs():
    jobs = [ce_gate_job("nomic", NOMIC), ce_gate_job("minilm", MINILM)]
    stock = stock_module()
    if stock is not None:
        jobs += [j for j in stock.cpu_jobs() if not is_fiqa_sized(j)]
    return jobs


def cpu_after_jobs():
    jobs = [e10_fiqa_job(MINILM, CPU)]
    stock = stock_module()
    if stock is not None:
        jobs += [j for j in stock.cpu_jobs() if is_fiqa_sized(j)]
    return jobs


def document(queue):
    jobs = {"gpu": gpu_jobs, "cpu": cpu_jobs, "cpu_after": cpu_after_jobs}[queue]()
    order = {"gpu": "E7 chunks + floor check + 5 chat models + 2 sufficiency scorings, E8 stock jobs, E9 judges, E10 FiQA nomic",
             "cpu": "E10 cross-encoder gate scores (nomic, all-minilm), E8 CPU jobs that do not index FiQA",
             "cpu_after": "FiQA-sized CPU jobs: E10 FiQA all-minilm, E8 all-minilm FiQA; start after the GPU queue has ended"}[queue]
    return {"_comment": f"Round-8 {queue.upper()} queue. Generated by evaluation/round8_jobs.py; run order = list order ({order}); a job is skipped "
                        f"when its output file exists in the output folder. Launch: {LAUNCH[queue]}",
            "seed": SEED, "out": OUT, "endpoint": CPU if queue != "gpu" else GPU, "jobs": jobs}


def main():
    for queue, path in FILES.items():
        text = document(queue)
        path.write_text(json.dumps(text, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path} ({len(text['jobs'])} jobs)")


if __name__ == "__main__":
    main()
