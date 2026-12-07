"""Round-eight E8 job lists (stock LlamaIndex second system) for ``evaluation.overnight``: one GPU queue, one CPU queue.

``gpu_jobs()`` and ``cpu_jobs()`` return job dicts in the format of ``evaluation/round7_jobs.py`` (name, module, args, output,
requires, timeout_minutes); every job runs ``python -m evaluation.stock`` and writes under ``paper/results/round8``. Jobs
skip themselves when their output file exists.

GPU queue order: nomic sweeps (SciFact first, the cutoff is calibrated from it), the 20-claim pilot (to freeze the refusal
patterns), then the five end-to-end jobs. The end-to-end jobs read ``paper/results/round8/stock-cutoff.json`` (key
``scifact_nomic``) at run time and fail at once, with a clear message, while the file is absent: write it after calibrating
the SciFact nomic sweep, then relaunch the queue (finished jobs are skipped). ``endtoend_jobs()`` etc. let the lead split the queue.
CPU queue (endpoint 11434): all-minilm sweeps, smallest collection first.
"""
from evaluation import stock

OUT = stock.OUT
GPU, CPU = stock.GPU, stock.CPU
TIMEOUT_MINUTES = 1440  # longer than any job; a timeout would only kill the launcher while the worker keeps running (see round7_jobs)
MODULE = "evaluation.stock"


def sweep_job(dataset, embedder):
    model, endpoint = stock.EMBEDDERS[embedder]
    return {"name": f"stock-sweep-{dataset}-{embedder}", "module": MODULE,
            "args": ["sweep", "--dataset", dataset, "--embedder", embedder, "--endpoint", endpoint, "--out", "{out}"],
            "output": stock.sweep_output_name(dataset, model), "requires": [model], "timeout_minutes": TIMEOUT_MINUTES}


def pilot_job():
    return {"name": "stock-pilot", "module": MODULE,
            "args": ["pilot", "--models", ",".join(stock.CHAT_MODELS), "--endpoint", GPU, "--out", "{out}"],
            "output": stock.PILOT_OUTPUT, "requires": [*stock.CHAT_MODELS, stock.NOMIC], "timeout_minutes": TIMEOUT_MINUTES}


def endtoend_job(chat_model):
    return {"name": f"stock-endtoend-{stock.slug(chat_model)}", "module": MODULE,
            "args": ["endtoend", "--chat-model", chat_model, "--endpoint", GPU, "--out", "{out}"],
            "output": stock.endtoend_output_name(chat_model), "requires": [chat_model, stock.NOMIC],
            "timeout_minutes": TIMEOUT_MINUTES}


def gpu_sweep_jobs():
    return [sweep_job(dataset, "nomic") for dataset in stock.COLLECTIONS]


def endtoend_jobs():
    return [endtoend_job(model) for model in stock.CHAT_MODELS]


def gpu_jobs():
    sweeps = gpu_sweep_jobs()
    return [sweeps[0], pilot_job(), *sweeps[1:], *endtoend_jobs()]


def cpu_jobs():
    return [sweep_job(dataset, "all-minilm") for dataset in stock.COLLECTIONS]
