"""Polaris: restore and evaluate the nine R2 phase exports, paired by training seed."""

import argparse
import csv
import fcntl
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from statistics import mean

from data_mixing.pilot_submit import submit
from ladder.polaris_archive import HOME, restore_tree

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = "users/zhuangxinlin/archive/20261214-ABCD"
INDEX_SHA256 = "bc4a31aae70eb8efef40b85615e8384bd181a412c6286666a5a948bd92168229"
CACHE = HOME / "archive_cache/20261214-ABCD"
OUTPUT = HOME / "ckpts/mix/benchmark_r2_phase_transfer"
TASKS = ("mmlu", "race", "truthfulqa_mc2")
SEEDS = (1234, 1235, 1236)
ARMS = ("ph_m1", "ph_bench", "ph_choice9")
EXPORT = "main_iter11000"
RUNS = [f"mix_r2_{arm}_s{seed}" for seed in SEEDS for arm in ARMS]


def model(run):
    return CACHE / "ckpts/mix/runs" / run / "hf" / EXPORT


def results(run):
    return OUTPUT / run / (EXPORT + "_" + "_".join(TASKS)) / "results.json"


def restore():
    for run in RUNS:
        target = model(run).parent
        target.parent.mkdir(parents=True, exist_ok=True)
        with (target.parent / ".restore.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.exists():
                with tempfile.TemporaryDirectory(dir=target.parent, prefix=".restore-") as tmp:
                    restore_tree(target.relative_to(CACHE), Path(tmp), target, ARCHIVE, INDEX_SHA256)
            for name in ("model.safetensors", "export_meta.json", "config.json", "tokenizer.json"):
                if not (model(run) / name).is_file():
                    raise FileNotFoundError(model(run) / name)


def scores(run):
    """The group has one MMLU score but lm-eval records sample counts per subject."""
    raw = json.loads(results(run).read_text())
    config = raw["config"]
    if config["limit"] is not None or config["model_args"]["pretrained"] != str(model(run)):
        raise ValueError(f"wrong model or limited evaluation for {run}")
    samples = raw["n-samples"]
    subjects = [t for t in samples if t.startswith("mmlu_")]
    if len(subjects) != 57 or len(samples) != 59:
        raise ValueError(f"expected 57 MMLU subjects plus RACE and TruthfulQA MC2 for {run}")
    for task, count in samples.items():
        if not count["original"] or count["effective"] != count["original"] or raw["n-shot"][task] != 0:
            raise ValueError(f"incomplete or non-zero-shot evaluation of {task} for {run}")
    counts = (sum(samples[t]["effective"] for t in subjects),
              samples["race"]["effective"], samples["truthfulqa_mc2"]["effective"])
    if counts != (14042, 1045, 817):
        raise ValueError(f"unexpected sample counts {counts} for {run}")
    values = []
    for task, count in zip(TASKS, counts):
        row = raw["results"][task]
        score = float(row["acc,none"])
        if row["sample_len"] != count or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"invalid {task} result for {run}")
        values.append(score)
    return values + [mean(values)]


def collect():
    rows = []
    by_run = {run: scores(run) for run in RUNS}
    for i, task in enumerate((*TASKS, "mean3")):
        paired = []
        for seed in SEEDS:
            base, bench, choice = [by_run[f"mix_r2_{arm}_s{seed}"][i] for arm in ARMS]
            paired.append((base, bench, choice, 100 * (bench - base), 100 * (choice - base),
                           100 * (bench - choice)))
            rows.append((task, seed, *paired[-1]))
        rows.append((task, "mean", *map(mean, zip(*paired))))
    temp = OUTPUT / "paired.tsv.tmp"
    with temp.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(("task", "seed", *ARMS, "bench_minus_m1_pp", "choice9_minus_m1_pp",
                         "bench_minus_choice9_pp"))
        writer.writerows(rows)
    temp.replace(OUTPUT / "paired.tsv")
    print((OUTPUT / "paired.tsv").read_text())


def evaluate():
    env = dict(os.environ, TASKS=",".join(TASKS), TOKENS="auto", SEED="1234", LOG_SAMPLES="1",
               VLLM_PYTHON=str(HOME / "envs/vllm/bin/python"), EVAL_ROOT=str(OUTPUT),
               EVAL_DATA_DIR=str(HOME / "data/lm_eval_hf"))
    for key in ("NUM_FEWSHOT", "LIMIT", "TASK_SET", "MODEL_ARGS", "EVAL_DIR", "FORCE", "DRY_RUN"):
        env.pop(key, None)
    pending = []
    for run in RUNS:
        if results(run).is_file():
            scores(run)
        else:
            pending.append(str(model(run)))
    if pending:
        env["MODEL"] = " ".join(pending)
        subprocess.run(["srun", "--ntasks=1", "ht-run", "bash", "ladder/eval/lm_eval.sh"], env=env, check=True)
    collect()


def launch(dry):
    queue = {}
    if not dry:
        listing = subprocess.check_output(["squeue", "--me", "-h", "-o", "%j|%A|%T|%E"], text=True)
        for line in listing.splitlines():
            name, job, state, deps = line.split("|")
            queue[name] = (job, state, deps)
        if "mix-r2-phase-transfer" in queue:
            print("Already scheduled:", queue["mix-r2-phase-transfer"][0])
            return
        if all(results(run).is_file() for run in RUNS):
            collect()
            return
    ledger = OUTPUT / "jobs.tsv"
    cmd = [str(HOME / "envs/megatron/bin/python"), "-m", "data_mixing.phase_transfer"]
    env = dict(os.environ)
    print(f"{len(RUNS)} models, tasks {','.join(TASKS)}, output {OUTPUT}")
    prep = submit("mix-r2-phase-restore", cmd + ["--restore"],
                  ["-N1", "-n1", "-c4", "--mem=16G", "--time=02:00:00"], env, queue, ledger, dry=dry)
    submit("mix-r2-phase-transfer", cmd + ["--evaluate"],
           ["-N1", "--ntasks-per-node=1", "--gpus-per-node=1", "-c16", "--mem=128G", "--time=04:00:00"],
           env, queue, ledger, prep, dry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true", help="print the CPU and GPU jobs without submitting")
    action.add_argument("--submit", action="store_true", help="submit CPU staging followed by single-GPU evaluation")
    action.add_argument("--collect", action="store_true", help="rebuild paired.tsv from all nine full results")
    action.add_argument("--restore", action="store_true", help=argparse.SUPPRESS)
    action.add_argument("--evaluate", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(REPO)
    if args.restore:
        restore()
    elif args.evaluate:
        evaluate()
    elif args.collect:
        collect()
    elif args.dry_run:
        launch(True)
    else:
        Path("logs").mkdir(exist_ok=True)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with (OUTPUT / ".submit.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            launch(False)


if __name__ == "__main__":
    main()
