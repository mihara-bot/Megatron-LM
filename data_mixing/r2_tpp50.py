"""Prepare and submit the Llama R2 code-duration experiment on Polaris standard QoS."""
import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

from data_mixing.pilot_submit import public_validation, submit
from ladder.eval.lm_eval_util import flatten_metrics, task_score
from ladder.polaris_archive import PUBLIC_M1, map_path

REPO = Path(__file__).resolve().parents[1]
BASE = Path("/fast/users/zhuangxinlin")
START, SHORT_FORK, DECAY, END = 8800, 21040, 22000, 27500
SPEC = dict(start=START, steps=DECAY - START, tail=END - DECAY, short_steps=DECAY - SHORT_FORK,
            window=16, gbs=256, length=4096, factor=2, train_iters=55000, seed=1234, target="c11-code",
            cache_hash="007512f27f1018a6b238f0b65cedc363")


def prepare(plan, root, out):
    if not (plan / "plan.json").is_file():
        args = ["bash", "ladder/data/m1.sh", sys.executable, "data_mixing.pilot_plan", "--root", str(root),
                "--cache", str(out / "data_cache"), "--out", str(plan)]
        for key, value in SPEC.items():
            args.extend(["--" + key.replace("_", "-"), str(value)])
        subprocess.run(args, check=True)
    report = json.loads((plan / "plan.json").read_text())
    report["root"] = map_path(report["root"])
    if any(report.get(k) != v for k, v in {**SPEC, "root": str(root), "suffix": "natural"}.items()):
        raise ValueError(f"incompatible duration plan: {plan}")
    if report["large_validation_docs"] < 1000 or report["large_validation_tokens"] < 1_000_000:
        raise ValueError("incomplete frozen code validation set")
    return report


def launch(plan, prefix, parent, env, queue, dry=False):
    # C-short uses C.npy starting at A-prefix's absolute cursor, the same blocks as C-long.
    # Keep the fork in a separate completed run so checkpoint pruning cannot remove it.
    common_ckpt = prefix.with_name(prefix.name + "_prefix") / "ckpt/pilot"
    stages = [
        ("prefix", "A", START, SHORT_FORK, parent),
        ("A", "A", SHORT_FORK, END, common_ckpt),
        ("C-short", "C-short", SHORT_FORK, END, common_ckpt),
        ("C-long", "C-long", START, END, parent),
    ]
    ledger = prefix / "jobs.tsv"
    train = ["--nodes=2", "--ntasks-per-node=1", "--gpus-per-node=4", "--cpus-per-task=64",
             "--mem=256G", "--time=24:00:00"]
    after = None
    for label, arm, start, end, source in stages:
        run = prefix.with_name(prefix.name + "_" + label)
        if not dry and (run / "DONE").exists():
            continue
        stage_env = dict(env, RUN=run.name, PILOT_ARM=arm, PILOT_PLAN=str(plan), PILOT_TPP="50",
                         PILOT_PARENT=str(source), PILOT_START=str(start), PILOT_END=str(end),
                         PILOT_TREATMENT_END=str(min(end, DECAY)), PILOT_EVAL="500",
                         VALID_SETS=str(prefix / "valid_sets.tsv"), VAL_GROUPS="1",
                         CONFIG="llama3_r2", MODE="pilot", OPT="muon", LR="2e-3", SEED="1234", GPUS_PER_NODE="4")
        print(f"{label}: load {source} iter {start}, train through {end}", flush=True)
        after = submit(run.name, ["bash", "data_mixing/pilot_arm.sh", "--slurm"], train,
                       stage_env, queue, ledger, after, dry)
    evaluation = ["--nodes=1", "--ntasks-per-node=1", "--gpus-per-node=1", "--cpus-per-task=16",
                  "--mem=128G", "--time=12:00:00"]
    for suite in ("small", "code"):
        if not dry and (prefix / f"eval_{suite}.DONE").exists():
            continue
        cmd = ["srun", "--ntasks=1", "ht-run", "bash", "data_mixing/r2_tpp50_eval.sh", str(prefix), suite]
        after = submit(prefix.name + "_" + suite, cmd, evaluation, env, queue, ledger, after, dry)


def collect(prefix, suite, tasks, arms=("A", "C-short", "C-long"), iterations=(DECAY, END), sources=None,
            contrasts=()):
    """Check the harness runs and pair each score with the first arm and optional controls."""
    root = prefix / ("benchmark_" + suite)
    references = (arms[0], *contrasts)
    results = []
    for it in iterations:
        by_arm = {}
        for arm in arms:
            source = sources[arm] if sources else prefix
            path = source / ("benchmark_" + suite) / (source.name + "_" + arm) / f"pilot_iter{it}" / "results.json"
            raw = json.loads(path.read_text())
            metrics = flatten_metrics(raw["results"])
            scores = {}
            for task in tasks:
                metric, score = task_score(metrics, task) or (None, None)
                n = raw["n-samples"][task]
                expected_shots = 3 if task == "mbpp" else 0
                if (not metric or n["effective"] != n["original"] or not n["effective"]
                        or raw["n-shot"][task] != expected_shots or raw["config"]["limit"] is not None):
                    raise ValueError(f"incomplete or mismatched evaluation of {task} in {path}")
                if suite == "code" and metric.split(",")[0] not in ("pass@1", "pass_at_1"):
                    raise ValueError(f"missing pass@1 for {task} in {path}")
                scores[task] = (metric, n["effective"], score)
            if suite == "small":
                scores["macro_average_12"] = ("equal_task_weight", sum(v[1] for v in scores.values()),
                                              mean(v[2] for v in scores.values()))
            by_arm[arm] = scores
        for arm, scores in by_arm.items():
            for task, (metric, n, score) in scores.items():
                if (metric, n) != by_arm[arms[0]][task][:2]:
                    raise ValueError(f"different metric or sample count for {arm} {task}")
                results.append((it, arm, task, metric, n, score,
                                *(score - by_arm[ref][task][2] for ref in references)))
    tmp = root / "scores.tsv.tmp"
    with tmp.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(("iteration", "arm", "task", "metric", "n", "score",
                         *("delta_vs_" + ref for ref in references)))
        writer.writerows(results)
    tmp.replace(root / "scores.tsv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="preview the full graph locally")
    parser.add_argument("--prepare-and-submit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--collect", nargs=3, metavar=("PREFIX", "SUITE", "TASKS"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.collect:
        prefix, suite, tasks = args.collect
        collect(Path(prefix), suite, tasks.split(","))
        return
    os.chdir(REPO)
    out = Path(os.environ.get("OUT_ROOT", BASE / "ckpts")).resolve()
    root = Path(map_path(os.environ.get("DATA_ROOT", PUBLIC_M1))).resolve()
    parent = out / "runs/llama3_r2_muon_lr2e-3/ckpt/main"
    plan = out / "pilot_plans/r2_c11_tpp50_duration_v1"
    ctl = plan.parent
    env = dict(os.environ, OUT_ROOT=str(out), DATA_ROOT=str(root), TRAIN_DATA=str(root / "train_merged"),
               VENV=str(BASE / "envs/megatron"), TOKENIZER=str(BASE / "tokenizers/llama-3"), DRY_RUN="0")
    env["PATH"] = str(Path(env["VENV"]) / "bin") + os.pathsep + env["PATH"]
    for key in ("VALID_DATA", "VALID_NAMES", "MASTER_ADDR", "MASTER_PORT", "EXTRA_ARGS", "EVAL_ONLY", "STOP_TPP"):
        env.pop(key, None)
    if not args.dry_run:
        if not (parent / f"iter_{START:07d}" / "train_state.pt").is_file():
            parser.error(f"missing stable checkpoint at {parent}, step {START}")
        ctl.mkdir(parents=True, exist_ok=True)
        Path("logs").mkdir(exist_ok=True)
    # Separate the short submission lock from the CPU planner's long-running lock.
    lock_name = plan.name + (".prepare.lock" if args.prepare_and_submit else ".submit.lock")
    lock = contextlib.nullcontext() if args.dry_run else (ctl / lock_name).open("a")
    with lock as f:
        queue = {}
        if not args.dry_run:
            fcntl.flock(f, fcntl.LOCK_EX)
            listing = subprocess.check_output(["squeue", "--me", "-h", "-o", "%j|%A|%T|%E"], text=True)
            queue = {name: (job, state, deps) for name, job, state, deps in
                     (line.strip().split("|") for line in listing.splitlines() if line.strip())}
        if not args.prepare_and_submit:
            prep_name = "r2-c11-tpp50-plan-" + hashlib.sha256(str(plan).encode()).hexdigest()[:8]
            cmd = [str(Path(env["VENV"]) / "bin/python"), "-m", "data_mixing.r2_tpp50", "--prepare-and-submit"]
            submit(prep_name, cmd, ["-N1", "-n1", "-c8", "--mem=96G", "--time=12:00:00"],
                   env, queue, ctl / (plan.name + ".jobs.tsv"), dry=args.dry_run)
            if not args.dry_run:
                return
        report = None if args.dry_run else prepare(plan, root, out)
        key = report["id"][:12] if report else "PLAN_ID"
        prefix = out / "runs" / ("r2_c11_tpp50_" + key)
        if report:
            prefix.mkdir(parents=True, exist_ok=True)
            valid = (root / "val_groups/valid_sets.tsv").read_text().rstrip()
            valid += f"\ntarget {plan}/target\ntarget_large {plan}/target_large\n"
            cohort = json.dumps(dict(plan=str(plan), plan_id=report["id"],
                stable_parent=str(parent), start=START, short_fork=SHORT_FORK, decay_start=DECAY,
                end=END, nodes=2, gpus_per_node=4), indent=2) + "\n"
            for filename, contents in (("valid_sets.tsv", valid), ("cohort.json", cohort)):
                path = prefix / filename
                if path.exists():
                    existing = path.read_text()
                    if filename == "valid_sets.tsv":
                        existing = public_validation(existing)
                    if existing != contents:
                        raise ValueError(f"existing experiment has different metadata in {path}")
                else:
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(contents)
                    tmp.replace(path)
        print(f"run prefix: {prefix}", flush=True)
        launch(plan, prefix, parent, env, queue, args.dry_run)


if __name__ == "__main__":
    main()
