"""Prepare and submit the Llama R2 decay-phase code experiment on Polaris standard QoS.

Five arms fork from the TPP-50 duration experiment's A checkpoint at 22000 and train through
the end of its decay at 27500 on two nodes with four GPUs each (data_mixing/anneal_plan.py
describes the arms). A CPU job freezes the plan and submits the arms, which do not depend on
each other, followed by a CPU report that pairs every arm with both A runs.
ANNEAL_QOS selects the training arms' QoS (default standard, e.g. polaris_idle);
the CPU jobs always use standard QoS.
"""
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

from data_mixing.pilot_submit import submit
from data_mixing.r2_tpp50 import BASE, DECAY, END


REPO = Path(__file__).resolve().parents[1]
DURATION_PLAN = "r2_c11_tpp50_duration_v1"
PLAN = "r2_c11_anneal_v1"
# Run label -> plan arm. A2 reruns the duration experiment's A from the same checkpoint.
RUNS = {"A2": "A", "B": "B", "Burst": "Burst", "C-fresh": "C-fresh", "C-rep": "C-rep"}
SPEC = dict(start=DECAY, steps=END - DECAY, window=20, gbs=256, length=4096, factor=2, train_iters=55000,
            seed=1234, target="c11-code", cache_hash="007512f27f1018a6b238f0b65cedc363")
SETS = ("target_large", "target", "all", "group_mean")


def duration_prefix(out, duration):
    return out / "runs" / ("r2_c11_tpp50_" + json.loads((duration / "plan.json").read_text())["id"][:12])


def prepare(plan, duration, root, out):
    if not (plan / "plan.json").is_file():
        args = [sys.executable, "-m", "data_mixing.anneal_plan", "--root", str(root),
                "--raw-root", os.environ.get("PILOT_RAW_ROOT", str(BASE / "data/climbmix_v1/m1")),
                "--cache", str(out / "data_cache"), "--out", str(plan), "--duration-plan", str(duration)]
        for key, value in SPEC.items():
            args.extend(["--" + key.replace("_", "-"), str(value)])
        subprocess.run(args, check=True)
    report = json.loads((plan / "plan.json").read_text())
    expected = {**SPEC, "root": str(root), "kind": "anneal", "duration_plan": str(duration)}
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError(f"incompatible anneal plan: {plan}")
    return report


def launch(plan, prefix, fork, env, queue, dry=False):
    ledger = prefix / "jobs.tsv"
    train = ["--nodes=2", "--ntasks-per-node=1", "--gpus-per-node=4", "--cpus-per-task=64",
             "--mem=256G", "--time=24:00:00"]
    qos = env.get("ANNEAL_QOS", "polaris_std_zhuangxinlin")
    jobs = []
    for label, arm in RUNS.items():
        run = prefix.with_name(prefix.name + "_" + label)
        if not dry and (run / "DONE").exists():
            continue
        # The duration A's own schedule: TPP-50 decay from 22000, validation every 500 steps.
        stage_env = dict(env, RUN=run.name, PILOT_ARM=arm, PILOT_PLAN=str(plan), PILOT_TPP="50",
                         PILOT_PARENT=str(fork), PILOT_START=str(DECAY), PILOT_END=str(END),
                         PILOT_TREATMENT_END=str(END), PILOT_EVAL="500",
                         VALID_SETS=str(prefix / "valid_sets.tsv"), VAL_GROUPS="1",
                         CONFIG="llama3_r2", MODE="pilot", OPT="muon", LR="2e-3", SEED="1234", GPUS_PER_NODE="4")
        print(f"{label}: arm {arm}, load {fork} iter {DECAY}, train through {END}", flush=True)
        jobs.append(submit(run.name, ["bash", "data_mixing/pilot_arm.sh", "--slurm"], train,
                           stage_env, queue, ledger, None, dry, qos=qos))
    if dry or not (prefix / "report.DONE").exists():
        cmd = ["python", "-m", "data_mixing.r2_anneal", "--report", str(prefix)]
        submit(prefix.name + "_report", cmd, ["-N1", "-n1", "-c2", "--mem=16G", "--time=01:00:00"],
               env, queue, ledger, ":".join(jobs) or None, dry)


def report(prefix):
    """Write every arm's validation losses and their differences from A and from its rerun A2."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from objective import parse_log

    cohort = json.loads((prefix / "cohort.json").read_text())
    base = Path(cohort["duration_prefix"])
    logs = {"A": parse_log(str(base.with_name(base.name + "_A") / "pilot.log"))[1]}
    for label in RUNS:
        logs[label] = parse_log(str(prefix.with_name(prefix.name + "_" + label) / "pilot.log"))[1]

    def value(label, it, name):
        loss = logs[label].get(it, {})
        if name != "group_mean":
            return loss.get(name)
        groups = [loss[k] for k in loss if k.startswith("all_")]
        return mean(groups) if len(groups) == 8 else None

    rows = []
    for it in sorted(i for i in logs["A2"] if DECAY < i <= END):
        for name in SETS:
            a, a2 = value("A", it, name), value("A2", it, name)
            for label in ("A", *RUNS):
                loss = value(label, it, name)
                if None in (a, a2, loss):
                    if it == END:
                        raise ValueError(f"{label} lacks {name} at the final iteration {END}")
                    continue
                rows.append((it, label, name, f"{loss:.6f}", f"{loss - a:+.6f}", f"{loss - a2:+.6f}"))
    tmp = prefix / "anneal.tsv.tmp"
    with tmp.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(("iteration", "arm", "validation_set", "loss", "minus_A", "minus_A2"))
        writer.writerows(rows)
    tmp.replace(prefix / "anneal.tsv")
    for row in rows:
        if row[0] == END and row[2] == "target_large":
            print(*row, sep="\t")
    (prefix / "report.DONE").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="preview the full graph locally")
    parser.add_argument("--prepare-and-submit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report", type=Path, metavar="PREFIX", help="pair the finished arms' validation losses")
    args = parser.parse_args()
    if args.report:
        report(args.report.resolve())
        return
    os.chdir(REPO)
    out = Path(os.environ.get("OUT_ROOT", BASE / "ckpts")).resolve()
    root = Path(os.environ.get("DATA_ROOT", BASE / "megatron_data/llama3/climbmix_v1_m1")).resolve()
    duration = out / "pilot_plans" / DURATION_PLAN
    plan = out / "pilot_plans" / PLAN
    ctl = plan.parent
    previous = out / "runs/r2_c11_tpp50_DURATION" if args.dry_run else duration_prefix(out, duration)
    fork = previous.with_name(previous.name + "_A") / "ckpt/pilot"
    env = dict(os.environ, OUT_ROOT=str(out), DATA_ROOT=str(root), TRAIN_DATA=str(root / "train_merged"),
               VENV=str(BASE / "envs/megatron"), TOKENIZER=str(BASE / "tokenizers/llama-3"), DRY_RUN="0")
    env["PATH"] = str(Path(env["VENV"]) / "bin") + os.pathsep + env["PATH"]
    for key in ("VALID_DATA", "VALID_NAMES", "MASTER_ADDR", "MASTER_PORT", "EXTRA_ARGS", "EVAL_ONLY", "STOP_TPP"):
        env.pop(key, None)
    if not args.dry_run:
        if not ((fork / f"iter_{DECAY:07d}" / "train_state.pt").is_file()
                and (fork.parents[1] / "DONE").is_file()):
            parser.error(f"missing the duration A checkpoint at {fork}, step {DECAY}")
        ctl.mkdir(parents=True, exist_ok=True)
        Path("logs").mkdir(exist_ok=True)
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
            prep_name = "r2-c11-anneal-plan-" + hashlib.sha256(str(plan).encode()).hexdigest()[:8]
            cmd = [str(Path(env["VENV"]) / "bin/python"), "-m", "data_mixing.r2_anneal", "--prepare-and-submit"]
            submit(prep_name, cmd, ["-N1", "-n1", "-c8", "--mem=96G", "--time=12:00:00"],
                   env, queue, ctl / (plan.name + ".jobs.tsv"), dry=args.dry_run)
            if not args.dry_run:
                return
        report_ = None if args.dry_run else prepare(plan, duration, root, out)
        key = report_["id"][:12] if report_ else "PLAN_ID"
        prefix = out / "runs" / ("r2_c11_anneal_" + key)
        if report_:
            prefix.mkdir(parents=True, exist_ok=True)
            # The same validation sets, in the same order, as the duration A being compared against.
            valid = (previous / "valid_sets.tsv").read_text()
            cohort = json.dumps(dict(plan=str(plan), plan_id=report_["id"], duration_prefix=str(previous),
                                     fork=str(fork), start=DECAY, end=END, nodes=2, gpus_per_node=4), indent=2) + "\n"
            for filename, contents in (("valid_sets.tsv", valid), ("cohort.json", cohort)):
                path = prefix / filename
                if path.exists():
                    if path.read_text() != contents:
                        raise ValueError(f"existing experiment has different metadata in {path}")
                else:
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(contents)
                    tmp.replace(path)
        print(f"run prefix: {prefix}", flush=True)
        launch(plan, prefix, fork, env, queue, args.dry_run)


if __name__ == "__main__":
    main()
