"""Submit A/E and A/B/C on Polaris, reusing the A job for the identical plan and fork."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import shlex
import subprocess
from pathlib import Path


# Peak LR, full parent schedule and number of eight-GPU nodes for each stable fork.
PARENTS = {"llama3_r1": ("2.8e-3", 35000, 1), "llama3_r2": ("2e-3", 55000, 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["ae", "abc", "all"])
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out-root", type=Path, default=os.environ.get("OUT_ROOT", "/fast/users/zhuangxinlin/ckpts"))
    p.add_argument("--parent", type=Path, help="original stable run's ckpt/main")
    p.add_argument("--config", choices=PARENTS, default="llama3_r1")
    p.add_argument("--lr", help="peak LR of the parent run")
    p.add_argument("--gpus", type=int, choices=(4, 8), default=8, help="GPUs per node")
    p.add_argument("--qos", default="polaris_idle")
    p.add_argument("--afterok", type=int, nargs="+", default=[], metavar="JOB",
                   help="wait for these Slurm jobs to succeed before starting any arm")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke-steps", type=int, help="short continuation in a separate run directory")
    a = p.parse_args()
    default_lr, train_iters, nodes = PARENTS[a.config]
    if a.lr is None:
        a.lr = default_lr
    plan = a.plan.resolve()
    r = json.loads((plan / "plan.json").read_text())
    if r.get("short_steps"):
        p.error("submit duration plans with python -m data_mixing.r2_tpp50")
    root, out = Path(r["root"]), a.out_root.resolve()
    parent = (a.parent or out / "runs" / f"{a.config}_muon_lr{a.lr}" / "ckpt/main").resolve()
    if (r["gbs"], r["length"], r["train_iters"]) != (256, 4096, train_iters):
        p.error(f"{a.config} expects GBS 256, context 4096 and the {train_iters}-iteration parent shuffle")
    if not (parent / f"iter_{r['start']:07d}").is_dir() and not a.dry_run:
        p.error(f"missing parent step {r['start']} at {parent}")
    eval_interval = math.gcd(160, math.gcd(r["start"], math.gcd(r["steps"], r["tail"])))
    end = r["start"] + r["steps"] + r["tail"]
    if a.smoke_steps is not None:
        if not 1 <= a.smoke_steps <= r["steps"]:
            p.error("--smoke-steps must fit inside the treatment")
        end = r["start"] + a.smoke_steps
        eval_interval = math.gcd(end, a.smoke_steps)
    # Fix the validation selection and DP geometry across all arms and across retries.
    valid = (root / "val_groups/valid_sets.tsv").read_text().rstrip() + f"\ntarget {plan}/target\n"
    key = hashlib.sha256(f"{r['id']}|{parent}|{a.lr}|{a.gpus}|{end}|{valid}".encode()).hexdigest()[:16]
    name = f"pilot_{r['target']}_{key}"
    if a.config == "llama3_r2":
        name = f"pilot_r2_{r['target']}_{key}"
    work = out / "runs" / name
    sets = work / "valid_sets.tsv"
    print(f"run prefix: {work}; steps {r['start']}..{end}, eval every {eval_interval}", flush=True)
    env = dict(os.environ, CONFIG=a.config, MODE="pilot", OPT="muon", LR=a.lr, SEED=str(r["seed"]),
               DATA_ROOT=str(root), TRAIN_DATA=str(root / "train_merged"), OUT_ROOT=str(out),
               VALID_SETS=str(sets), VAL_GROUPS="1", PILOT_PLAN=str(plan), PILOT_PARENT=str(parent),
               PILOT_START=str(r["start"]), PILOT_TREATMENT_END=str(min(end, r["start"] + r["steps"])),
               PILOT_END=str(end), PILOT_EVAL=str(eval_interval),
               GPUS_PER_NODE=str(a.gpus), DRY_RUN="0")
    for field in ("VALID_DATA", "VALID_NAMES", "MASTER_PORT", "PILOT_TPP"):
        env.pop(field, None)
    if not a.dry_run:
        Path("logs").mkdir(exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
    lock = contextlib.nullcontext() if a.dry_run else (work / ".lock").open("a")
    with lock as f:
        active = {}
        if not a.dry_run:
            fcntl.flock(f, fcntl.LOCK_EX)
            if not sets.exists():
                sets.write_text(valid)
            metadata = work / "cohort.json"
            if not metadata.exists():
                metadata.write_text(json.dumps(dict(config=a.config, nodes=nodes, gpus_per_node=a.gpus,
                                                    plan=str(plan), plan_id=r["id"], parent=str(parent),
                                                    target=r["target"], lr=a.lr, end=end,
                                                    treatment_end=min(end, r["start"] + r["steps"])),
                                               indent=2) + "\n")
            queue = subprocess.check_output(["squeue", "--me", "-h", "-o", "%j %A"], text=True)
            active = dict(line.strip().rsplit(None, 1) for line in queue.splitlines() if line.strip())
        jobs = {}
        arms = {"ae": "AE", "abc": "ABC", "all": "AEBC"}[a.phase]
        for arm in arms:
            run = name + "_" + arm
            if (out / "runs" / run / "DONE").exists():
                print(f"{arm} complete: {run}")
                continue
            if run in active:
                jobs[arm] = active[run]
                print(f"{arm} already scheduled: {jobs[arm]}")
                continue
            cmd = ["sbatch", "--parsable", "--requeue", "-A", "polaris", "-p", "polaris",
                   f"--nodes={nodes}", "--ntasks-per-node=1", "--output=logs/%x-%j.out", "--open-mode=append",
                   f"--qos={a.qos}", f"--gpus-per-node={a.gpus}",
                   f"--cpus-per-task={16 * a.gpus}", f"--mem={64 * a.gpus}G", "--time=08:00:00",
                   f"--job-name={run}"]
            deps = [str(job) for job in a.afterok]
            if arm in ("B", "C"):
                deps.extend(jobs[x] for x in ("A", "E") if x in jobs)
                if a.phase == "abc" and name + "_E" in active:
                    deps.append(active[name + "_E"])
            if deps:
                cmd.extend(["--dependency=afterok:" + ":".join(dict.fromkeys(deps)), "--kill-on-invalid-dep=yes"])
            cmd.extend(["--wrap", "bash data_mixing/pilot_arm.sh --slurm"])
            if a.dry_run:
                jobs[arm] = "JOB_" + arm
                print(f"{arm} {shlex.join(cmd)}")
            else:
                response = subprocess.check_output(cmd, env=dict(env, PILOT_ARM=arm, RUN=run), text=True)
                jobs[arm] = response.strip().split(";")[0]
                with (work / "jobs.tsv").open("a") as ledger:
                    ledger.write(f"{arm}\t{jobs[arm]}\t{run}\n")
                print(f"{arm} submitted {jobs[arm]}: {run}", flush=True)


if __name__ == "__main__":
    main()
