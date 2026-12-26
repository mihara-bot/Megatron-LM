"""Plan one phase at a time. Only --submit calls Slurm, with no automatic next phase."""

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

from ladder.DAHC.ticket import experiment as exp

HERE = Path("ladder/DAHC/ticket")


def plan(args):
    frozen = args.stage in ("p0", "p1", "p1-mean")
    families = args.family or (list(exp.LR) if frozen else ["llama3"])
    widths = args.width or ([4, 3] if frozen else [4])
    arms = args.arm or (["probe"] if frozen else exp.ARMS[args.stage])
    if not frozen and not set(arms).issubset(exp.ARMS[args.stage]):
        raise ValueError(f"Expected arms from {exp.ARMS[args.stage]}")
    if frozen and args.arm:
        raise ValueError("P0/P1 select sites internally")
    for family in families:
        seeds = args.seed or ([1234] if frozen and family == "qwen3" else exp.SEEDS)
        for width in widths:
            for seed in seeds:
                for arm in arms:
                    tag = exp.key(family, width, seed)
                    root = args.root
                    if frozen:
                        if args.smoke:
                            root = root / "smoke"
                        name = f"ht-{args.stage}-{tag}" + ("-smoke" if args.smoke else "")
                        target = root / "probe" / tag / args.stage / "results.json"
                        cmd = [
                            "--qos=polaris_idle",
                            "--requeue",
                            "-N1",
                            "--ntasks=1",
                            "--gpus-per-node=1",
                            "--cpus-per-task=8",
                            "--mem=48G",
                            "--time=04:00:00",
                            str(HERE / "frozen.sh"),
                            args.stage,
                            family,
                            str(width),
                            str(seed),
                            "--root",
                            str(root),
                        ]
                        if args.smoke:
                            cmd.append("--smoke")
                    else:
                        budget = "smoke" if args.smoke else str(args.budget)
                        name = f"ht-{tag}-{arm}-{budget}"
                        target = root / "train" / name / "done"
                        cmd = [
                            "--qos=polaris_std_zhuangxinlin",
                            "-N2",
                            "--time="
                            + (
                                "00:40:00"
                                if args.smoke
                                else "36:00:00" if args.budget == 100 else "16:00:00"
                            ),
                            "ladder/launch/chain.sbatch",
                            family,
                            str(width),
                            str(seed),
                            arm,
                            budget,
                            str(root),
                        ]
                    yield (
                        name,
                        target,
                        [
                            "sbatch",
                            "--parsable",
                            "-A",
                            "polaris",
                            "-p",
                            "polaris",
                            "-J",
                            name,
                            "--output=logs/%x-%j.out",
                            "--open-mode=append",
                            *cmd,
                        ],
                        family,
                        width,
                        seed,
                        arm,
                    )


def prepare(args, job, *, write=True):
    name, target, _, family, width, seed, arm = job
    if arm == "probe":
        if not (
            Path.home() / "ckpts/runs" / exp.export_dir(family, width, seed) / "model.safetensors"
        ).is_file():
            raise FileNotFoundError(f"Missing HF export for {name}")
        prior = {"p1": "p0", "p1-mean": "p1"}.get(args.stage)
        if prior and not (target.parents[1] / prior / "results.json").is_file():
            raise ValueError(f"Complete {prior.upper()} first: {name}")
        return
    source = getattr(args, "probe_root", None) or args.root
    spec = exp.training_spec(source, family, width, seed, arm)
    directory = target.parent
    path = directory / "ticket.json"
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError(f"Ticket changed for {name}, use a new root")
    else:
        if target.exists() or (directory / "runs").exists():
            raise ValueError(f"Refusing to resume without the original ticket: {name}")
        if write:
            directory.mkdir(parents=True, exist_ok=True)
            with path.open("x") as f:
                json.dump(spec, f, allow_nan=False, sort_keys=True)
    return spec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("p0", "p1", "p1-mean", "p2", "p3"))
    p.add_argument("--family", choices=exp.LR, nargs="+")
    p.add_argument("--width", type=int, choices=[3, 4], nargs="+")
    p.add_argument("--seed", type=int, choices=exp.SEEDS, nargs="+")
    p.add_argument("--arm", nargs="+")
    p.add_argument("--budget", type=int, choices=[20, 50, 100], default=20)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--root", type=Path, default=Path.home() / "runs/hres_ticket_v1")
    p.add_argument(
        "--probe-root", type=Path, help="P2/P3 source containing probe/ (default: --root)"
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument(
        "--check",
        action="store_true",
        help="Validate all training tickets locally without writing or contacting Slurm",
    )
    args = p.parse_args()
    args.root = args.root.resolve()
    if args.stage not in exp.ARMS and (args.probe_root or args.check):
        p.error("--probe-root and --check apply only to P2/P3")
    if args.probe_root:
        args.probe_root = args.probe_root.resolve()
    if any(c.isspace() for c in str(args.root)):
        p.error("Training EXTRA_ARGS requires a path without whitespace")
    os.chdir(Path(__file__).resolve().parents[3])
    jobs = list(plan(args))
    if len({j[0] for j in jobs}) != len(jobs):
        p.error("Duplicate jobs")
    env = dict(os.environ, CHAIN=str(HERE / "train.sh"))
    env.pop("DRY_RUN", None)
    if args.check:
        for job in jobs:
            spec = prepare(args, job, write=False)
            print(f"{job[0]}  mode={spec['mode']}  teacher={spec['teacher'] or '-'}")
        print(f"Checked {len(jobs)} jobs. No files written or jobs submitted.")
        return
    if not args.submit:
        for name, _, cmd, *_ in jobs:
            print(f"CHAIN={env['CHAIN']} {shlex.join(cmd)}")
        return
    queue = subprocess.check_output(
        ["squeue", "-h", "-u", os.environ["USER"], "-o", "%j"], text=True
    ).splitlines()
    pending = []
    for job in jobs:
        name, target = job[:2]
        if name in queue or target.exists():
            if args.stage in exp.ARMS:
                if not (target.parent / "ticket.json").is_file():
                    raise ValueError(f"Queued or complete job has no ticket in this root: {name}")
                prepare(args, job, write=False)
            print(f"Queued or complete: {name}")
            continue
        prepare(args, job)
        pending.append(job)
    Path("logs").mkdir(exist_ok=True)
    args.root.mkdir(parents=True, exist_ok=True)
    for name, target, cmd, *_ in pending:
        job_env = env.copy()
        if args.stage in exp.ARMS:
            job_env["TICKET_SHA256"] = exp.digest(target.parent / "ticket.json")
        jobid = subprocess.check_output(cmd, text=True, env=job_env).strip()
        print(name, jobid, flush=True)
        with (args.root / "jobs.tsv").open("a") as f:
            print(jobid, args.stage, name, shlex.join(cmd), sep="\t", file=f)


if __name__ == "__main__":
    main()
