"""Preview or submit R2 SFN Countdown Zero-RL experiments on Polaris."""

import argparse
import json
import os
import re
from pathlib import Path

from ladder.margin.run_r2_margin_matrix import submit_jobs
from ladder.rl import run_zero_rl as pilot
from ladder.rl.run_zero_countdown_diagnostic import study_settings
from ladder.rl.zero_countdown import (
    ARMS,
    DESIGNS,
    EPOCH_STEPS,
    FIXED_T,
    LONG_ARMS,
    PAIRED_STEPS,
    PROMPTS,
    REVERSE_ARMS,
    SAMPLES,
    STEPS,
    TEMPERATURES,
    ablation,
    checkpoints,
    pretrain_key,
    reverse_settings,
)
from ladder.rl.zero_countdown.data import EXCLUSIONS

LOGS = pilot.REPO / "logs/zero_countdown"
WORKER = '"$VENV/bin/python" -m ladder.rl.zero_countdown.worker'


def environment(study, runs, out_root, data_root):
    env = pilot.environment(STEPS[-1], out_root, data_root)
    env.update(
        PYTHONPATH=os.pathsep.join((str(pilot.REPO), env["RL_EXTRA"])),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        CD_STUDY=str(study),
        CD_RUNS=str(runs),
        RL_ENV_CONFIG="ladder/rl/zero_countdown/agent.yaml",
        RL_DATA=str(study / "data/data.json"),
        RL_PRESET="cdzero",
        RL_FILTER_GROUPS="0",
        RL_PROMPTS=str(PROMPTS),
        RL_EVAL_INTERVAL="100",
        RL_RETAIN_INTERVAL="500",
        NUM_SAMPLES=str(SAMPLES),
        EVAL_TASK="countdown_test",
    )
    return env


def jobs(out_root, qos, design="v1", steps=STEPS[-1], *, long_run=False, seed=1234, reverse=False):
    if reverse and (not long_run or design != "contrastive"):
        raise ValueError("Reverse experiments require the long contrastive schedule")
    arms = REVERSE_ARMS if reverse else LONG_ARMS if long_run else ARMS
    smoke_arm = "r005_valid" if reverse else "d0"
    checkpoints(design, steps, long_run=long_run)

    def stage(action, parents, gpus, hours, arm=None, **overrides):
        label = action
        overrides["CD_DESIGN"] = design
        overrides["CD_LONG"] = str(int(long_run))
        overrides["CD_REVERSE"] = str(int(reverse))
        overrides.setdefault("RL_STEPS", str(steps))
        if action == "train":
            overrides["SEED"] = str(seed)
            if design != "v1":
                overrides["RL_RETAIN_INTERVAL"] = str(EPOCH_STEPS if long_run else PAIRED_STEPS[1])
        if arm:
            label += "-" + arm
            overrides.update(CD_ARM=arm, **pilot.start(pretrain_key(arm), out_root))
        return pilot.stage(label, parents, action, gpus, hours, qos, worker=WORKER, **overrides)

    yield stage("prepare", [], 0, 1)
    for arm in arms:
        yield stage("scan", ["prepare"], 1, 3, arm)
        yield stage("base", ["prepare"], 1, 3, arm)
    yield stage("collect", ["scan-" + a for a in arms], 0, 1)
    yield stage(
        "smoke",
        ["collect"],
        1,
        1,
        smoke_arm,
        RL_STEPS="4",
        RL_PROMPTS="4",
        RL_EVAL_INTERVAL="4",
        RL_EVAL_PROMPTS="16",
        RL_SAVE_INTERVAL="4",
        RL_RETAIN_INTERVAL="8",
    )
    for arm in arms:
        yield stage("train", ["smoke-" + smoke_arm, "base-" + arm], 4, 24, arm)
        hours = 12 if reverse and REVERSE_ARMS[arm].three_numbers else 6
        yield stage("post", ["train-" + arm], 1, hours, arm)
    yield stage("report", ["post-" + a for a in arms], 0, 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name", help="Separate logs and checkpoints per study, defaults to design"
    )
    parser.add_argument(
        "--design",
        choices=DESIGNS,
        help="Defaults to contrastive for --long, otherwise v1. Paired uses binary rewards.",
    )
    parser.add_argument(
        "--long",
        action="store_true",
        help="Compare d0, f005 and r005 on both test sets after every epoch",
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="Run the three Reverse experiments (implies --long, defaults to 4000 steps)",
    )
    parser.add_argument(
        "--reward-ablation",
        choices=("ab", "abcd"),
        help="500-step signed vs binary comparison. AB uses d0, ABCD adds r002 after AB.",
    )
    parser.add_argument("--steps", type=int, choices=(500, 2000, 4000))
    parser.add_argument("--seed", type=int, default=1234, help="Shared GRPO seed (default 1234)")
    parser.add_argument("--qos", default="polaris_std_zhuangxinlin")
    parser.add_argument("--out-root", type=Path, default=pilot.ROOT / "ckpts")
    parser.add_argument("--data-root", type=Path, default=pilot.ROOT / "data")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.seed < 2**31:
        parser.error("Use a positive 31-bit seed")
    phase = args.reward_ablation
    if phase:
        if args.long or args.reverse or args.design or args.steps not in (None, EPOCH_STEPS):
            parser.error("--reward-ablation fixes both rewards and 500 steps; omit other modes")
        args.steps = EPOCH_STEPS
    args.long = args.long or args.reverse
    args.steps = args.steps or (4000 if args.reverse else STEPS[-1])
    args.design = args.design or ("contrastive" if args.long else "v1")
    if args.reverse and args.design != "contrastive":
        parser.error("--reverse requires --design contrastive")
    arms = REVERSE_ARMS if args.reverse else LONG_ARMS if args.long else ARMS
    if phase:
        arms = ("d0",) if phase == "ab" else ("d0", "r002")
        schedule = ablation.STEPS
    else:
        try:
            schedule = checkpoints(args.design, args.steps, long_run=args.long)
        except ValueError as error:
            parser.error(str(error))
    if args.name is None:
        if phase:
            args.name = "reward-ablation-500"
        elif args.reverse:
            args.name = f"reverse-{args.steps}"
        elif args.long:
            args.name = f"{args.design}-long-{args.steps}"
        else:
            args.name = args.design if args.steps == STEPS[-1] else f"{args.design}-{args.steps}"
        if args.seed != 1234:
            args.name += f"-seed{args.seed}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Invalid study name")
    out_root, data_root = args.out_root.resolve(), args.data_root.resolve()
    study = LOGS / args.name
    runs = out_root / "rlvr/zero_countdown" / args.name
    if phase:
        graph = list(ablation.jobs(out_root, args.qos, phase, args.seed))
        print(f"{study}  {phase.upper()}  seed={args.seed}  T={FIXED_T}  steps={schedule}")
    else:
        graph = list(
            jobs(
                out_root,
                args.qos,
                args.design,
                args.steps,
                long_run=args.long,
                seed=args.seed,
                reverse=args.reverse,
            )
        )
    if args.long:
        print(f"{study}  seed={args.seed}  test + balanced at steps {schedule}")
    if args.reverse:
        print(json.dumps(reverse_settings(), indent=2))
    for label, parents, overrides, options in graph:
        print(label, ",".join(parents) or "-", overrides, " ".join(options), sep="\t")
    if not args.submit:
        return

    env = environment(study, runs, out_root, data_root)
    inputs = [data_root / "countdown" / name for name in EXCLUSIONS]
    inputs.extend([Path(env["VENV"]) / "bin/python", Path(env["VLLM_PYTHON"])])
    for arm in arms:
        start = pilot.start(pretrain_key(arm), out_root)
        ckpt = Path(start["INIT_CKPT"]) / "latest_checkpointed_iteration.txt"
        if not ckpt.is_file() or ckpt.read_text().strip() != start["INIT_ITER"]:
            parser.error(f"Expected pretraining step {start['INIT_ITER']} in {ckpt}")
        inputs.extend(
            Path(start["BASE_MODEL"]) / name
            for name in ("config.json", "model.safetensors", "tokenizer.json")
        )
    for path in inputs:
        if not path.is_file():
            parser.error(f"Missing input {path}")

    manifest = study / "study.json"
    settings = dict(
        data_root=str(data_root),
        runs=str(runs),
        arms={a: pretrain_key(a) for a in arms},
        temperatures=list(TEMPERATURES),
        steps=list(schedule),
        samples=SAMPLES,
    )
    if args.design != "v1":
        settings.update(design=args.design, temperatures=[FIXED_T])
    if args.long or args.seed != 1234:
        settings["seed"] = args.seed
    if args.long:
        settings["balanced"] = study_settings(arms, out_root, runs, data_root, schedule)
    if args.reverse:
        settings.update(reverse=reverse_settings(), temperatures=[0.5, FIXED_T])
    if phase:
        # Both launch phases use one immutable study so extending AB reuses its job journal.
        settings.update(
            arms={a: pretrain_key(a) for a in ("d0", "r002")},
            reward_ablation=ablation.ARMS,
            temperatures=[FIXED_T],
            seed=args.seed,
        )
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            parser.error("Study inputs changed. Choose a new --name")
    else:
        if runs.exists() or (study / "jobs.tsv").exists():
            parser.error("Run directory already in use. Choose a new --name")
        study.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(settings, indent=2))
    os.chdir(pilot.REPO)
    submit_jobs(graph, env, study, f"cdz-{args.name}-", retry_failed=args.retry_failed)


if __name__ == "__main__":
    main()
