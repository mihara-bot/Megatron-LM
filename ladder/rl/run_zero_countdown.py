"""Preview or submit the five-arm R2 SFN Countdown Zero-RL experiment on Polaris."""

import argparse
import json
import os
import re
from pathlib import Path

from ladder.margin.run_r2_margin_matrix import submit_jobs
from ladder.rl import run_zero_rl as pilot
from ladder.rl.zero_countdown import (
    ARMS,
    DESIGNS,
    FIXED_T,
    PAIRED_STEPS,
    PROMPTS,
    SAMPLES,
    STEPS,
    TEMPERATURES,
    checkpoints,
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


def jobs(out_root, qos, design="v1", steps=STEPS[-1]):
    def stage(action, parents, gpus, hours, arm=None, **overrides):
        label = action
        overrides["CD_DESIGN"] = design
        overrides.setdefault("RL_STEPS", str(steps))
        if design != "v1" and action == "train":
            overrides["RL_RETAIN_INTERVAL"] = str(PAIRED_STEPS[1])
        if arm:
            label += "-" + arm
            overrides.update(CD_ARM=arm, **pilot.start(ARMS[arm], out_root))
        return pilot.stage(label, parents, action, gpus, hours, qos, worker=WORKER, **overrides)

    yield stage("prepare", [], 0, 1)
    for arm in ARMS:
        yield stage("scan", ["prepare"], 1, 3, arm)
        yield stage("base", ["prepare"], 1, 3, arm)
    yield stage("collect", ["scan-" + a for a in ARMS], 0, 1)
    yield stage(
        "smoke",
        ["collect"],
        1,
        1,
        "d0",
        RL_STEPS="4",
        RL_PROMPTS="4",
        RL_EVAL_INTERVAL="4",
        RL_EVAL_PROMPTS="16",
        RL_SAVE_INTERVAL="4",
        RL_RETAIN_INTERVAL="8",
    )
    for arm in ARMS:
        yield stage("train", ["smoke-d0", "base-" + arm], 4, 24, arm)
        yield stage("post", ["train-" + arm], 1, 6, arm)
    yield stage("report", ["post-" + a for a in ARMS], 0, 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name", help="Separate logs and checkpoints per study, defaults to design"
    )
    parser.add_argument(
        "--design",
        choices=DESIGNS,
        default="v1",
        help="v1 reproduces the pilot, paired uses strict rewards, contrastive penalizes swaps",
    )
    parser.add_argument("--steps", type=int, choices=(500, 2000), default=STEPS[-1])
    parser.add_argument("--qos", default="polaris_std_zhuangxinlin")
    parser.add_argument("--out-root", type=Path, default=pilot.ROOT / "ckpts")
    parser.add_argument("--data-root", type=Path, default=pilot.ROOT / "data")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    try:
        schedule = checkpoints(args.design, args.steps)
    except ValueError as error:
        parser.error(str(error))
    if args.name is None:
        args.name = args.design if args.steps == STEPS[-1] else f"{args.design}-{args.steps}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Invalid study name")
    out_root, data_root = args.out_root.resolve(), args.data_root.resolve()
    study = LOGS / args.name
    runs = out_root / "rlvr/zero_countdown" / args.name
    graph = list(jobs(out_root, args.qos, args.design, args.steps))
    for label, parents, overrides, options in graph:
        print(label, ",".join(parents) or "-", overrides, " ".join(options), sep="\t")
    if not args.submit:
        return

    env = environment(study, runs, out_root, data_root)
    inputs = [data_root / "countdown" / name for name in EXCLUSIONS]
    inputs.extend([Path(env["VENV"]) / "bin/python", Path(env["VLLM_PYTHON"])])
    for arm in ARMS.values():
        start = pilot.start(arm, out_root)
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
        arms=ARMS,
        temperatures=list(TEMPERATURES),
        steps=list(schedule),
        samples=SAMPLES,
    )
    if args.design != "v1":
        settings.update(design=args.design, temperatures=[FIXED_T])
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
