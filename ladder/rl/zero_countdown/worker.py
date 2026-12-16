"""Slurm workers for ladder.rl.run_zero_countdown. Run from the Megatron checkout."""

import json
import os
import subprocess
import sys
from pathlib import Path

from ladder.rl.zero_countdown import (
    EPOCH_STEPS,
    FIXED_T,
    GROUP_SIZE,
    LONG_ARMS,
    SAMPLES,
    STEPS,
    TEMPERATURES,
    checkpoints,
    diagnostic,
)
from ladder.rl.zero_countdown.calibration import collect
from ladder.rl.zero_countdown.data import EXCLUSIONS, prepare
from ladder.rl.zero_countdown.report import report


def evaluation_settings(temperature, step):
    probe = step is None
    split = "probe" if probe else "test"
    greedy = not probe or temperature == FIXED_T
    seed = 1234 if probe else 5678 + step
    return split, greedy, seed


def evaluate(data, model, dest, temperature, step=None):
    split, greedy, seed = evaluation_settings(temperature, step)
    task = "countdown_" + split
    summary = dest / "summary.json"
    if not summary.exists():
        cmd = [
            "bash",
            "ladder/sft/eval/run_isolated.sh",
            os.environ["VLLM_PYTHON"],
            "ladder/sft/eval/eval_vllm.py",
            "--model",
            str(model),
            "--data-root",
            str(data),
            "--config",
            str(data / f"{split}.yaml"),
            "--tasks",
            task,
            "--output-dir",
            str(dest),
            "--temperature",
            str(temperature),
            "--seed",
            str(seed),
            "--num-samples",
            str(SAMPLES),
            "--top-p",
            "1",
            "--sampling-logprobs",
            "--token-stats",
            "--countdown-diagnostics",
            "--resume",
            "--chunk-problems",
            "32",
        ]
        if not greedy:
            cmd.append("--no-greedy")
        subprocess.run(cmd, check=True)
    check_evaluation(model, dest, temperature, step)


def check_evaluation(model, dest, temperature, step):
    """Validate cached completions before either evaluation or offline scoring reuses them."""
    split, greedy, seed = evaluation_settings(temperature, step)
    task = "countdown_" + split
    summary = dest / "summary.json"
    meta = json.loads(summary.read_text())
    expected = dict(
        model=str(model.resolve()),
        tasks=[task],
        num_samples=SAMPLES,
        temperature=temperature,
        top_p=1,
        greedy=greedy,
        seed=seed,
        token_stats=True,
        logprobs_mode="processed_logprobs",
    )
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"{summary}: expected {key}={value}, got {meta.get(key)}")
    with (dest / f"{task}.jsonl").open() as stream:
        if sum(1 for _ in stream) != (256 if split == "probe" else 512) * (SAMPLES + int(greedy)):
            raise ValueError(f"Incomplete evaluation in {dest}")


def train(run, temperature):
    env = os.environ
    ckpt = Path(env["INIT_CKPT"]) / "latest_checkpointed_iteration.txt"
    if ckpt.read_text().strip() != env["INIT_ITER"]:
        raise ValueError(f"Unexpected starting step in {ckpt}")
    env["RL_RUN_DIR"] = str(run)
    env.update(MASTER_ADDR="localhost", NNODES="1", NODE_RANK="0")
    subprocess.run(
        ["bash", "ladder/rl/train_countdown.sh", "--policy-temperature", str(temperature)],
        check=True,
    )
    if env.get("DRY_RUN") != "1":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ladder.rl.check_countdown_run",
                str(run),
                env["RL_STEPS"],
                env["RL_EVAL_INTERVAL"],
                "--env-id",
                "cd_zero",
                "--rollouts-per-step",
                str(int(env["RL_PROMPTS"]) * GROUP_SIZE),
            ],
            check=True,
        )


def main(stage):
    env = os.environ
    design = env.get("CD_DESIGN", "v1")
    root, runs = Path(env["CD_STUDY"]), Path(env["CD_RUNS"])
    data, plan = root / "data", root / "plan.json"
    long_run = env.get("CD_LONG") == "1"
    balanced = root / "balanced"
    if long_run:
        study = json.loads((root / "study.json").read_text())
        schedule = list(checkpoints(design, study["steps"][-1], long_run=True))
        if (
            study["steps"] != schedule
            or study["design"] != design
            or set(study["arms"]) != set(LONG_ARMS)
            or study["balanced"]["test_sha256"] != diagnostic.TEST_SHA256
            or (stage != "smoke" and int(env["RL_STEPS"]) != schedule[-1])
            or (stage == "train" and int(env["SEED"]) != study["seed"])
        ):
            raise ValueError("Long-run settings do not match study.json")
    if stage == "prepare":
        exclusions = [Path(env["DATA_ROOT"]) / "countdown" / n for n in EXCLUSIONS]
        if not long_run:
            return prepare(data, exclusions, design)
        splits = prepare(data, exclusions, design, epochs=schedule[-1] // EPOCH_STEPS)
        diagnostic.prepare(balanced / "data", exclusions, paired_splits=splits)
        (balanced / "study.json").write_text(json.dumps(study["balanced"], indent=2))
        return
    if stage == "collect":
        return collect(root, design, int(env["RL_STEPS"]), long_run=long_run)
    if stage == "smoke":
        env["RL_DATA"] = str(data / "smoke.json")
        return train(runs / ("smoke-" + env["SLURM_JOB_ID"]), 0.5 if design == "v1" else FIXED_T)

    if stage in ("report", "train", "post"):
        settings = json.loads(plan.read_text())
        if settings.get("design", "v1") != design:
            raise ValueError("Countdown design does not match the plan")
        if long_run and (settings["steps"] != schedule or set(settings["arms"]) != set(LONG_ARMS)):
            raise ValueError("Long-run plan does not match study.json")
    if stage == "report":
        report(data, runs, root / "results", plan)
        if long_run:
            diagnostic.report(balanced, study["balanced"]["models"])
        return

    arm = env["CD_ARM"]
    run, base = runs / arm, Path(env["BASE_MODEL"])
    if stage == "scan":
        for t in TEMPERATURES if design == "v1" else (FIXED_T,):
            evaluate(data, base, root / "scan" / arm / f"T{t}", t)
        return
    if stage == "train":
        return train(run, settings["arms"][arm]["T"])
    if stage not in ("base", "post"):
        raise ValueError(f"Unknown stage {stage}")

    # Score the endpoint first, then retained checkpoints. Reuse the existing base evaluation.
    steps = (0,)
    temperature = FIXED_T
    if stage == "post":
        temperature = settings["arms"][arm]["T"]
        retained = settings.get("steps", STEPS)
        steps = (0, retained[-1], *retained[1:-1])
    if long_run:
        diagnostic.load_test(balanced / "data")
    for step in steps:
        model = base
        if step:
            model = run / "hf" / f"iter_{step}"
            if not all((model / n).is_file() for n in ("model.safetensors", "export_meta.json")):
                export = dict(
                    env,
                    ITER=str(step),
                    CKPT=str(run / "ckpt"),
                    OUT=str(model),
                    MASTER_PORT=str(20000 + int(env["SLURM_JOB_ID"]) % 20000),
                )
                subprocess.run(["bash", "ladder/export/export_hf.sh"], env=export, check=True)
        for t in dict.fromkeys((FIXED_T, temperature)):
            evaluate(data, model, run / "test" / f"s{step}" / f"T{t}", t, step)
        if long_run:
            dest = balanced / "answers" / arm / f"s{step}"
            evaluate(balanced / "data", model, dest, FIXED_T, step)


if __name__ == "__main__":
    main(sys.argv[1])
