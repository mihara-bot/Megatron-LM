"""Slurm workers for ladder.rl.run_zero_countdown. Run from the Megatron checkout."""

import json
import os
import subprocess
import sys
from pathlib import Path

from ladder.rl.zero_countdown import FIXED_T, GROUP_SIZE, SAMPLES, STEPS, TEMPERATURES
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
    if stage == "prepare":
        return prepare(data, [Path(env["DATA_ROOT"]) / "countdown" / n for n in EXCLUSIONS], design)
    if stage == "collect":
        return collect(root, design, int(env["RL_STEPS"]))
    if stage == "report":
        return report(data, runs, root / "results", plan)
    if stage == "smoke":
        env["RL_DATA"] = str(data / "smoke.json")
        return train(runs / ("smoke-" + env["SLURM_JOB_ID"]), 0.5 if design == "v1" else FIXED_T)

    arm = env["CD_ARM"]
    run, base = runs / arm, Path(env["BASE_MODEL"])
    if stage == "scan":
        for t in TEMPERATURES if design == "v1" else (FIXED_T,):
            evaluate(data, base, root / "scan" / arm / f"T{t}", t)
        return
    if stage == "base":
        return evaluate(data, base, run / "test/s0" / f"T{FIXED_T}", FIXED_T, 0)

    settings = json.loads(plan.read_text())
    if settings.get("design", "v1") != design:
        raise ValueError("Countdown design does not match the plan")
    temperature = settings["arms"][arm]["T"]
    if stage == "train":
        return train(run, temperature)
    if stage != "post":
        raise ValueError(f"Unknown stage {stage}")

    # Score the endpoint first, then retained checkpoints. Reuse the existing base evaluation.
    steps = settings.get("steps", STEPS)
    for step in (0, steps[-1], *steps[1:-1]):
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


if __name__ == "__main__":
    main(sys.argv[1])
