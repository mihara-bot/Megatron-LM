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
    REVERSE_ARMS,
    SAMPLES,
    STEPS,
    TEMPERATURES,
    checkpoints,
    diagnostic,
    pretrain_key,
    reverse_settings,
)
from ladder.rl.zero_countdown.calibration import collect
from ladder.rl.zero_countdown.data import EXCLUSIONS, prepare, write_eval_split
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


def prepare_long(data, exclusions, schedule, study):
    """Write both prompt variants from the very same splits, including the frozen test."""
    splits = prepare(data, exclusions, study["design"], epochs=schedule[-1] // EPOCH_STEPS)
    balanced = data.parent / "balanced"
    diagnostic.prepare(balanced / "data", exclusions, paired_splits=splits)
    (balanced / "study.json").write_text(json.dumps(study["balanced"], indent=2))
    if "reverse" in study:
        for name, rows in zip(("probe", "test"), splits[1:]):
            write_eval_split(data / "three_numbers", name, rows, three_numbers=True)
        native = balanced / "three_numbers"
        write_eval_split(
            native / "data", "test", diagnostic.load_test(balanced / "data"), three_numbers=True
        )
        arm = "r005_3num"
        config = dict(
            study["balanced"],
            models={arm: study["balanced"]["models"][arm]},
            temperature=REVERSE_ARMS[arm].temperature,
            three_numbers=True,
        )
        (native / "study.json").write_text(json.dumps(config, indent=2))


def export_model(run, step):
    env = os.environ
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
    return model


def main(stage):
    env = os.environ
    design = env.get("CD_DESIGN", "v1")
    root, runs = Path(env["CD_STUDY"]), Path(env["CD_RUNS"])
    data, plan = root / "data", root / "plan.json"
    long_run = env.get("CD_LONG") == "1"
    reverse = env.get("CD_REVERSE") == "1"
    if reverse and (not long_run or design != "contrastive"):
        raise ValueError("Expected the long contrastive schedule for Reverse")
    balanced = root / "balanced"
    native = balanced / "three_numbers"
    if long_run:
        study = json.loads((root / "study.json").read_text())
        schedule = list(checkpoints(design, study["steps"][-1], long_run=True))
        arms = REVERSE_ARMS if reverse else LONG_ARMS
        if (
            study["steps"] != schedule
            or study["design"] != design
            or set(study["arms"]) != set(arms)
            or study.get("reverse") != (reverse_settings() if reverse else None)
            or study["balanced"]["test_sha256"] != diagnostic.TEST_SHA256
            or (stage != "smoke" and int(env["RL_STEPS"]) != schedule[-1])
            or (stage == "train" and int(env["SEED"]) != study["seed"])
        ):
            raise ValueError("Long-run settings do not match study.json")
        if reverse:
            if study["arms"] != {a: pretrain_key(a) for a in arms} or study["runs"] != str(runs):
                raise ValueError("Reverse checkpoints do not match study.json")
            if stage in ("scan", "base", "smoke", "train", "post"):
                arm = env["CD_ARM"]
                if env["BASE_MODEL"] != study["balanced"]["models"][arm]["0"]:
                    raise ValueError("Wrong pretrained model for Reverse arm")
    if stage == "prepare":
        exclusions = [Path(env["DATA_ROOT"]) / "countdown" / n for n in EXCLUSIONS]
        if not long_run:
            return prepare(data, exclusions, design)
        return prepare_long(data, exclusions, schedule, study)
    if stage == "collect":
        return collect(root, design, int(env["RL_STEPS"]), long_run=long_run, reverse=reverse)
    if stage == "smoke":
        env["RL_DATA"] = str(data / "smoke.json")
        return train(runs / ("smoke-" + env["SLURM_JOB_ID"]), 0.5 if design == "v1" else FIXED_T)

    if stage in ("report", "train", "post"):
        settings = json.loads(plan.read_text())
        if settings.get("design", "v1") != design:
            raise ValueError("Countdown design does not match the plan")
        if long_run and (settings["steps"] != schedule or set(settings["arms"]) != set(arms)):
            raise ValueError("Long-run plan does not match study.json")
        if reverse and (
            settings.get("reverse") != study["reverse"]
            or any(settings["arms"][a]["T"] != spec.temperature for a, spec in REVERSE_ARMS.items())
        ):
            raise ValueError("Reverse plan does not match study.json")
    if stage == "report":
        report(data, runs, root / "results", plan)
        if long_run:
            diagnostic.report(balanced, study["balanced"]["models"])
        if reverse:
            config = json.loads((native / "study.json").read_text())
            diagnostic.report(native, config["models"], temperature=config["temperature"])
        return

    arm = env["CD_ARM"]
    spec = REVERSE_ARMS[arm] if reverse else None
    train_data = data / "three_numbers" if spec and spec.three_numbers else data
    run, base = runs / arm, Path(env["BASE_MODEL"])
    if stage == "scan":
        temperatures = TEMPERATURES if design == "v1" else (FIXED_T,)
        for t in spec.scan_temperatures if spec else temperatures:
            evaluate(train_data, base, root / "scan" / arm / f"T{t}", t)
        return
    if stage == "train":
        return train(run, settings["arms"][arm]["T"])
    if stage not in ("base", "post"):
        raise ValueError(f"Unknown stage {stage}")

    # Score the endpoint first, then retained checkpoints. Reuse the existing base evaluation.
    steps = (0,)
    temperature = spec.temperature if spec else FIXED_T
    if stage == "post":
        temperature = settings["arms"][arm]["T"]
        retained = settings.get("steps", STEPS)
        steps = (0, retained[-1], *retained[1:-1])
    if long_run:
        diagnostic.load_test(balanced / "data")
    if spec and spec.three_numbers:
        diagnostic.load_test(native / "data")
    for step in steps:
        model = export_model(run, step) if step else base
        for t in dict.fromkeys((FIXED_T, temperature)):
            eval_data = data if t == FIXED_T else train_data
            evaluate(eval_data, model, run / "test" / f"s{step}" / f"T{t}", t, step)
        if long_run:
            dest = balanced / "answers" / arm / f"s{step}"
            evaluate(balanced / "data", model, dest, FIXED_T, step)
        if spec and spec.three_numbers:
            dest = native / "answers" / arm / f"s{step}"
            evaluate(native / "data", model, dest, temperature, step)


if __name__ == "__main__":
    main(sys.argv[1])
