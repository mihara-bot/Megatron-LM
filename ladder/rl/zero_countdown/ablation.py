"""Matched 500-step reward ablation. Both rewards operate on the identical ordered pairs."""

import json
import math
import os
import sys
from pathlib import Path

from ladder.rl import run_zero_rl as pilot
from ladder.rl.zero_countdown import (
    EPOCH_STEPS,
    FIXED_T,
    GROUP_SIZE,
    PROMPTS,
    SAMPLES,
    pretrain_key,
)
from ladder.rl.zero_countdown.calibration import paired_smoke
from ladder.rl.zero_countdown.data import EXCLUSIONS, prepare
from ladder.rl.zero_countdown.metrics import read_samples
from ladder.rl.zero_countdown.report import comparison, visits
from ladder.rl.zero_countdown.worker import check_evaluation, evaluate, export_model, train
from ladder.rl.zero_entropy import write_table

STEPS = (0, 100, 250, EPOCH_STEPS)
ARMS = {
    "A": {"base": "d0", "design": "contrastive"},
    "B": {"base": "d0", "design": "paired"},
    "C": {"base": "r002", "design": "contrastive"},
    "D": {"base": "r002", "design": "paired"},
}
PAIRS = (("B", "A"), ("D", "C"), ("C", "A"), ("D", "B"))
WORKER = '"$VENV/bin/python" -m ladder.rl.zero_countdown.ablation'


def jobs(out_root, qos, phase, seed):
    """Allow a completed AB comparison to be extended without replacing its base draws."""

    def job(label, parents, action, gpus, hours, arm=None, **extra):
        env = dict(CD_REVERSE="0", CD_LONG="0", RL_STEPS=str(STEPS[-1]), SEED=str(seed))
        if arm:
            spec = ARMS[arm]
            env.update(CD_ARM=arm, CD_DESIGN=spec["design"])
            env.update(pilot.start(pretrain_key(spec["base"]), out_root))
        env.update(extra)
        return pilot.stage(label, parents, action, gpus, hours, qos, worker=WORKER, **env)

    yield job("prepare", [], "prepare", 0, 1)
    yield job("probe", ["prepare"], "probe", 1, 2, "A")
    for arm in "AB":
        yield job(
            "smoke-" + arm,
            ["probe"],
            "smoke",
            1,
            1,
            arm,
            RL_STEPS="4",
            RL_PROMPTS="4",
            RL_EVAL_INTERVAL="4",
            RL_EVAL_PROMPTS="16",
            RL_SAVE_INTERVAL="4",
            RL_RETAIN_INTERVAL="8",
        )
    for pair, parent in [("AB", "prepare"), ("CD", "report-ab")]:
        base = "base-" + ARMS[pair[0]]["base"]
        yield job(base, [parent], "base", 1, 3, pair[0])
        for arm in pair:
            yield job(
                "train-" + arm,
                [base, "smoke-A", "smoke-B"],
                "train",
                4,
                12,
                arm,
                RL_SAVE_INTERVAL="50",
                RL_RETAIN_INTERVAL="50",
            )
            yield job("post-" + arm, ["train-" + arm], "post", 1, 6, arm)
        name = "report-ab" if pair == "AB" else "report-abcd"
        yield job(name, ["post-" + a for a in pair], name, 0, 2)
        if phase == "ab":
            break


def pool(data, design):
    """The two files differ only in the design field used by CDZeroAgent."""
    return data / f"{design}.json"


def get_pool(data, design):
    rows = json.loads(pool(data, design).read_text())
    reference = json.loads((data / "data.json").read_text())
    if rows != dict(reference, design=design) or len(rows["train"]) != STEPS[-1] * PROMPTS:
        raise ValueError("Mismatched reward, training order or validation split")
    return rows["train"]


def signal(rows, design):
    """Sum positive per-answer advantages before token weighting or clipping."""
    zero = other = total = 0.0
    for r in rows:
        hits = r["hits"]
        negative = r["swap_hits"] if design == "contrastive" else 0
        mean = (hits - negative) / GROUP_SIZE
        scale = math.sqrt((hits + negative) / GROUP_SIZE - mean**2) + 1e-4
        wrong = (GROUP_SIZE - hits - negative) * max(-mean, 0) / scale
        zero += wrong
        other += (hits - r["sum_hits"] - r["mul_add_hits"]) * (1 - mean) / scale
        total += wrong + hits * (1 - mean) / scale
    return dict(
        groups=len(rows),
        mixed=sum(r["mixed"] for r in rows),
        mixed_no_hit=sum(r["mixed"] and not r["hits"] for r in rows),
        mixed_steps=len({r["step"] for r in rows if r["mixed"]}),
        hits=sum(r["hits"] for r in rows),
        swap_hits=sum(r["swap_hits"] for r in rows),
        other_hits=sum(r["hits"] - r["sum_hits"] - r["mul_add_hits"] for r in rows),
        zero_positive_share=zero / total if total else None,
        other_positive_share=other / total if total else None,
    )


def score(root, runs, arms, out, out_root):
    data = root / "data"
    docs = list(map(json.loads, (data / "test.jsonl").read_text().splitlines()))
    draws, bases, positions, windows = {}, {}, [], []
    for arm in arms:
        base, design = ARMS[arm]["base"], ARMS[arm]["design"]
        run = runs / arm
        rows = list(visits(get_pool(data, design), run, design))
        positions.extend(rows)
        for step in STEPS:
            if not step and base in bases:
                draws[arm, FIXED_T, step] = bases[base]
                continue
            if step:
                model = run / "hf" / f"iter_{step}"
                dest = run / "test" / f"s{step}"
                stats = signal(rows[: step * PROMPTS], design)
                windows.append(dict(arm=arm, step=step, design=design, **stats))
            else:
                model = Path(pilot.start(pretrain_key(base), out_root)["BASE_MODEL"])
                dest = runs / base / "test" / "s0"
            check_evaluation(model, dest, FIXED_T, step)
            values = read_samples(dest / "countdown_test.jsonl", docs, "countdown_test", True)
            draws[arm, FIXED_T, step] = values
            if not step:
                bases[base] = values
    out.mkdir(exist_ok=True)
    comparison(docs, draws, dict.fromkeys(arms, FIXED_T), out, STEPS, pairs=PAIRS)
    write_table(out / "train_visits.csv", positions)
    write_table(out / "signal.csv", windows)


def main(stage):
    env = os.environ
    root, runs = Path(env["CD_STUDY"]), Path(env["CD_RUNS"])
    data = root / "data"
    study = json.loads((root / "study.json").read_text())
    if (
        study["reward_ablation"] != ARMS
        or runs != Path(env["OUT_ROOT"]) / "rlvr/zero_countdown" / root.name
        or study["steps"] != list(STEPS)
        or study["temperatures"] != [FIXED_T]
        or study["samples"] != SAMPLES
        or study["runs"] != str(runs)
        or study["data_root"] != env["DATA_ROOT"]
        or int(env["SEED"]) != study["seed"]
        or env["CD_REVERSE"] != "0"
        or env["RL_FILTER_GROUPS"] != "0"
        or env["RL_MARGIN"] != "0"
    ):
        raise ValueError("Reward ablation settings do not match study.json")
    if stage == "prepare":
        exclusions = [Path(env["DATA_ROOT"]) / "countdown" / n for n in EXCLUSIONS]
        prepare(data, exclusions, "paired", epochs=1)
        split = json.loads((data / "data.json").read_text())
        for design in ("paired", "contrastive"):
            pool(data, design).write_text(json.dumps(dict(split, design=design)))
            get_pool(data, design)
        return
    if stage in ("report-ab", "report-abcd"):
        arms = stage.split("-")[1].upper()
        out = root / ("results-ab" if arms == "AB" else "results")
        return score(root, runs, arms, out, Path(env["OUT_ROOT"]))

    arm = env["CD_ARM"]
    base, design = ARMS[arm]["base"], ARMS[arm]["design"]
    start = pilot.start(pretrain_key(base), Path(env["OUT_ROOT"]))
    if env["CD_DESIGN"] != design or any(env[k] != v for k, v in start.items()):
        raise ValueError(f"Wrong reward or starting checkpoint for {arm}")
    model, run = Path(env["BASE_MODEL"]), runs / arm
    if stage == "probe":
        dest = root / "probe"
        evaluate(data, model, dest, FIXED_T)
        docs = list(map(json.loads, (data / "probe.jsonl").read_text().splitlines()))
        draws = read_samples(dest / "countdown_probe.jsonl", docs, "countdown_probe", True)
        # Pick the same two high-signal pairs for the two smoke tests, using strict hits only.
        smoke = paired_smoke(docs, [d.metrics for d in draws], "paired", "mix8")
        for reward in ("paired", "contrastive"):
            (data / f"smoke-{reward}.json").write_text(json.dumps(dict(smoke, design=reward)))
    elif stage == "smoke":
        env["RL_DATA"] = str(data / f"smoke-{design}.json")
        train(runs / f"smoke-{arm}-{env['SLURM_JOB_ID']}", FIXED_T)
    elif stage == "base":
        evaluate(data, model, runs / base / "test" / "s0", FIXED_T, 0)
    elif stage == "train":
        get_pool(data, design)
        env["RL_DATA"] = str(pool(data, design))
        if int(env["RL_STEPS"]) != STEPS[-1] or int(env["RL_PROMPTS"]) != PROMPTS:
            raise ValueError("Unexpected training budget")
        train(run, FIXED_T)
    elif stage == "post":
        for step in reversed(STEPS[1:]):
            evaluate(data, export_model(run, step), run / "test" / f"s{step}", FIXED_T, step)
    else:
        raise ValueError(f"Unknown stage {stage}")


if __name__ == "__main__":
    main(sys.argv[1])
