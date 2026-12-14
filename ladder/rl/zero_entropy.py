"""Workers for run_zero_entropy. All temperatures are selected on GSM8K training prompts only."""

import csv
import itertools
import json
import math
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from ladder.rl.run_zero_entropy import ARMS
from ladder.rl.run_zero_rl import start
from ladder.rl.zero_phase0_report import mixed_fraction, pass_at_k
from ladder.sft.eval.math_grader import _last_number, grade_gsm8k

SCAN_TASK = "gsm8k_train_fewshot"
TEST_TASK = "gsm8k_fewshot"
PAIR_TASK = "paired_arithmetic"
CONFIG = Path("ladder/sft/eval/math_passk.yaml")
EVAL_TEMPS = (0.7, 1.0)
SCAN_N, SCAN_K = 1024, 64
TEST_K = 16


def pairs():
    """Reproduce the 200 arithmetic pairs of Polaris job 9469, including their row order."""
    rng = random.Random(20261214)
    for template in range(5):
        answers = list(range(21, 101))
        rng.shuffle(answers)
        for j in range(40):
            u, v, w = rng.randrange(5, 16), rng.randrange(2, 5), rng.randrange(2, 5)
            for z in answers[2 * j : 2 * j + 2]:
                if template == 0:
                    q = (
                        f"A bus has {z+u-v} passengers. At the next stop {u} passengers get off and {v} get on. "
                        "How many passengers are on the bus now?"
                    )
                elif template == 1:
                    q = (
                        f"A store had {z-v*w} notebooks. It received {v} boxes of {w} notebooks each. "
                        "How many notebooks does the store have now?"
                    )
                elif template == 2:
                    q = (
                        f"Sam has {z*v+w} stickers. He keeps {w} and divides the rest equally among {v} friends. "
                        "How many stickers does each friend get?"
                    )
                elif template == 3:
                    q = (
                        f"An orchard produced {z+u+v} apples. A shop bought {u} of them and a cafe bought {v} more. "
                        "How many apples remain?"
                    )
                else:
                    q = (
                        f"Ari starts with {z+v*w} dollars and buys {v} tickets at {w} dollars each. "
                        "How many dollars does Ari have left?"
                    )
                yield dict(question=q, answer=str(z), template=template, pair=40 * template + j)


def prepare_control(root, pool):
    import yaml

    docs = list(pairs())
    known = {r["question"] for split in pool.values() for r in split}
    questions = {r["question"] for r in docs}
    if len(questions) != 400 or known.intersection(questions):
        raise ValueError("duplicate arithmetic prompt or overlap with GSM8K")
    path = root / "pairs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in docs))
    config = yaml.safe_load(CONFIG.read_text())
    test = config["tasks"][TEST_TASK]
    config["tasks"] = {
        TEST_TASK: test,
        PAIR_TASK: dict(test, path=str(path.resolve()), expected_size=400),
    }
    (root / "tasks.yaml").write_text(yaml.safe_dump(config))


def write_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def validate_summary(path, temperature, scan, model=None):
    summary = json.loads((path / "summary.json").read_text())
    expected = dict(
        temperature=temperature,
        top_p=1,
        seed=1234,
        greedy=not scan,
        tasks=[SCAN_TASK] if scan else [TEST_TASK, PAIR_TASK],
        num_samples=SCAN_K if scan else TEST_K,
        max_problems=SCAN_N if scan else 0,
        token_stats=True,
        logprobs_mode="processed_logprobs",
    )
    if model is not None:
        expected["model"] = str(Path(model).resolve())
    for k, value in expected.items():
        if summary.get(k) != value:
            raise ValueError(f"{path}: expected {k}={value}, got {summary.get(k)}")


def evaluate(root, model, dest, temperature, scan=False):
    if not (dest / "summary.json").is_file():
        tasks = [SCAN_TASK] if scan else [TEST_TASK, PAIR_TASK]
        command = [
            "bash",
            "ladder/sft/eval/run_isolated.sh",
            os.environ["VLLM_PYTHON"],
            "ladder/sft/eval/eval_vllm.py",
            "--model",
            str(Path(model).resolve()),
            "--config",
            str(CONFIG if scan else root / "tasks.yaml"),
            "--data-root",
            os.environ["DATA_ROOT"],
            "--output-dir",
            str(dest),
            "--tasks",
            *tasks,
            "--num-samples",
            str(SCAN_K if scan else TEST_K),
            "--max-problems",
            str(SCAN_N if scan else 0),
            "--temperature",
            str(temperature),
            "--top-p",
            "1",
            "--seed",
            "1234",
            "--token-stats",
            "--sampling-logprobs",
            "--resume",
        ]
        if scan:
            command.append("--no-greedy")
        print("+", *command, flush=True)
        subprocess.run(command, check=True)
    validate_summary(dest, temperature, scan, model)


def measurements(path, task, n, k, frequencies=None, docs=None):
    """Accumulate strict metrics in one pass, keeping only per-question counts and numeric predictions."""
    scan = task == SCAN_TASK
    hits = [0] * n
    greedy = [0] * n
    predicted = [set() for _ in range(n)]
    golds = [None] * n
    seen = set()
    first_sample = 0 if scan else -1
    top = {x for x, _ in frequencies.most_common(10)} if frequencies else set()
    tokens = forks = boxed = cut = common = swapped = 0
    nll = 0.0
    with (path / f"{task}.jsonl").open() as stream:
        for row in map(json.loads, stream):
            i, j = row["index"], row["sample"]
            if row["task"] != task or not 0 <= i < n or not first_sample <= j < k or (i, j) in seen:
                raise ValueError(f"{path}: invalid or duplicate {task} answer {(i, j)}")
            seen.add((i, j))
            gold = row["gold"]
            if golds[i] not in (None, gold) or (docs and gold != docs[i]["answer"]):
                raise ValueError(f"{path}: inconsistent gold at {i}")
            golds[i] = gold
            ok = int(row["boxed"] and row["correct"])
            if j == -1:
                greedy[i] = ok
                continue
            hits[i] += ok
            stats = row["token_stats"]
            tokens += stats["n"]
            nll += stats["nll"]
            forks += stats["fork"]
            cut += row["finish_reason"] == "length"
            if row["boxed"]:
                boxed += 1
                number = _last_number(row["extracted"])
                if number is not None:
                    predicted[i].add(number)
                    common += number in top
                if docs:
                    swapped += grade_gsm8k(row["text"], docs[i ^ 1]["answer"])["correct"]
    if len(seen) != n * (k - first_sample) or tokens <= 0 or not math.isfinite(nll):
        raise ValueError(f"{path}: incomplete or invalid {task} samples")
    # Sampled -log p_T is a Monte Carlo estimate of conditional entropy, pooled over generated tokens.
    result = dict(
        entropy=nll / tokens,
        fork=forks / tokens,
        mean_tokens=tokens / (n * k),
        boxed=boxed / (n * k),
        cut=cut / (n * k),
        distinct_numbers=mean(map(len, predicted)),
        strict1=sum(hits) / (n * k),
        strict8=mean(pass_at_k(k, h, 8) for h in hits),
        strict16=mean(pass_at_k(k, h, 16) for h in hits),
    )
    if scan:
        mix8 = mean(mixed_fraction(k, h, 8) for h in hits)
        result.update(
            mix8=mix8,
            strict64=mean(h > 0 for h in hits),
            tokens_per_useful_group=8 * result["mean_tokens"] / mix8 if mix8 else math.inf,
        )
        return result
    rare = [i for i, answer in enumerate(golds) if frequencies[_last_number(answer)] <= 10]
    result.update(
        greedy=sum(greedy) / n,
        top10=common / (n * k),
        rare_n=len(rare),
        rare1=mean(hits[i] / k for i in rare) if rare else None,
        rare16=mean(hits[i] > 0 for i in rare) if rare else None,
        both16=None,
        both_greedy=None,
        swapped1=None,
        net1=None,
    )
    if docs:

        def both(counts):
            return mean(a > 0 and b > 0 for a, b in zip(counts[::2], counts[1::2]))

        result.update(
            both16=both(hits),
            both_greedy=both(greedy),
            swapped1=swapped / (n * k),
            net1=(sum(hits) - swapped) / (n * k),
        )
    return result


def collect(root, pool):
    rows = []
    grid = json.loads((root / "study.json").read_text())["grid"]
    for arm, temp in itertools.product(ARMS, grid):
        path = root / "scan" / arm / f"T{temp}"
        model = start(arm, Path(os.environ["OUT_ROOT"]))["BASE_MODEL"]
        validate_summary(path, temp, True, model)
        metrics = measurements(path, SCAN_TASK, SCAN_N, SCAN_K)
        rows.append(dict(arm=arm, temperature=temp, **metrics))
    prepare_control(root, pool)
    write_table(root / "scan.csv", rows)


def report(case, pool):
    plan = json.loads((case / "plan.json").read_text())
    frequencies = Counter(_last_number(r["answer"]) for r in pool["train"])
    docs = list(pairs())
    rows = []
    for arm, train_t in plan["temperatures"].items():
        for stage, temp in itertools.product(("base", "final"), sorted({*EVAL_TEMPS, train_t})):
            path = case / arm / stage / f"T{temp}"
            validate_summary(path, temp, False)
            for task, control in ((TEST_TASK, None), (PAIR_TASK, docs)):
                metrics = measurements(
                    path, task, len(control or pool["validation"]), TEST_K, frequencies, control
                )
                rows.append(
                    dict(
                        arm=arm,
                        step=0 if stage == "base" else plan["steps"],
                        train_temperature=train_t,
                        eval_temperature=temp,
                        task=task,
                        **metrics,
                    )
                )
    write_table(case / "comparison.csv", rows)


def main():
    env = os.environ
    root = Path(env["ZT_ROOT"])
    case = root / env["ZT_PHASE"]
    action = sys.argv[1]
    if action in ("collect", "report"):
        pool = json.loads(Path(env["RL_DATA"]).read_text())
        if action == "collect":
            collect(root, pool)
        else:
            report(case, pool)
    elif action == "scan":
        temp = float(env["ZT_SCAN_T"])
        evaluate(root, env["BASE_MODEL"], case / env["ZT_ARM"] / f"T{temp}", temp, scan=True)
    elif action in ("base", "final"):
        for temp in sorted({*EVAL_TEMPS, float(env["ZT_TRAIN_T"])}):
            evaluate(root, sys.argv[2], case / env["ZT_ARM"] / action / f"T{temp}", temp)
    else:
        raise ValueError(f"unknown action {action}")


if __name__ == "__main__":
    main()
