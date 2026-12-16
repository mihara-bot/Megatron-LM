"""Balanced a*b+c diagnostic on disjoint Countdown problems with a single exact solution."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path
from tempfile import TemporaryDirectory

from ladder.rl.zero_countdown import FIXED_T, REVERSE_ARMS, SAMPLES
from ladder.rl.zero_countdown.data import RESERVED, build_splits, official_keys, write_eval_split
from ladder.rl.zero_countdown.metrics import partners, read_samples
from ladder.rl.zero_countdown.report import PAIRS, paired
from ladder.rl.zero_entropy import write_table
from ladder.sft.countdown.countdown_solver import solve

BLOCKS = 128
# Pin the December 16 set. Reusing a study with different questions would corrupt comparisons.
TEST_SHA256 = "21098c04cfce2b0fe7cd0ef3389ca7ab9b98d64ea39e22f11b28a35ebb01cff2"


def exclude_triples(paths, paired_splits=None):
    """Exclude the full operand triple, including other targets and permutations."""
    held = official_keys(paths)
    excluded = RESERVED | {nums for nums, _ in held if len(nums) == 3}
    if paired_splits is None:
        paired_splits = build_splits(held, "contrastive")
    for splits in (build_splits(held, "v1"), paired_splits):
        for split in splits:
            excluded.update(tuple(sorted(d["nums"])) for d in split)
    return excluded


def widths(nums):
    return tuple(len(str(n)) for n in nums)


def candidates(excluded, max_number, max_target):
    """Index pairs by (target solved by the ordered formula, alternate target)."""
    available = defaultdict(list)
    for nums in combinations(range(2, max_number + 1), 3):
        if nums in excluded:
            continue
        possible = sorted(
            (a * b + c, (a, b, c))
            for a, b, c in permutations(nums)
            if a < b and 10 <= a * b + c <= max_target and a * b + c not in nums
        )
        if not possible:
            continue
        solutions = {}
        for target in range(10, max_target + 1):
            if target in nums:
                continue
            codes = solve(nums, target)
            if len(codes) == 1 and codes.keys() == solve(nums, target, integer=False).keys():
                solutions[target] = next(iter(codes))
        for correct, ordered in possible:
            if correct not in solutions:
                continue
            for other, code in solutions.items():
                if other != correct:
                    available[correct, other].append((ordered, solutions[correct], code))
    return available


def balanced_problems(excluded, blocks=BLOCKS, max_number=64, max_target=96):
    """Reverse the formula's target rank at identical target values and operand widths."""
    rng = random.Random(20261216)
    pool = candidates(excluded, max_number, max_target)
    edges = [
        (hi, lo, x, y)
        for (hi, lo), items in pool.items()
        if hi > lo
        for x in items
        for y in pool.get((lo, hi), ())
        if sorted(x[0]) != sorted(y[0]) and widths(x[0]) == widths(y[0])
    ]
    rng.shuffle(edges)
    selected, used, freq = [], set(), Counter()
    for cap in (4, 6, 8, 16, blocks):
        for hi, lo, x, y in edges:
            if len(selected) == blocks:
                break
            nx, ny = tuple(sorted(x[0])), tuple(sorted(y[0]))
            if nx in used or ny in used or max(freq[hi], freq[lo]) >= cap:
                continue
            selected.append((hi, lo, x, y))
            used.update((nx, ny))
            freq.update((hi, lo))
    if len(selected) != blocks:
        raise ValueError(f"Found only {len(selected)} of {blocks} balanced blocks")
    rows = []
    for block, (hi, lo, x, y) in enumerate(selected):
        flip = rng.random() < 0.5
        for ((a, b, c), formula, alt), target, other in ((x, hi, lo), (y, lo, hi)):
            if flip:
                a, b = b, a
            for goal, code in ((target, formula), (other, alt)):
                rows.append(
                    dict(
                        id=str(len(rows)),
                        block=block,
                        nums=[a, b, c],
                        target=goal,
                        num_solutions=1,
                        classes=[code],
                    )
                )
    rng.shuffle(rows)
    return rows


def prepare(output, exclusions, *, paired_splits=None, three_numbers=False):
    if (output / "test.jsonl").exists():
        load_test(output)
    excluded = exclude_triples(exclusions, paired_splits)
    rows = balanced_problems(excluded)
    # Validate regenerated questions before replacing any existing study inputs.
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        write_eval_split(staging, "test", rows, three_numbers=three_numbers)
        load_test(staging)
        for name in ("test.jsonl", "test.yaml"):
            (staging / name).replace(output / name)


def load_test(data):
    raw = (data / "test.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEST_SHA256:
        raise ValueError(f"Expected the frozen 512-question multiply-add diagnostic in {data}")
    return list(map(json.loads, raw.splitlines()))


def block_scores(docs, rows, *, decompose=False):
    """Estimate ordered-formula selection on matched prompts, separately by target rank."""
    if len(docs) != len(rows):
        raise ValueError("Expected one score per diagnostic question")
    twins = partners(docs)
    by_block = defaultdict(dict)
    for i, doc in enumerate(docs):
        a, b, c = doc["nums"]
        if doc["num_solutions"] != 1 or len(doc["classes"]) != 1:
            raise ValueError("Formula attribution requires single-solution questions")
        if a * b + c != doc["target"]:
            continue
        j = twins[i]
        if docs[j]["block"] != doc["block"]:
            raise ValueError("The two targets must be in the same block")
        rank = "larger" if doc["target"] > docs[j]["target"] else "smaller"
        block = by_block[doc["block"]]
        if rank in block:
            raise ValueError(f"Duplicate {rank} formula target in block {doc['block']}")
        block[rank] = (i, j)

    scores = []
    for block, pair in sorted(by_block.items()):
        if set(pair) != {"larger", "smaller"}:
            raise ValueError(f"Missing reversed formula target in block {block}")
        (hi, lo), (lo2, hi2) = pair["larger"], pair["smaller"]
        if (
            docs[hi]["target"] != docs[hi2]["target"]
            or docs[lo]["target"] != docs[lo2]["target"]
            or widths(docs[hi]["nums"]) != widths(docs[hi2]["nums"])
        ):
            raise ValueError(f"Unmatched targets or operand widths in block {block}")
        result = dict(block=block)
        for rank, (i, j) in pair.items():
            # The alternate prompt's swap_hits solve i. Its own hits solve a different goal.
            direct = rows[i]["hits"] / SAMPLES
            false = rows[j]["swap_hits"] / SAMPLES
            result[rank] = direct - false
            result[f"{rank}_on_target"] = direct
            result[f"{rank}_off_target"] = false
        result["balanced"] = (result["larger"] + result["smaller"]) / 2
        result["greedy_balanced"] = (
            sum(rows[i]["greedy"] - rows[j]["greedy_swap"] for i, j in pair.values()) / 2
        )
        result["pass1"] = sum(rows[i]["hits"] for i in (hi, lo, lo2, hi2)) / (4 * SAMPLES)
        if decompose:
            # Each formula solves exactly one target in a pair. Its pass@1 contribution
            # is on/2, of which (on+off)/4 remains after randomly assigning the targets.
            on = (result["larger_on_target"] + result["smaller_on_target"]) / 2
            off = (result["larger_off_target"] + result["smaller_off_target"]) / 2
            result.update(
                valid1=sum(rows[i]["valid1"] for i in (hi, lo, lo2, hi2)) / 4,
                on_target=on,
                off_target=off,
                formula_frequency_part=(on + off) / 4,
                formula_selection_part=(on - off) / 4,
                other_pass1_part=result["pass1"] - on / 2,
            )
        scores.append(result)
    if not scores or len(scores) * 4 != len(docs):
        raise ValueError("Every block must contain two complete pairs")
    return scores


def summarize(scores, step=500):
    """Report levels, within-arm changes and between-arm differences of changes."""
    for arm, (before, after) in scores.items():
        for metric in before[0]:
            if metric == "block":
                continue
            initial = [r[metric] for r in before]
            final = [r[metric] for r in after]
            zeros = [0.0] * len(before)
            comparisons = [
                ("0", "", initial, zeros),
                (str(step), "", final, zeros),
                ("change", "", final, initial),
            ]
            for left, right in PAIRS:
                if left == arm and right in scores:
                    x, y = scores[right]
                    comparisons.append(
                        (
                            "change_vs",
                            right,
                            [b - a for a, b in zip(initial, final)],
                            [b[metric] - a[metric] for a, b in zip(x, y)],
                        )
                    )
            for label, control, x, y in comparisons:
                result = paired(before, x, y)
                yield dict(
                    arm=arm,
                    control=control,
                    comparison=label,
                    metric=metric,
                    blocks=result["blocks"],
                    estimate_pp=100 * result["diff"],
                    lo_pp=None if result["lo"] is None else 100 * result["lo"],
                    hi_pp=None if result["hi"] is None else 100 * result["hi"],
                )


def report(study, models, *, temperature=FIXED_T, control=None, output=None):
    """Regrade stored samples and retain pairings across arms and checkpoints."""
    from ladder.rl.zero_countdown.worker import check_evaluation

    docs = load_test(study / "data")
    sources = {a: study / "answers" / a for a in models}
    if control is not None:
        load_test(control / "data")
        ref = json.loads((control / "study.json").read_text())
        models = {**models, "r005_control": ref["models"]["r005"]}
        sources["r005_control"] = control / "answers/r005"
    steps = sorted(map(int, next(iter(models.values()))))
    if len(steps) < 2 or steps[0] != 0:
        raise ValueError("Expected base and at least one RL checkpoint")
    scores = {}
    detail = []
    for arm, checkpoints in models.items():
        if sorted(map(int, checkpoints)) != steps:
            raise ValueError(f"Checkpoint schedule mismatch for {arm}")
        scores[arm] = {}
        for step in steps:
            dest = sources[arm] / f"s{step}"
            check_evaluation(Path(checkpoints[str(step)]), dest, temperature, step)
            draws = read_samples(dest / "countdown_test.jsonl", docs, "countdown_test", True)
            values = block_scores(docs, [d.metrics for d in draws], decompose=len(steps) > 2)
            scores[arm][step] = values
            detail.extend(dict(arm=arm, step=step, **row) for row in values)
    summary = []
    for step in steps[1:]:
        comparison = {arm: (values[0], values[step]) for arm, values in scores.items()}
        for row in summarize(comparison, step):
            # Keep the historical two-checkpoint output compatible with the pilot.
            if len(steps) > 2:
                base = row["comparison"] == "0"
                if base and step != steps[1]:
                    continue
                row = dict(step=0 if base else step, **row)
            summary.append(row)
    output = output or study / "results"
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "blocks.csv", detail)
    write_table(output / "summary.csv", summary)


def main(argv=None):
    from ladder.rl.zero_countdown.worker import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "evaluate", "report"))
    parser.add_argument("--study", type=Path, default=os.environ.get("CD_STUDY"))
    parser.add_argument("--exclude", type=Path, nargs="+")
    parser.add_argument("--arm")
    args = parser.parse_args(argv)
    if args.study is None:
        parser.error("Supply --study or CD_STUDY")
    data = args.study / "data"
    if args.action == "prepare" and args.exclude:
        return prepare(data, args.exclude)
    settings = json.loads((args.study / "study.json").read_text())
    three_numbers = settings.get("three_numbers", False)
    temperature = REVERSE_ARMS["r005_3num"].temperature if three_numbers else FIXED_T
    expected = dict(test_sha256=TEST_SHA256, samples=SAMPLES, temperature=temperature)
    for key, value in expected.items():
        if settings.get(key) != value:
            parser.error(f"Expected {key}={value} in {args.study / 'study.json'}")
    if args.action == "prepare":
        return prepare(data, [Path(p) for p in settings["exclusions"]], three_numbers=three_numbers)
    if args.action == "report":
        return report(args.study, settings["models"], temperature=temperature)
    if args.arm not in settings["models"]:
        parser.error("Select an arm in the study with --arm")
    load_test(data)
    for step in sorted(map(int, settings["models"][args.arm])):
        model = Path(settings["models"][args.arm][str(step)])
        dest = args.study / "answers" / args.arm / f"s{step}"
        evaluate(data, model, dest, temperature, step)


if __name__ == "__main__":
    main()
