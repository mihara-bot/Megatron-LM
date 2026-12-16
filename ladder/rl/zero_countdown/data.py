"""Build disjoint Countdown train, temperature probe and matched test problems."""

import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import yaml

from ladder.rl.zero_countdown import DESIGNS, EPOCH_SIZE, MAX_NEW_TOKENS, SAMPLES
from ladder.rl.zero_countdown.pairs import paired_training
from ladder.sft.countdown.countdown_solver import solve
from ladder.sft.countdown.make_countdown_sft import CONFIG, key

EXCLUSIONS = ("test_tinyzero_1024.jsonl", "test_multi_1024.jsonl")
# Reserve the triples used by the original experiment.
RESERVED = {(3, 5, 7), (2, 3, 6)}


def task_template(*, three_numbers=False):
    """Keep the original first example and replace only the four-number demonstration."""
    task = yaml.safe_load(Path(CONFIG).read_text())["tasks"]["countdown"]
    if three_numbers:
        marker = "\n\nProblem:\n"
        intro, first, second, query = task["prompt_template"].split(marker)
        if "[8, 3, 6, 2]" not in second:
            raise ValueError("Expected the original four-number Countdown demonstration")
        # Both example triples are already excluded by RESERVED. Keep a failed attempt.
        example = (
            task["problem_template"].replace("{nums}", "[6, 3, 2]").replace("{target}", "24")
            + "\n\nSolution:\nWe need to combine 6, 3 and 2, each exactly once, to get 24.\n"
            "Trying 6 * 3 = 18 and 18 + 2 = 20 misses the target, so that does not work.\n"
            "Instead, 6 + 2 = 8 and 8 * 3 = 24. So (6 + 2) * 3 = 24, "
            "and every number is used once.\n\nThe final equation is \\boxed{(6 + 2) * 3}."
        )
        task["prompt_template"] = marker.join((intro, first, example, query))
    return task


def candidates(held, reserved, max_number, max_target):
    for nums in combinations(range(2, max_number + 1), 3):
        if nums in reserved:
            continue
        goals = {1: [], 2: []}
        for target in range(2, max_target + 1):
            if target in nums or (nums, target) in held:
                continue
            count = len(solve(nums, target))
            if count in goals:
                goals[count].append(target)
        yield nums, goals


def matched(pool, rng, blocks):
    """Pair targets in both directions so the two strata have identical target histograms."""
    options = defaultdict(list)
    for nums, goals in pool:
        if not goals[2]:
            continue
        # Require exactly the same number of classes with rational intermediate values.
        for count, targets in goals.items():
            goals[count] = [t for t in targets if len(solve(nums, t, integer=False)) == count]
        for one in goals[1]:
            for two in goals[2]:
                options[one, two].append(nums)
    edges = [
        (a, b, x, y)
        for (a, b), triples in options.items()
        if a < b
        for x in triples
        for y in options.get((b, a), [])
        if x != y
    ]
    rng.shuffle(edges)
    selected, used, frequency = [], set(), Counter()
    for cap in (4, 6, 10, 128):
        for a, b, x, y in edges:
            if len(selected) == blocks:
                break
            if x in used or y in used or max(frequency[a], frequency[b]) >= cap:
                continue
            used.update((x, y))
            selected.append((a, b, x, y))
            frequency.update((a, b))
    if len(selected) != blocks:
        raise ValueError(f"Only found {len(selected)} of {blocks} matched blocks")
    rows = []
    for block, (a, b, x, y) in enumerate(selected):
        for triple, one, two in ((x, a, b), (y, b, a)):
            nums = list(triple)
            rng.shuffle(nums)
            for count, target in ((1, one), (2, two)):
                classes = sorted(solve(nums, target, integer=False))
                rows.append(
                    dict(
                        id=str(len(rows)),
                        block=block,
                        nums=nums,
                        target=target,
                        num_solutions=count,
                        classes=classes,
                    )
                )
    rng.shuffle(rows)
    return rows


def training(pool, rng):
    """Four passes through the same 7,750 single-solution and 250 two-solution problems."""
    sizes = {1: 31, 2: 1}
    batches = EPOCH_SIZE // sum(sizes.values())
    available = {1: [], 2: []}
    for nums, goals in pool:
        for count, targets in goals.items():
            available[count].extend((nums, t) for t in targets)

    picks = {1: [], 2: []}
    for count, size in sizes.items():
        rng.shuffle(available[count])
        for nums, target in available[count]:
            classes = sorted(solve(nums, target, integer=False))
            if len(classes) != count:
                continue
            arr = list(nums)
            rng.shuffle(arr)
            picks[count].append(
                dict(id=f"{count}-{len(picks[count])}", nums=arr, target=target, classes=classes)
            )
            if len(picks[count]) == size * batches:
                break
        else:
            raise ValueError(f"Too few training problems with {count} solutions")

    train = []
    for _ in range(4):
        for problems in picks.values():
            rng.shuffle(problems)
        for i in range(batches):
            batch = [
                row for n, size in sizes.items() for row in picks[n][i * size : (i + 1) * size]
            ]
            rng.shuffle(batch)
            train.extend(batch)
    return train


def official_keys(exclusions):
    held = set()
    total = 0
    for path in exclusions:
        for row in map(json.loads, path.read_text().splitlines()):
            held.add(key(row["nums"], row["target"]))
            total += 1
    # Three entries in the multi-solution set repeat a sorted (numbers, target) key.
    if total != 2 * 1024 or len(held) < 2045:
        raise ValueError("Expected both 1,024-problem Countdown evaluation sets")
    return held


def build_splits(held, design, *, epochs=4):
    """Reproduce a study's deterministic splits without writing any run files."""
    if design not in DESIGNS:
        raise ValueError(f"Unknown Countdown design {design}")
    reserved = RESERVED.copy()
    rng = random.Random(121530)
    probe = matched(candidates(held, reserved, 18, 40), random.Random(20261215), 64)
    reserved.update(tuple(sorted(d["nums"])) for d in probe)
    test = matched(candidates(held, reserved, 32, 64), rng, 128)
    reserved.update(tuple(sorted(d["nums"])) for d in test)
    if design == "v1":
        train = training(candidates(held, reserved, 32, 64), rng)
    else:
        train = paired_training(candidates(held, reserved, 64, 96), rng, epochs=epochs)
    return train, probe, test


def write_eval_split(output, name, rows, *, three_numbers=False):
    """Write problems and the corresponding few-shot vLLM evaluation config."""
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}.jsonl").write_text("".join(json.dumps(d) + "\n" for d in rows))
    task = task_template(three_numbers=three_numbers)
    task.update(
        path="{data_root}/" + name + ".jsonl",
        expected_size=len(rows),
        max_new_tokens=MAX_NEW_TOKENS,
    )
    config = dict(
        tasks={f"countdown_{name}": task},
        sampling=dict(top_p=1, seed=1234),
        greedy=True,
        num_samples=SAMPLES,
    )
    (output / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def prepare(output, exclusions, design="v1", *, epochs=4):
    train, probe, test = build_splits(official_keys(exclusions), design, epochs=epochs)
    write_eval_split(output, "probe", probe)
    write_eval_split(output, "test", test)
    dataset = dict(train=train, validation=probe)
    if design != "v1":
        dataset["design"] = design
    (output / "data.json").write_text(json.dumps(dataset))
    return train, probe, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    parser.add_argument("--design", choices=DESIGNS, default="v1")
    args = parser.parse_args()
    prepare(args.output, args.exclude, args.design)
