"""Measure repeated and newly discovered solutions on the held-out split and training visits."""

import argparse
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from ladder.rl.zero_countdown import (
    ARMS,
    EPOCH_SIZE,
    FIXED_T,
    GROUP_SIZE,
    LONG_ARMS,
    PROMPTS,
    SAMPLES,
    STEPS,
)
from ladder.rl.zero_countdown.metrics import read_samples, target_control
from ladder.rl.zero_countdown.pairs import family
from ladder.rl.zero_entropy import write_table

PAIRS = (
    ("f005", "d0"),
    ("f002", "d0"),
    ("r005", "d0"),
    ("r002", "d0"),
    ("f005", "r005"),
    ("f002", "r002"),
)
HALF = SAMPLES // 2


def classes(solutions):
    return set(solutions) - {None}


def gains(anchor, initial, current, count):
    """Use disjoint draws for defining known solutions and estimating untrained resampling."""
    before, after = initial.solutions[HALF:], current.solutions[HALF:]
    old = sum(s in anchor for s in after) - sum(s in anchor for s in before)
    new_before, new_after = classes(before) - anchor, classes(after) - anchor
    discovered = int(bool(new_after)) - int(bool(new_before))
    return dict(
        replay1_gain=old / HALF if anchor else None,
        first32_gain=discovered if not anchor else None,
        second32_gain=discovered if len(anchor) == 1 and count == 2 else None,
        novel_classes32_gain=len(new_after) - len(new_before) if len(anchor) < count else None,
    )


def paired(docs, left, right):
    """Paired mean difference with block-clustered SE. Suppress CIs on sparse subsets."""
    active = [
        (d["block"], x - y) for d, x, y in zip(docs, left, right) if x is not None and y is not None
    ]
    if not active:
        return dict(n=0, blocks=0, diff=None, lo=None, hi=None)
    n = len(active)
    diff = sum(v for _, v in active) / n
    totals = defaultdict(float)
    for block, v in active:
        totals[block] += v - diff
    m = len(totals)
    lo, hi = None, None
    if m >= 20:
        se = math.sqrt(m / (m - 1) * sum(x * x for x in totals.values())) / n
        lo, hi = diff - 1.96 * se, diff + 1.96 * se
    return dict(n=n, blocks=m, diff=diff, lo=lo, hi=hi)


def outside_shortcuts(doc):
    """Fix the subset from all legal solutions before looking at the model's answers."""
    return all(family(c) not in ("sum", "mul_add") for c in doc["classes"])


def question(draw, base, anchor, doc):
    count = doc["num_solutions"]
    m = draw.metrics
    found = classes(draw.prefix(4096))
    stats = {
        k: m[k]
        for k in (
            "greedy",
            "swap1",
            "net1",
            "both_targets64",
            "pass1",
            "pass8",
            "pass16",
            "pass64",
            "distinct64",
            "box",
            "cut",
            "tokens",
            "nll",
        )
    }
    stats.update(
        greedy_net1=m["greedy"] - m["greedy_swap"],
        sum1=sum(family(s) == "sum" for s in draw.solutions if s) / SAMPLES,
        mul_add1=sum(family(s) == "mul_add" for s in draw.solutions if s) / SAMPLES,
        both64=m["both64"] if count == 2 else None,
        diversity=m["different_if_two_correct"] if count == 2 else None,
        pass4096=int(bool(found)),
        both4096=int(len(found) > 1) if count == 2 else None,
    )
    # Use the same question at the arm's own untrained checkpoint for all gains.
    for key in ("pass1", "pass8", "pass16", "pass64", "net1"):
        stats[key + "_gain"] = stats[key] - base.metrics[key]
    delta = gains(anchor, base, draw, count)
    stats.update(delta)
    other = outside_shortcuts(doc)
    stats.update({f"other_{k}": v if other else None for k, v in delta.items()})
    stats["other_pass64"] = m["pass64"] if other else None
    return stats


def contrasts(docs, vectors, base, current, step):
    for a, b in PAIRS:
        if a not in vectors or b not in vectors:
            continue
        for key in vectors[a][0]:
            if key in ("tokens", "nll"):
                continue
            for n in (0, 1, 2):
                values = [
                    [
                        r[key] if n in (0, d["num_solutions"]) else None
                        for d, r in zip(docs, vectors[arm])
                    ]
                    for arm in (a, b)
                ]
                yield dict(classes=n, left=a, right=b, metric=key, **paired(docs, *values))
        if step:
            # Stricter replay comparison: both models found the same class at step zero.
            common = [
                classes(x.solutions[:HALF]) & classes(y.solutions[:HALF])
                for x, y in zip(base[a], base[b])
            ]
            values = [
                [
                    gains(anchor, x, y, d["num_solutions"])["replay1_gain"]
                    for anchor, x, y, d in zip(common, base[arm], current[arm], docs)
                ]
                for arm in (a, b)
            ]
            yield dict(
                classes=0, left=a, right=b, metric="common_replay1_gain", **paired(docs, *values)
            )
            restricted = [
                [v if outside_shortcuts(d) else None for d, v in zip(docs, side)] for side in values
            ]
            yield dict(
                classes=0,
                left=a,
                right=b,
                metric="other_common_replay1_gain",
                **paired(docs, *restricted),
            )


def aggregate(rows):
    metrics = dict(
        questions=len(rows), entropy=sum(r["nll"] for r in rows) / sum(r["tokens"] for r in rows)
    )
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] is not None]
        metrics[key] = mean(values) if values else None
        metrics[key + "_n"] = len(values)
    return metrics


def comparison(docs, data, temps, output, steps=STEPS):
    by_question, summary, diffs, pools = [], [], [], []
    modes = ("fixed",) if set(temps.values()) == {FIXED_T} else ("fixed", "train")
    for mode in modes:
        temperature = {a: FIXED_T if mode == "fixed" else temps[a] for a in temps}
        base = {a: data[a, temperature[a], 0] for a in temps}
        anchors = []
        for i, doc in enumerate(docs):
            seen = set().union(*(classes(base[a][i].solutions[:HALF]) for a in temps))
            anchors.append(seen)
            pools.append(
                dict(
                    mode=mode,
                    index=i,
                    id=doc["id"],
                    block=doc["block"],
                    available=doc["num_solutions"],
                    seen=len(seen),
                    classes=json.dumps(sorted(seen)),
                )
            )
        for step in steps:
            current = {a: data[a, temperature[a], step] for a in temps}
            vectors = {}
            for arm, draws in current.items():
                label = dict(mode=mode, arm=arm, T=temperature[arm], step=step)
                vectors[arm] = []
                for i, doc in enumerate(docs):
                    count = doc["num_solutions"]
                    stats = question(draws[i], base[arm][i], anchors[i], doc)
                    vectors[arm].append(stats)
                    by_question.append(
                        dict(
                            **label,
                            index=i,
                            id=doc["id"],
                            block=doc["block"],
                            classes=count,
                            **stats,
                        )
                    )
                # A target-blind policy can score a positive net on one stratum alone.
                # Class zero keeps both targets of every pair in the same estimate.
                for n in (0, 1, 2):
                    rows = [r for d, r in zip(docs, vectors[arm]) if n in (0, d["num_solutions"])]
                    summary.append(dict(**label, classes=n, **aggregate(rows)))
            for row in contrasts(docs, vectors, base, current, step):
                diffs.append(dict(mode=mode, step=step, **row))
    for name, rows in (
        ("questions", by_question),
        ("summary", summary),
        ("paired", diffs),
        ("anchors", pools),
    ):
        write_table(output / f"{name}.csv", rows)


def visits(train, run, design="v1"):
    """Use the latest trace for replayed positions when resuming from a checkpoint."""
    seen = {}
    for path in sorted(run.glob("trace-*.jsonl"), key=lambda p: p.stat().st_mtime_ns):
        segment = defaultdict(list)
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break  # Interrupted write before a restart.
                pos, pid, sol, _, _, *extra = json.loads(line)
                if not 0 <= pos < len(train) or train[pos]["id"] != pid:
                    raise ValueError(f"Training order mismatch at {path}, position {pos}")
                if sol is not None and sol not in train[pos]["classes"]:
                    raise ValueError(f"Unknown solution at {path}, position {pos}")
                if design == "v1":
                    if extra:
                        raise ValueError(f"Unexpected paired trace in {path}")
                    swapped, reward = None, int(sol is not None)
                else:
                    swapped, reward = extra
                    expected = int(sol is not None) - int(swapped and design == "contrastive")
                    if (swapped and sol is not None) or reward != expected:
                        raise ValueError(f"Inconsistent paired reward at {path}, position {pos}")
                segment[pos].append((sol, swapped, reward))
        seen.update(segment)

    history = defaultdict(set)
    for pos, doc in enumerate(train):
        records = seen.get(pos, [])
        if len(records) != GROUP_SIZE:
            raise ValueError(
                f"{run} position {pos} has {len(records)} draws, expected {GROUP_SIZE}"
            )
        draws, swapped, rewards = zip(*records)
        pid = doc["id"]
        good, known = classes(draws), history[pid]
        hits = sum(x is not None for x in draws)
        count = len(doc["classes"])
        yield dict(
            arm=run.name,
            epoch=1 + pos // EPOCH_SIZE,
            position=pos,
            step=1 + pos // PROMPTS,
            id=pid,
            classes=count,
            hits=hits,
            mixed=int(len(set(rewards)) > 1),
            swap_hits=sum(swapped) if design != "v1" else None,
            sum_hits=sum(family(s) == "sum" for s in draws if s),
            mul_add_hits=sum(family(s) == "mul_add" for s in draws if s),
            reward=mean(rewards),
            prior=len(known),
            first=int(not known and bool(good)),
            new=len(good - known),
            replay=sum(x in known for x in draws) if known else None,
            second=int(bool(good - known)) if len(known) == 1 and count == 2 else None,
        )
        known.update(good)


def traces(train, runs, output, design="v1", arms=ARMS):
    groups = defaultdict(list)
    for arm in arms:
        for row in visits(train, runs / arm, design):
            groups[arm, row["epoch"]].append(row)
    epochs = []
    for (arm, epoch), rows in groups.items():
        old = [r["replay"] / GROUP_SIZE for r in rows if r["replay"] is not None]
        second = [r["second"] for r in rows if r["second"] is not None]
        net = None
        if design != "v1":
            net = mean(r["hits"] - r["swap_hits"] for r in rows) / GROUP_SIZE
        epochs.append(
            dict(
                arm=arm,
                epoch=epoch,
                groups=len(rows),
                incomplete=EPOCH_SIZE - len(rows),
                strict1=mean(r["hits"] for r in rows) / GROUP_SIZE,
                net1=net,
                reward=mean(r["reward"] for r in rows),
                sum_hits=sum(r["sum_hits"] for r in rows),
                mul_add_hits=sum(r["mul_add_hits"] for r in rows),
                mixed=mean(r["mixed"] for r in rows),
                mixed_steps=len({r["step"] for r in rows if r["mixed"]}),
                positive=sum(r["hits"] for r in rows),
                negative=sum(r["swap_hits"] for r in rows) if design == "contrastive" else 0,
                new_questions=sum(r["first"] for r in rows),
                new_classes=sum(r["new"] for r in rows),
                replay1=mean(old) if old else None,
                known_n=len(old),
                second8=mean(second) if second else None,
                second_n=len(second),
            )
        )
    write_table(output / "train_visits.csv", [r for rows in groups.values() for r in rows])
    write_table(output / "train_epochs.csv", epochs)


def report(data_dir, runs, output, plan=None):
    """Without a plan, score only the fixed-temperature baselines in the study."""
    docs = list(map(json.loads, (data_dir / "test.jsonl").read_text().splitlines()))
    output.mkdir(parents=True, exist_ok=True)
    manifest = data_dir.parent / "study.json"
    arms = json.loads(manifest.read_text())["arms"] if manifest.is_file() else ARMS
    temps = {a: FIXED_T for a in arms}
    steps = (0,)
    if plan is not None:
        settings = json.loads(plan.read_text())
        selected = settings["arms"]
        steps = settings.get("steps", STEPS)
        dataset = json.loads((data_dir / "data.json").read_text())
        design = settings.get("design", "v1")
        if dataset.get("design", "v1") != design:
            raise ValueError("Countdown design does not match the plan")
        if set(selected) not in (set(ARMS), set(LONG_ARMS)) or (
            manifest.is_file() and set(selected) != set(arms)
        ):
            raise ValueError("Incomplete or unknown arm set in Countdown plan")
        temps = {a: entry["T"] for a, entry in selected.items()}
    data = {}
    for arm in temps:
        for t, step in product(sorted({FIXED_T, temps[arm]}), steps):
            folder = runs / arm / "test" / f"s{step}" / f"T{t}"
            meta = json.loads((folder / "summary.json").read_text())
            if (meta["num_samples"], meta["temperature"], meta["seed"]) != (
                SAMPLES,
                t,
                5678 + step,
            ):
                raise ValueError(f"Unexpected sampling settings in {folder}")
            data[arm, t, step] = read_samples(
                folder / "countdown_test.jsonl", docs, "countdown_test", True
            )
    controls = [target_control(a, docs, data[a, FIXED_T, 0], FIXED_T) for a in temps]
    write_table(output / "baseline.csv", controls)
    if plan is not None:
        comparison(docs, data, temps, output, steps)
        length = steps[-1] * PROMPTS
        if len(dataset["train"]) < length:
            raise ValueError("Too few training prompts for the requested checkpoints")
        traces(dataset["train"][:length], runs, output, design, temps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data-dir", "runs", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--plan", type=Path, help="Omit for fixed-temperature baselines only")
    report(**vars(parser.parse_args()))
