"""Measure repeated and newly discovered solutions on the held-out split and training visits."""

import argparse
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from ladder.rl.zero_countdown import ARMS, EPOCH_SIZE, FIXED_T, GROUP_SIZE, PROMPTS, SAMPLES, STEPS
from ladder.rl.zero_countdown.metrics import read_samples, target_control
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


def question(draw, base, anchor, count):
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
            "pass64",
            "distinct64",
            "box",
            "cut",
            "tokens",
            "nll",
        )
    }
    stats.update(
        both64=m["both64"] if count == 2 else None,
        diversity=m["different_if_two_correct"] if count == 2 else None,
        pass4096=int(bool(found)),
        both4096=int(len(found) > 1) if count == 2 else None,
    )
    stats.update(gains(anchor, base, draw, count))
    return stats


def contrasts(docs, vectors, base, current, step):
    for a, b in PAIRS:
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


def aggregate(rows):
    metrics = dict(
        questions=len(rows), entropy=sum(r["nll"] for r in rows) / sum(r["tokens"] for r in rows)
    )
    for key in rows[0]:
        values = [r[key] for r in rows if r[key] is not None]
        metrics[key] = mean(values) if values else None
        metrics[key + "_n"] = len(values)
    return metrics


def comparison(docs, data, temps, output):
    by_question, summary, diffs, pools = [], [], [], []
    for mode in ("fixed", "train"):
        temperature = {a: FIXED_T if mode == "fixed" else temps[a] for a in ARMS}
        base = {a: data[a, temperature[a], 0] for a in ARMS}
        anchors = []
        for i, doc in enumerate(docs):
            seen = set().union(*(classes(base[a][i].solutions[:HALF]) for a in ARMS))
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
        for step in STEPS:
            current = {a: data[a, temperature[a], step] for a in ARMS}
            vectors = {}
            for arm, draws in current.items():
                label = dict(mode=mode, arm=arm, T=temperature[arm], step=step)
                vectors[arm] = []
                for i, doc in enumerate(docs):
                    count = doc["num_solutions"]
                    stats = question(draws[i], base[arm][i], anchors[i], count)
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
                for n in (1, 2):
                    rows = [r for d, r in zip(docs, vectors[arm]) if d["num_solutions"] == n]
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


def visits(train, run):
    """Use the latest trace for replayed positions when resuming from a checkpoint."""
    seen = {}
    for path in sorted(run.glob("trace-*.jsonl"), key=lambda p: p.stat().st_mtime_ns):
        segment = defaultdict(list)
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break  # Interrupted write before a restart.
                pos, pid, sol, _, _ = json.loads(line)
                if not 0 <= pos < len(train) or train[pos]["id"] != pid:
                    raise ValueError(f"Training order mismatch at {path}, position {pos}")
                segment[pos].append(sol)
        seen.update(segment)

    history = defaultdict(set)
    for pos, doc in enumerate(train):
        draws = seen.get(pos, [])
        if len(draws) != GROUP_SIZE:
            raise ValueError(f"{run} position {pos} has {len(draws)} draws, expected {GROUP_SIZE}")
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
            mixed=int(0 < hits < GROUP_SIZE),
            prior=len(known),
            first=int(not known and bool(good)),
            new=len(good - known),
            replay=sum(x in known for x in draws) if known else None,
            second=int(bool(good - known)) if len(known) == 1 and count == 2 else None,
        )
        known.update(good)


def traces(train, runs, output):
    groups = defaultdict(list)
    for arm in ARMS:
        for row in visits(train, runs / arm):
            groups[arm, row["epoch"]].append(row)
    epochs = []
    for (arm, epoch), rows in groups.items():
        old = [r["replay"] / GROUP_SIZE for r in rows if r["replay"] is not None]
        second = [r["second"] for r in rows if r["second"] is not None]
        epochs.append(
            dict(
                arm=arm,
                epoch=epoch,
                groups=len(rows),
                incomplete=EPOCH_SIZE - len(rows),
                strict1=mean(r["hits"] for r in rows) / GROUP_SIZE,
                mixed=mean(r["mixed"] for r in rows),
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
    """Without a temperature plan, score the five fixed-temperature baselines only."""
    docs = list(map(json.loads, (data_dir / "test.jsonl").read_text().splitlines()))
    output.mkdir(parents=True, exist_ok=True)
    temps = {a: FIXED_T for a in ARMS}
    if plan is not None:
        selected = json.loads(plan.read_text())["arms"]
        temps = {a: selected[a]["T"] for a in ARMS}
    data = {}
    for arm in ARMS:
        for t, step in product(sorted({FIXED_T, temps[arm]}), STEPS if plan else (0,)):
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
    controls = [target_control(a, docs, data[a, FIXED_T, 0], FIXED_T) for a in ARMS]
    write_table(output / "baseline.csv", controls)
    if plan is not None:
        comparison(docs, data, temps, output)
        traces(json.loads((data_dir / "data.json").read_text())["train"], runs, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data-dir", "runs", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--plan", type=Path, help="Omit for fixed-temperature baselines only")
    report(**vars(parser.parse_args()))
