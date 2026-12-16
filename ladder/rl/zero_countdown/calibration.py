"""Estimate strict mix@8 on calibration problems and choose a fixed temperature per arm."""

import json
import math
from itertools import product
from statistics import mean

from ladder.rl.zero_countdown import (
    ARMS,
    FIXED_T,
    LONG_ARMS,
    REVERSE_ARMS,
    STEPS,
    TEMPERATURES,
    checkpoints,
    reverse_settings,
)
from ladder.rl.zero_countdown.metrics import partners, read_samples, target_control
from ladder.rl.zero_entropy import write_table


def choose(rows, temperatures=TEMPERATURES, signal="mix8", arms=ARMS, *, reverse=False):
    """Match initial token entropy while keeping a fraction of each arm's peak mix@8."""
    candidates = {}
    for arm in arms:
        options = []
        spec = REVERSE_ARMS[arm] if reverse else None
        metric = "valid_mix8" if spec and spec.valid_reward else signal
        for t in (spec.temperature,) if spec else temperatures:
            pair = [r for r in rows if r["arm"] == arm and float(r["T"]) == t]
            if len(pair) != 2 or {int(r["classes"]) for r in pair} != {1, 2}:
                raise ValueError(f"Expected both strata for {arm} at T={t}")
            tokens = sum(int(r["tokens"]) for r in pair)
            if tokens <= 0:
                raise ValueError(f"No sampled tokens for {arm} at T={t}")
            # The two strata have equal numbers of questions but different token counts.
            entropy = sum(float(r["entropy"]) * int(r["tokens"]) for r in pair) / tokens
            mix = mean(float(r[metric]) for r in pair)
            if not (0 <= mix <= 1 and 0 <= entropy < math.inf):
                raise ValueError(f"Invalid probe statistics for {arm} at T={t}")
            options.append(
                dict(
                    arm=arm,
                    T=t,
                    H=entropy,
                    mix8=mix,
                    solved=sum(int(r["solved"]) for r in pair),
                    hits=sum(int(r["hits"]) for r in pair),
                )
            )
        best = max(o["mix8"] for o in options)
        if spec:
            # These temperatures are fixed in advance. A zero-hit arm is a result.
            candidates[arm] = [dict(options[0], signal=metric)]
            continue
        if best <= 0:
            raise ValueError(f"No mixed groups in scan for {arm}")
        floor = max(0.5 * best, min(0.01, 0.8 * best))
        candidates[arm] = [dict(o, peak_mix=best) for o in options if o["mix8"] >= floor]

    def loss(combo):
        h = [o["H"] for o in combo]
        return max(h) - min(h), -min(o["mix8"] for o in combo), -sum(o["mix8"] for o in combo)

    selected = min(product(*candidates.values()), key=loss)
    return dict(
        arms={o["arm"]: o for o in selected},
        entropy_range=loss(selected)[0],
        sparse=[o["arm"] for o in selected if o["mix8"] < 0.01],
    )


def summarize(rows):
    sub = dict(arm=rows[0]["arm"], T=rows[0]["T"], classes=rows[0]["classes"], questions=len(rows))
    sub["tokens"] = sum(r["tokens"] for r in rows)
    sub["entropy"] = sum(r["nll"] for r in rows) / sub["tokens"]
    for name, key in (
        ("hits", "hits"),
        ("solved", "pass64"),
        ("repeatable", "eligible"),
        ("two_classes", "both64"),
    ):
        sub[name] = sum(r[key] for r in rows)
    for key in (
        "pass1",
        "pass8",
        "pass64",
        "greedy",
        "mix8",
        "signed_mix8",
        "valid_mix8",
        "valid1",
        "four_number_template",
        "distinct64",
        "both64",
        "different_if_two_correct",
        "box",
        "cut",
    ):
        values = [r[key] for r in rows if r[key] is not None]
        sub[key] = mean(values) if values else None
    return sub


def paired_smoke(docs, rows, design, signal):
    """Use the two highest-signal complete pairs, isolated from actual training."""
    twins = partners(docs)
    pairs = [(i, j) for i, j in twins.items() if i < j]
    pairs.sort(key=lambda pair: -sum(rows[i][signal] for i in pair))
    ordered = [docs[i] for pair in pairs for i in pair]
    return dict(design=design, train=ordered[:4] * 4, validation=ordered[:16])


def collect(root, design="v1", steps=STEPS[-1], *, long_run=False, reverse=False):
    """Only the calibration split enters the plan and the separate four-step smoke test."""
    docs = list(map(json.loads, (root / "data/probe.jsonl").read_text().splitlines()))
    summary, detail, swapped = [], [], []
    temperatures = TEMPERATURES if design == "v1" else (FIXED_T,)
    signal = "signed_mix8" if design == "contrastive" else "mix8"
    arms = REVERSE_ARMS if reverse else LONG_ARMS if long_run else ARMS
    scans = (
        ((arm, t) for arm, spec in REVERSE_ARMS.items() for t in spec.scan_temperatures)
        if reverse
        else product(arms, temperatures)
    )
    for arm, t in scans:
        path = root / "scan" / arm / f"T{t}" / "countdown_probe.jsonl"
        draws = read_samples(path, docs, "countdown_probe", t == FIXED_T)
        rows = [
            dict(
                arm=arm,
                T=t,
                index=i,
                block=d["block"],
                classes=d["num_solutions"],
                **draws[i].metrics,
            )
            for i, d in enumerate(docs)
        ]
        detail.extend(rows)
        for count in (1, 2):
            summary.append(summarize([r for r in rows if r["classes"] == count]))
        if t == FIXED_T:
            swapped.append(target_control(arm, docs, draws, t))
        if arm == ("r005_valid" if reverse else "d0") and t == (0.5 if design == "v1" else FIXED_T):
            if design == "v1":
                top = sorted(rows, key=lambda r: -r["mix8"])[:4]
                smoke = dict(train=[docs[r["index"]] for r in top] * 4, validation=docs[:16])
            else:
                smoke = paired_smoke(docs, rows, design, "valid_mix8" if reverse else signal)
            (root / "data/smoke.json").write_text(json.dumps(smoke))
    write_table(root / "summary.csv", summary)
    write_table(root / "by_question.csv", detail)
    write_table(root / "swap.csv", swapped)
    settings = choose(summary, temperatures, signal, arms, reverse=reverse)
    if design != "v1":
        settings.update(
            design=design,
            steps=checkpoints(design, steps, long_run=long_run),
            signal="per_arm" if reverse else signal,
        )
    if reverse:
        settings["reverse"] = reverse_settings()
    plan = json.dumps(settings, indent=2)
    (root / "plan.json").write_text(plan)
    print(plan)
