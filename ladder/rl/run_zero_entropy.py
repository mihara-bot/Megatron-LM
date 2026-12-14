"""Plan or submit a temperature scan, the reverse pilot, or the entropy-matched Zero-RL comparison."""

import argparse
import csv
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path

from ladder.margin.run_r2_margin_matrix import submit_jobs
from ladder.rl import run_zero_rl as pilot

ARMS = ("d0", "f0.05", "r0.05")
REVERSE = "r0.05"
GRID = (0.3, 0.5, 0.7, 0.9, 1.0)
LOGS = Path("logs/zero_rl_entropy")


def select(rows, phase, min_mix, max_gap):
    """Only training prompts enter this decision. Never select from evaluation scores."""
    arms = (REVERSE,) if phase == "pilot" else ARMS
    candidates = []
    for arm in arms:
        eligible = [r for r in rows if r["arm"] == arm and r["mix8"] >= min_mix and r["mix8"] > 0]
        if not eligible:
            raise ValueError(f"{arm}: no temperature with positive strict mix@8 >= {min_mix:g}")
        candidates.append(eligible)

    def rank(combo):
        entropy = [r["entropy"] for r in combo]
        # For the one-arm pilot the spread is zero: maximize usable groups, then minimize generation.
        return (
            max(entropy) - min(entropy),
            -min(r["mix8"] for r in combo),
            sum(r["mean_tokens"] / r["mix8"] for r in combo),
        )

    best = min(itertools.product(*candidates), key=rank)
    if rank(best)[0] > max_gap:
        raise ValueError(
            f"closest entropy spread {rank(best)[0]:.4f} exceeds {max_gap:g} nats/token; "
            "refine the scan grid or explicitly change --max-gap"
        )
    return {r["arm"]: r["temperature"] for r in best}


def jobs(phase, grid, selected, out_root, name, steps, qos):
    if phase == "scan":
        yield pilot.stage("data", [], "data", 0, 1, qos)
        scans = []
        for arm, temp in itertools.product(ARMS, grid):
            label = f"{arm}-T{temp}"
            scans.append(label)
            yield pilot.stage(
                label,
                [],
                "entropy-scan",
                1,
                6,
                qos,
                ZT_ARM=arm,
                ZT_SCAN_T=str(temp),
                **pilot.start(arm, out_root),
            )
        yield pilot.stage("collect", ["data", *scans], "entropy-collect", 0, 2, qos)
        return

    ends = []
    for arm, temp in selected.items():
        run = dict(
            pilot.start(arm, out_root),
            ZT_ARM=arm,
            ZT_TRAIN_T=str(temp),
            RL_PRESET=f"zero_entropy_{name}_{phase}_{steps}_T{temp}",
        )
        yield pilot.stage("base-" + arm, [], "entropy-base", 1, 6, qos, **run)
        yield pilot.stage("train-" + arm, [], "entropy-train", 4, 48, qos, **run)
        yield pilot.stage("final-" + arm, ["train-" + arm], "entropy-final", 1, 6, qos, **run)
        ends.extend(["base-" + arm, "final-" + arm])
    yield pilot.stage("report", ends, "entropy-report", 0, 1, qos)


def read_scan(path, grid):
    with path.open() as f:
        rows = [
            {k: v if k == "arm" else float(v) for k, v in row.items()} for row in csv.DictReader(f)
        ]
    expected = set(itertools.product(ARMS, grid))
    if len(rows) != len(expected) or {(r["arm"], r["temperature"]) for r in rows} != expected:
        raise ValueError("scan.csv does not cover the requested arms and temperatures exactly")
    for r in rows:
        if not (
            0 <= r["mix8"] <= 1 and 0 <= r["entropy"] < math.inf and 0 < r["mean_tokens"] <= 512
        ):
            raise ValueError(f"invalid scan data: {r}")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("scan", "pilot", "matched"))
    p.add_argument("--name", default="v1", help="study ID shared by all phases")
    p.add_argument(
        "--temperatures",
        nargs="+",
        type=float,
        help="scan grid, reused automatically in later phases",
    )
    p.add_argument("--min-mix", type=float, default=0.01, help="minimum strict mix@8 (fraction)")
    p.add_argument(
        "--max-gap", type=float, default=0.25, help="maximum initial entropy spread in nats/token"
    )
    p.add_argument("--steps", type=int, help="default 100 for pilot and 500 for matched")
    p.add_argument("--qos", default="polaris_idle")
    p.add_argument("--out-root", type=Path, default=pilot.ROOT / "ckpts")
    p.add_argument("--data-root", type=Path, default=pilot.ROOT / "data")
    p.add_argument("--submit", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    args = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        p.error("use only letters, numbers, '_' and '-' in --name")
    os.chdir(pilot.REPO)
    root = LOGS / args.name
    case = root / args.phase
    manifest = root / "study.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    temperatures = args.temperatures or previous.get("grid", GRID)
    grid = sorted(set(temperatures))
    if any(not 0.01 <= t <= 10 for t in grid) or len(grid) != len(temperatures):
        p.error("use distinct temperatures in [0.01, 10]")
    if not 0 <= args.min_mix <= 1 or not 0 <= args.max_gap < math.inf:
        p.error("invalid --min-mix or --max-gap")
    steps = args.steps if args.steps is not None else (100 if args.phase == "pilot" else 500)
    if steps <= 0 or steps % 25 or (args.phase == "scan" and args.steps is not None):
        p.error("--steps must be a positive multiple of 25 for pilot or matched")
    settings = dict(
        grid=grid, out_root=str(args.out_root.resolve()), data_root=str(args.data_root.resolve())
    )
    if previous and previous != settings:
        p.error("study inputs changed; choose a new --name")
    selected = {}
    if args.phase != "scan":
        if not (root / "scan.csv").is_file():
            p.error(f"complete the scan first: missing {root / 'scan.csv'}")
        try:
            rows = read_scan(root / "scan.csv", grid)
            selected = select(rows, args.phase, args.min_mix, args.max_gap)
        except ValueError as exc:
            p.error(str(exc))
        for r in rows:
            if selected.get(r["arm"]) == r["temperature"]:
                print(
                    f"{r['arm']} T={r['temperature']} entropy={r['entropy']:.4f} mix@8={r['mix8']:.2%}"
                )
    plan = dict(temperatures=selected, steps=steps) if selected else dict(grid=grid)
    if (case / "plan.json").exists() and json.loads((case / "plan.json").read_text()) != plan:
        p.error("training settings changed; use a new --name to isolate jobs and checkpoints")

    graph = list(jobs(args.phase, grid, selected, args.out_root, args.name, steps, args.qos))
    for label, parents, overrides, options in graph:
        print(label, ",".join(parents) or "-", overrides, " ".join(options), sep="\t")
    gone = pilot.missing(selected or ARMS, args.out_root, args.data_root)
    if args.phase == "scan":
        gone = [path for path in gone if not path.endswith("latest_checkpointed_iteration.txt")]
    else:
        for path in (root / "pairs.jsonl", root / "tasks.yaml", args.data_root / "rlvr/gsm8k.json"):
            if not path.is_file():
                gone.append(str(path))
    for path in gone:
        print(f"MISSING {path}", file=sys.stderr)
    if not args.submit:
        return
    if gone:
        p.error("missing inputs; no jobs submitted")
    case.mkdir(exist_ok=True, parents=True)
    if not manifest.exists():
        manifest.write_text(json.dumps(settings, indent=2))
    if not (case / "plan.json").exists():
        (case / "plan.json").write_text(json.dumps(plan, indent=2))
    env = pilot.environment(steps, args.out_root, args.data_root)
    env.update(ZT_ROOT=str(root.resolve()), ZT_PHASE=args.phase)
    submit_jobs(graph, env, case, f"zte-{args.name}-{args.phase}-", retry_failed=args.retry_failed)


if __name__ == "__main__":
    main()
