"""Compare each data condition with the historical 500k x 1 matrix at fixed SFT margin."""

import argparse
import csv
import math
import os
from pathlib import Path

from ladder.margin import run_omi2_scaling as omi
from ladder.margin import run_pretrain_data as sweep
from ladder.margin.report_omi2_scaling import TASKS
from ladder.margin.report_qwen3_r2_margin_matrix import METRICS, read_scores, write_table

BASELINE = omi.ROOT / "Megatron-LM" / omi.LOG / "reports/1234/main-3x3/scores_pct.csv"


def run_name(condition, pair):
    env = (
        sweep.settings(condition, pair) if condition else omi.settings(sweep.SEED, 500000, 1, pair)
    )
    rev = "_rev" if env["SFT_MARGIN_REVERSE"] == "1" else ""
    return f"{env['PRETRAIN_RUN']}_tpp50_sft_{env['SFT_TAG']}_B{rev}_d{env['SFT_MARGIN_D']}"


def baseline():
    scores = {}
    with BASELINE.open(encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if (row["examples"], row["epochs"]) != ("500000", "1"):
                continue
            key = row["pair"], row["task"]
            if (
                key in scores
                or row["seed"] != str(sweep.SEED)
                or row["steps"] != "2500"
                or row["supervised_tokens"] != "156853144"
                or row["run"] != run_name(None, key[0])
            ):
                raise ValueError(f"Unexpected baseline row {key}")
            scores[key] = {m: float(row[m]) for m in METRICS}
            if not all(math.isfinite(v) and 0 <= v <= 100 for v in scores[key].values()):
                raise ValueError(f"Invalid baseline scores {key}")
    if set(scores) != {(p, t) for p in omi.PAIRS for t in TASKS}:
        raise ValueError(f"Incomplete 500k x 1 baseline in {BASELINE}")
    return scores


def effects(condition, clean, current, *, sft_zero_only=False):
    for task in TASKS:
        for metric in METRICS:
            for fin in sweep.sft_directions(sft_zero_only):
                for left, right in (("R", "F"), ("R", "0"), ("F", "0")):
                    a, b = left + fin, right + fin
                    base, now = (v[a, task][metric] - v[b, task][metric] for v in (clean, current))
                    yield dict(
                        condition=condition,
                        task=task,
                        metric=metric,
                        contrast=f"{a}-{b}",
                        clean_pp=base,
                        current_pp=now,
                        interaction_pp=now - base,
                    )


def report(root, condition, *, sft_zero_only=False):
    clean = baseline()
    current, rows = {}, []
    directions = sweep.sft_directions(sft_zero_only)
    for pair in omi.PAIRS:
        if pair[1] not in directions:
            continue
        run = run_name(condition, pair)
        for tasks in (TASKS[:2], TASKS[2:]):
            _, result = read_scores(root, run, "iter_2500", tasks, "0.6")
            for task, metrics in result.items():
                if not metrics["pass@1"] <= metrics["pass@8"] <= metrics["pass@64"]:
                    raise ValueError(f"Invalid pass@k in {run} {task}")
                scores = current[pair, task] = {m: v * 100 for m, v in metrics.items()}
                rows.append(dict(condition=condition, pair=pair, task=task, run=run, **scores))
    out = root.parent / "reports" / condition
    if sft_zero_only:
        out /= "sft0"
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "scores_pct.csv", rows)
    contrasts = effects(condition, clean, current, sft_zero_only=sft_zero_only)
    write_table(out / "contrasts_pp.csv", list(contrasts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=(*sweep.REPEATS, *sweep.NOISE))
    parser.add_argument("--sft-zero-only", action="store_true", help="report only 00, F0 and R0")
    args = parser.parse_args()
    report(Path(os.environ["EVAL_ROOT"]), args.condition, sft_zero_only=args.sft_zero_only)


if __name__ == "__main__":
    main()
