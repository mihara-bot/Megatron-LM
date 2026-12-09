"""Print paired validation differences (arm minus A, in nats/token) at common checkpoints."""
import argparse
import csv
import json
from pathlib import Path

from objective import parse_log


def report_d(prefix):
    """The historical cohorts retain the control scores even if old arm logs were archived."""
    cohort = json.loads((prefix / "cohort.json").read_text())
    with (prefix / "loss_deltas.tsv").open() as f:
        controls = {(int(row["iteration"]), row["arm"]): row for row in csv.DictReader(f, delimiter="\t")}
    losses = parse_log(str(prefix.with_name(prefix.name + "_D") / "pilot.log"))[1]
    print("iteration\tvalidation_set\tA\tE\tB\tD\tD_minus_B\tD_minus_E\tinteraction")
    for it in (cohort["treatment_end"], cohort["end"]):
        for group in ("target", "all"):
            a, e, b = (float(controls[it, arm][group + "_loss"]) for arm in "AEB")
            d = losses[it][group]
            values = (a, e, b, d, d - b, d - e, (d - b) - (e - a))
            print(it, group, *(f"{value:.6f}" for value in values), sep="\t")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_prefix", type=Path, help="the run prefix printed by pilot_submit")
    p.add_argument("--arms", nargs="+", default=list("AEBCD"))
    p.add_argument("--factorial", action="store_true", help="compare D with the archived short-cohort A/E/B scores")
    p.add_argument("--target-name", default="target", help="validation set to report")
    p.add_argument("--baseline-prefix-log", type=Path, help="shared A training log before the short fork")
    args = p.parse_args()
    prefix = args.run_prefix
    if args.factorial:
        report_d(prefix)
        return
    results = {}
    for arm in args.arms:
        path = prefix.with_name(prefix.name + "_" + arm) / "pilot.log"
        if path.is_file():
            results[arm] = parse_log(str(path))[1]
    if "A" not in results:
        p.error("baseline log not found")
    if args.baseline_prefix_log:
        results["A"] = {**parse_log(str(args.baseline_prefix_log))[1], **results["A"]}
    print("iteration\tarm\ttarget_loss\tdelta_target\tall_loss\tdelta_all\tdelta_group_mean")
    for it, baseline in sorted(results["A"].items()):
        groups = [name for name in baseline if name.startswith("all_")]
        for arm, history in results.items():
            loss = history.get(it, {})
            target = args.target_name
            if len(groups) != 8 or not {"all", target, *groups} <= baseline.keys() & loss.keys():
                continue
            mean = sum(loss[g] - baseline[g] for g in groups) / len(groups)
            print(f"{it}\t{arm}\t{loss[target]:.6f}\t{loss[target] - baseline[target]:+.6f}"
                  f"\t{loss['all']:.6f}\t{loss['all'] - baseline['all']:+.6f}\t{mean:+.6f}")


if __name__ == "__main__":
    main()
