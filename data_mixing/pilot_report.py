"""Print paired validation differences (arm minus A, in nats/token) at common checkpoints."""
import argparse
from pathlib import Path

from objective import parse_log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_prefix", type=Path, help="the run prefix printed by pilot_submit")
    p.add_argument("--arms", nargs="+", default=list("AEBC"))
    p.add_argument("--target-name", default="target", help="validation set to report")
    p.add_argument("--baseline-prefix-log", type=Path, help="shared A training log before the short fork")
    args = p.parse_args()
    prefix = args.run_prefix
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
