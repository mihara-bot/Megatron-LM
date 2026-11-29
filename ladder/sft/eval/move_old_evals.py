"""One-off: move eval.sh results of the old layout (<run dir>/eval/<name>, before 2026-11-29) to logs/sft_evals.

    python ladder/sft/eval/move_old_evals.py            # prints the plan
    python ladder/sft/eval/move_old_evals.py --apply    # moves

For every <ckpts>/sft/<run>/eval and <ckpts>/runs/<run>/eval (smoke runs skipped): each <name>/ with an eval.sh
summary.json moves to <root>/<run>/<name>/, unless that exists; the rows of the old summary.jsonl for the moved
results go, with "run" and the new "output", to <root>/<run>/summary.jsonl and <root>/summary.jsonl, as eval.sh now
writes them. Anything else stays where it is. eval.sh then skips the moved models (their summary.json exists).
Delete this script once the old results are moved.
"""

import argparse
import glob
import json
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def is_eval_result(d):
    try:
        return {"metrics", "tasks"} <= set(json.load(open(os.path.join(d, "summary.json"))))
    except (OSError, ValueError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpts", default="/fast/users/zhuangxinlin/ckpts", help="OUT_ROOT of the runs")
    p.add_argument("--root", default=os.path.join(REPO, "logs", "sft_evals"), help="eval.sh's EVAL_ROOT")
    p.add_argument("--apply", action="store_true", help="move (default: print the plan only)")
    args = p.parse_args()
    root = os.path.abspath(args.root)

    for src in sorted(glob.glob(f"{args.ckpts}/sft/*/eval") + glob.glob(f"{args.ckpts}/runs/*/eval")):
        run = os.path.basename(os.path.dirname(src))
        if run.endswith("_sft_smoke"):
            continue
        dst = os.path.join(root, run)
        moved = {}
        for name in sorted(os.listdir(src)):
            s, d = os.path.join(src, name), os.path.join(dst, name)
            if not is_eval_result(s):
                continue
            if os.path.exists(d):
                print(f"exists, kept in place: {s}")
                continue
            print(f"{s} -> {d}")
            moved[s] = d
            if args.apply:
                os.makedirs(dst, exist_ok=True)
                shutil.move(s, d)
        old = os.path.join(src, "summary.jsonl")
        if os.path.exists(old):
            rows = [json.loads(line) for line in open(old) if line.strip()]
            new = [{"run": run, **r, "output": moved[os.path.normpath(r["output"])]} for r in rows
                   if os.path.normpath(r.get("output", "")) in moved]
            print(f"{old}: {len(new)} of {len(rows)} rows -> {dst}/summary.jsonl, {root}/summary.jsonl")
            if args.apply and new:
                for dest in (os.path.join(dst, "summary.jsonl"), os.path.join(root, "summary.jsonl")):
                    with open(dest, "a") as f:
                        f.writelines(json.dumps(r) + "\n" for r in new)
                if len(new) == len(rows):
                    os.remove(old)
        if args.apply and not os.listdir(src):
            os.rmdir(src)
    print("done" if args.apply else "plan only: nothing moved (--apply moves)")


if __name__ == "__main__":
    main()
