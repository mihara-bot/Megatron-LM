"""Compare the four R2 data mixtures at fixed decoding settings; prepare one blinded HARP review."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from ladder.margin.prepare_transfer_sources import file_hash, read_jsonl
from ladder.margin.run_transfer_factorial import ARMS, MARGINS, RUN_DIR, eval_dir
from ladder.sft.eval import harp_strategy_review


def task_results(folder, task, docs, checkpoint="iter_8652", temperature=0.6):
    summary = json.loads((folder / "summary.json").read_text())
    settings = tuple(summary[k] for k in ("num_samples", "temperature", "top_p", "seed", "greedy"))
    if settings != (64, temperature, 0.95, 1234, True) or task not in summary["tasks"]:
        raise ValueError(f"Unexpected sampling settings in {folder}")
    if Path(summary["model"]).parts[-3:] != (folder.parent.name, "hf", checkpoint):
        raise ValueError(f"Wrong checkpoint in {folder}")
    paths = defaultdict(Counter)
    correct = Counter()
    seen = set()
    for row in read_jsonl(folder / (task + ".jsonl")):
        i, sample = row["index"], row["sample"]
        if not 0 <= i < len(docs) or not -1 <= sample < 64 or (i, sample) in seen:
            raise ValueError(f"Invalid or duplicate sample in {folder}")
        seen.add((i, sample))
        doc = docs[i]
        pid = doc["id"]
        if row["problem_id"] != pid or row["task"] != task:
            raise ValueError(f"Wrong test set in {folder}")
        if task == "grid_shortest_multi":
            if json.loads(row["gold"])["shortest_paths"] != doc["shortest_paths"] or row[
                "correct"
            ] != (row["extracted"] in doc["shortest_paths"]):
                raise ValueError(f"Grid oracle mismatch on {pid}")
        elif row["gold"] != doc["answer"]:
            raise ValueError(f"HARP answer mismatch on {pid}")
        if sample >= 0 and row["correct"]:
            correct[pid] += 1
            if task == "grid_shortest_multi":
                paths[pid][row["extracted"]] += 1
    if len(seen) != 65 * len(docs):
        raise ValueError(f"Incomplete generations in {folder}")
    n = len(docs)
    row = dict(
        problems=n,
        pass_at_1=sum(correct.values()) / (64 * n),
        pass_at_64=len(correct) / n,
        coverage=None,
        common_questions=None,
        different_path_probability=None,
        all_arms_common_questions=None,
        all_arms_different_path_probability=None,
    )
    values = {"pass@1": row["pass_at_1"], "pass@64": row["pass_at_64"]}
    if task == "grid_shortest_multi":
        row["coverage"] = mean(len(paths[d["id"]]) / len(d["shortest_paths"]) for d in docs)
        values["solution_coverage"] = row["coverage"]
    if any(
        not math.isclose(summary["metrics"][task + "/" + k], v, abs_tol=1e-10)
        for k, v in values.items()
    ):
        raise ValueError(f"Summary disagrees with verified rows in {folder}")
    return row, correct, paths


def different_paths(counts):
    # Expected mismatch for two draws without replacement, also after rarefying to four correct draws.
    n = sum(counts.values())
    return 1 - sum(c * (c - 1) for c in counts.values()) / (n * (n - 1))


def prepare_review(out, data, dirs):
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "blind"
        harp_strategy_review.prepare(
            argparse.Namespace(data=data, out=stage, per_model=4, results=dirs)
        )
        if not out.exists():
            stage.rename(out)
            return
        # Preserve annotations on retries but reject a different set of texts/IDs with the same directory name.
        original, current = read_jsonl(stage / "review.jsonl"), read_jsonl(out / "review.jsonl")
        for doc in current:
            for r in doc["responses"]:
                r["strategy"] = ""
        if (
            current != original
            or (stage / "key.json").read_bytes() != (out / "key.json").read_bytes()
        ):
            raise ValueError(f"Existing review at {out} uses different responses")


def report(results, held, bundle):
    import matplotlib.pyplot as plt

    inputs = json.loads((bundle / "manifest.json").read_text())
    for rel, expected in inputs["held_out"].items():
        if file_hash(held / rel) != expected:
            raise ValueError(f"Evaluation data changed: {held / rel}")
    if (
        file_hash(bundle / "fresh/grid_shortest_multi.jsonl")
        != inputs["files"]["fresh/grid_shortest_multi.jsonl"]
    ):
        raise ValueError("Fresh grid evaluation data changed")
    rows = []
    review_dirs = []
    for split, task, data in (
        ("test", "harp_multi", held / "test"),
        ("test", "grid_shortest_multi", held / "test"),
        ("fresh", "grid_shortest_multi", bundle / "fresh"),
    ):
        docs = read_jsonl(data / (task + ".jsonl"))
        pids = {d["id"] for d in docs}
        if len(pids) != len(docs) or not docs:
            raise ValueError(f"Missing or duplicate problem IDs: {data}")
        group = []
        for arm in ARMS:
            for margin in MARGINS:
                folder = eval_dir(results, arm, margin, split)
                row, correct, paths = task_results(folder, task, docs)
                row.update(split=split, task=task, arm=arm, margin=margin[0])
                rows.append(row)
                group.append((row, {pid for pid in pids if correct[pid] >= 4}, paths))
                if task == "harp_multi":
                    review_dirs.append(folder)
        common = set.intersection(*(ok for _, ok, _ in group))
        if task == "harp_multi":
            if common:
                prepare_review(results / "harp_review", data / (task + ".jsonl"), review_dirs)
            elif (results / "harp_review").exists():
                raise ValueError("Existing blind review is inconsistent with the current results")
            print(
                f"HARP blind-review eligibility: {len(common)}/{len(docs)} across all 12 checkpoints"
            )
            continue
        for arm in ARMS:
            arm_rows = [(r, ok, paths) for r, ok, paths in group if r["arm"] == arm]
            within = set.intersection(*(ok for _, ok, _ in arm_rows))
            for r, _, paths in arm_rows:
                r["common_questions"] = len(within)
                r["all_arms_common_questions"] = len(common)
                if within:
                    r["different_path_probability"] = mean(
                        different_paths(paths[i]) for i in within
                    )
                if common:
                    r["all_arms_different_path_probability"] = mean(
                        different_paths(paths[i]) for i in common
                    )
    with (results / "comparison.csv").open("w", newline="") as f:
        keys = ["arm", "margin", "split", "task"]
        writer = csv.DictWriter(f, fieldnames=keys + [k for k in rows[0] if k not in keys])
        writer.writeheader()
        writer.writerows(rows)
    panels = [
        ("test", "harp_multi", "pass_at_1", "HARP pass@1"),
        ("test", "harp_multi", "pass_at_64", "HARP pass@64"),
        ("test", "grid_shortest_multi", "coverage", "Grid solution coverage"),
        ("fresh", "grid_shortest_multi", "coverage", "Fresh grid solution coverage"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for ax, (split, task, field, title) in zip(axes.flat, panels):
        for i, (margin, label) in enumerate(
            zip(MARGINS, ("No margin", "Forward 0.02", "Reverse 0.02"))
        ):
            values = [
                r[field] * 100
                for r in rows
                if (r["split"], r["task"], r["margin"]) == (split, task, margin[0])
            ]
            ax.bar([j + 0.24 * (i - 1) for j in range(len(ARMS))], values, width=0.23, label=label)
        ax.set_xticks(range(4), ("Original", "+Grid", "+HARP", "+Both"))
        ax.set_ylabel("Percent")
        ax.set_title(title)
    axes.flat[0].legend(fontsize=8)
    fig.savefig(results / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=RUN_DIR)
    p.add_argument("--held-out", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    a = p.parse_args()
    report(a.results, a.held_out, a.bundle)
