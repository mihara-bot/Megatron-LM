"""Print the R2 transfer experiment DAG. --submit queues it on Polaris after the source bundle is synced."""

import argparse
import json
import os
from pathlib import Path

from ladder.margin.run_r2_margin_matrix import (
    CASE_ROOT,
    REPO,
    ROOT,
    SFT_TAG,
    STAGES,
    TRAIN_SCRIPT,
    matrix_environment,
    sft_name,
    submit_jobs,
)

ARMS = ("base", "grid", "harp", "both")
MARGINS = (STAGES[0], STAGES[1], STAGES[3])
RUN_DIR = Path("logs/r2_transfer_factorial_v1")
BASE_RESULTS = Path(CASE_ROOT) / "transfer_v2_results/test"
WORKER = "ladder/margin/transfer_factorial_stage.sh"
WRAP = "srun --ntasks=1 ht-run bash " + WORKER
ITER = 8652


def training_tag(arm):
    return SFT_TAG if arm == "base" else f"{SFT_TAG}_transfer_v1_{arm}"


def model_name(arm, margin):
    return sft_name(STAGES[0], margin, training_tag(arm))


def eval_dir(root, arm, margin, split):
    tasks = "harp_multi_grid_shortest_multi" if split == "test" else "grid_shortest_multi"
    parent = root / split
    if arm == "base" and split == "test":
        parent = BASE_RESULTS
    return parent / model_name(arm, margin) / f"iter_{ITER}_{tasks}_n64_T0.6"


def environment():
    env = matrix_environment()
    # Pin experimental settings even if the login shell was used to launch another sweep.
    for k in ("SFT_LR", "SFT_EVAL_INTERVAL", "HF_DATASETS_CACHE", "ALLOW_UNFINISHED_PRETRAIN"):
        env.pop(k, None)
    data = ROOT / "data"
    env.update(
        MARGIN_D="0",
        MARGIN_REVERSE="0",
        SFT_OPT="muon",
        FACTOR_ROOT=str(REPO / RUN_DIR),
        BASE_DATA=env["SFT_DATA_DIR"],
        MIX_ROOT=str(data / "sft_megatron/r2_transfer_factorial_v1"),
        SOURCE_BUNDLE=str(data / "r2_transfer_sources_v1"),
        HELD_OUT=str(data / "r2_margin_transfer_v2"),
        NUM_SAMPLES="64",
        TEMPERATURE="0.6",
    )
    return env


def jobs():
    cpu = ["-N1", "--ntasks=1", "--kill-on-invalid-dep=yes"]
    yield "data", [], {}, [*cpu, "-c16", "--mem=96G", "-t", "12:00:00", "--wrap", WRAP + " data"]
    ends = []
    for arm in ARMS:
        for margin in MARGINS:
            key = arm + "-" + margin[0]
            env = dict(
                ARM=arm,
                SFT_TAG=training_tag(arm),
                SFT_MARGIN_D=margin[1],
                SFT_MARGIN_REVERSE=margin[2],
            )
            deps = ["data"]
            if arm != "base":
                train = "sft-" + key
                yield train, deps, dict(env, ENTRY=WORKER, GPUS_PER_NODE="4"), [
                    "-N1",
                    "--gpus-per-node=4",
                    "-c64",
                    "--mem=256G",
                    "-t",
                    "24:00:00",
                    "--kill-on-invalid-dep=yes",
                    TRAIN_SCRIPT,
                ]
                deps = [train]
            end = "eval-" + key
            yield end, deps, env, [
                *cpu,
                "--gpus-per-node=1",
                "-c16",
                "--mem=128G",
                "-t",
                "06:00:00",
                "--wrap",
                WRAP + " eval",
            ]
            ends.append(end)
    yield "report", ends, {}, [
        *cpu,
        "-c4",
        "--mem=16G",
        "-t",
        "02:00:00",
        "--wrap",
        WRAP + " report",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    if not args.submit:
        for name, parents, env, command in jobs():
            print(
                name,
                ",".join(parents) or "-",
                json.dumps(env, sort_keys=True),
                " ".join(command),
                sep="\t",
            )
        return
    env = environment()
    if not (Path(env["SOURCE_BUNDLE"]) / "manifest.json").is_file():
        raise SystemExit(f"Missing frozen training source bundle at {env['SOURCE_BUNDLE']}")
    for margin in MARGINS:
        folder = eval_dir(RUN_DIR, "base", margin, "test")
        for name in ("summary.json", "harp_multi.jsonl", "grid_shortest_multi.jsonl"):
            if not (folder / name).is_file():
                raise SystemExit(f"Missing original test result: {folder/name}")
    submit_jobs(jobs(), env, RUN_DIR, "r2xf-", retry_failed=True)


if __name__ == "__main__":
    main()
