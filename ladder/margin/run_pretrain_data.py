"""Qwen3 R2 TPP50 data ablations followed by the frozen pure OMI2 500k x 1 matrix."""

import argparse
import json
import os
import shlex
from pathlib import Path

from ladder.margin import run_omi2_scaling as omi
from ladder.margin import run_qwen3_r2_margin_matrix as qwen
from ladder.margin.pretrain_data import CACHE_ID, NOISE, REPEATS, SEED
from ladder.margin.run_r2_margin_matrix import REPO, ROOT, TRAIN_SCRIPT, submit_jobs

NAME = "qwen3_r2_margin_data_v1"
LOG = Path("logs") / NAME
DEFAULT = ("rep10", "noise30")
PRETRAIN = [
    "-N2",
    "--qos=polaris_idle",
    "--kill-on-invalid-dep=yes",
    "-t",
    "48:00:00",
    TRAIN_SCRIPT,
]


def environment():
    env = omi.environment()
    for key in (
        "INIT_SEED",
        "REGMIX_V21_PLAN",
        "MARGIN_DATA",
        "FORK_CKPT",
        "PHASE_PLAN",
        "MHC_PROBE_OUT",
        "PILOT_PARENT",
        "SFT_NAME",
        "MHC_BLUEPRINT",
        "MHC_TRANSITIONS",
        "MHC_RECOMPUTE",
        "MHC_FUSED",
    ):
        env.pop(key, None)
    env.update(
        OUT_ROOT=str(ROOT / "ckpts" / NAME),
        EVAL_ROOT=str(REPO / LOG / "evals"),
        PRETRAIN_DATA_CACHE=str(ROOT / "ckpts/data_cache"),
        SEED=str(SEED),
        RESID="prenorm",
    )
    return env


def settings(condition, pair):
    env = omi.settings(SEED, 500000, 1, pair)
    env["PRETRAIN_RUN"] += "_" + condition
    return env


def preflight():
    """Check the historical inputs before reserving any GPUs."""
    from ladder.margin.prepare_omi2_scaling import digest
    from ladder.margin.report_pretrain_data import baseline

    env = environment()
    prefix = Path(env["TRAIN_DATA"])
    info = json.loads(prefix.with_suffix(".json").read_text())
    if (info["tokens"], info["docs"]) != (50684351000, 80597774):
        raise ValueError(f"Unexpected training corpus at {prefix}")
    for key in ("TRAIN_DATA", "VALID_DATA"):
        for ext in (".bin", ".idx"):
            path = Path(env[key] + ext)
            if not path.stat().st_size:
                raise ValueError(f"Empty file: {path}")
    cache = Path(env["PRETRAIN_DATA_CACHE"])
    sft = Path(omi.settings(SEED, 500000, 1, "00")["SFT_DATA_DIR"])
    hashes = {
        sft / "train.parquet": "d14863c756b6bbd63b36fdc30602d0989922f428958ee4d260677b65f2c558a9",
        sft / "valid.parquet": "b8373d79413b62071dc39c24bc5c877b9afbf73825666c11e66f9cfdf238915b",
    }
    for kind, checksum in (
        ("document", "79edee002fe3f4051a8dac8b183a2aa377e8dd223941c3a999c49e0d4067c51c"),
        ("sample", "9ef0e32345e2cd1d3a979cb7d043520b9d6b018d0493b781eaaf344e97644421"),
        ("shuffle", "b46e2f17cdeaf2bec819a13b29a1df990644553701f3b6b172a2ed4c4f0b0e3b"),
    ):
        hashes[cache / f"{CACHE_ID}-GPTDataset-train-{kind}_index.npy"] = checksum
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise ValueError(f"Changed historical input: {path}")
    stats = json.loads((sft / "stats.json").read_text())
    valid = json.loads((sft / "valid_stats.json").read_text())
    if (
        stats["examples"],
        stats["epochs"],
        stats["rows_out"],
        stats["seed"],
        stats["supervised_tokens"],
        valid["rows_out"],
    ) != (500000, 1, 500000, SEED, 156853144, 2000):
        raise ValueError(f"Unexpected OMI2 stats at {sft}")
    baseline()
    print("Verified ClimbMix indices, OMI2 500k x 1 and all nine baseline arms.")


def jobs(conditions):
    for condition in conditions:
        for pre, (_, d, rev) in omi.STAGES.items():
            key = f"{condition}-{pre}"
            params = dict(
                ENTRY="ladder/train.sh",
                GPUS_PER_NODE="8",
                MARGIN_DATA=condition,
                RUN=settings(condition, pre + "0")["PRETRAIN_RUN"],
                MARGIN_D=d,
                MARGIN_REVERSE=rev,
            )
            main, branch = "main-" + key, "tpp50-" + key
            yield main, [], dict(
                params, MODE="stable", STOP_TPP="50", EXTRA_ARGS="--save-retain-interval 22000"
            ), PRETRAIN
            yield branch, [main], dict(params, MODE="branch", TPP="50"), PRETRAIN
            for fin in omi.STAGES:
                arm = key + fin
                env = settings(condition, pre + fin)
                yield "sft-" + arm, [branch], env, qwen.SFT
                yield "eval-" + arm, ["sft-" + arm], env, [
                    *qwen.EVAL,
                    "--wrap",
                    qwen.wrapped(omi.EVALUATE),
                ]
        report = "python -m ladder.margin.report_pretrain_data " + condition
        yield "report-" + condition, ["eval-" + condition + "-" + p for p in omi.PAIRS], {}, [
            *omi.CPU,
            "-c4",
            "--mem=16G",
            "--wrap",
            qwen.wrapped(report),
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", nargs="+", choices=(*REPEATS, *NOISE), default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    if args.check or args.submit:
        preflight()
    if args.check:
        return
    graph = jobs(dict.fromkeys(args.conditions))
    if args.submit:
        submit_jobs(graph, environment(), LOG, "mdv1-", retry_failed=True)
    else:
        for name, deps, env, options in graph:
            print(
                name, ",".join(deps) or "-", env, shlex.join(options).replace("\n", " ; "), sep="\t"
            )


if __name__ == "__main__":
    main()
