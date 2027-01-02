"""Qwen3 R2 TPP50 data ablations followed by the frozen pure OMI2 500k x 1 matrix."""

import argparse
import hashlib
import json
import os
import shlex
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from ladder.margin import run_omi2_scaling as omi
from ladder.margin import run_qwen3_r2_margin_matrix as qwen
from ladder.margin.pretrain_data import CACHE_ID, NOISE, PUBLIC_CACHE_ID, RANDOM_DOCS, REPEATS, SEED
from ladder.margin.run_r2_margin_matrix import REPO, ROOT, TRAIN_SCRIPT, submit_jobs

NAME = "qwen3_r2_margin_data_v1"
LOG = Path("logs") / NAME
DEFAULT = ("rep10", "noise30")
FOLLOWUP = ("rep2", "rep5", "rep20", "noise10", "noise50")
CONDITIONS = (*REPEATS, *NOISE, *RANDOM_DOCS)
CACHE_IDS = {
    "train": (CACHE_ID, PUBLIC_CACHE_ID),
    "valid": ("f0a9db03882c489db7448b34e41f283f", "3c679f50c989428ee991a3077e51debd"),
}
INDEX_HASHES = {
    "train": {
        "document": "79edee002fe3f4051a8dac8b183a2aa377e8dd223941c3a999c49e0d4067c51c",
        "sample": "9ef0e32345e2cd1d3a979cb7d043520b9d6b018d0493b781eaaf344e97644421",
        "shuffle": "b46e2f17cdeaf2bec819a13b29a1df990644553701f3b6b172a2ed4c4f0b0e3b",
    },
    "valid": {
        "document": "632e0ee12042f828bb42fbb2ff7b40144505116a139a449087ac0678a4f6d71a",
        "sample": "e0dacdf19f6fc1cae2b0fe9dbfd9bf211146271f16f6ca7bb0ea664c01b5e4fe",
        "shuffle": "5d2a1d3b326b2950b6b25ca1984728c1dea5f162b6c48bf76841fc9ed3745aa6",
    },
}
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
        PRETRAIN_DATA_CACHE=str(ROOT / "ckpts" / NAME / "data_cache"),
        SEED=str(SEED),
        RESID="prenorm",
    )
    return env


def settings(condition, pair):
    env = omi.settings(SEED, 500000, 1, pair)
    env["PRETRAIN_RUN"] += "_" + condition
    return env


def prepare_indices(env, *, publish=False):
    """Reuse the original sample order after the Polaris data and tokenizer move."""
    from ladder.margin.prepare_omi2_scaling import digest

    source = ROOT / "ckpts/data_cache"
    target = Path(env["PRETRAIN_DATA_CACHE"])
    files, descriptions = {}, {}
    for split, (cache_id, public_id) in CACHE_IDS.items():
        old = f"{cache_id}-GPTDataset-{split}"
        info = json.loads((source / f"{old}-description.txt").read_text())
        info["dataset_path"] = env[split.upper() + "_DATA"]
        info["tokenizer"]["tokenizer_path"] = env["TOKENIZER"]
        # MegatronDataset keys its cache by the serialized description, including both paths.
        description = json.dumps(info, indent=4)
        key = hashlib.md5(description.encode(), usedforsecurity=False).hexdigest()
        if key != public_id:
            raise ValueError(f"Unexpected public ClimbMix {split} sampler: {key}")
        new = f"{key}-GPTDataset-{split}"
        descriptions[f"{new}-description.txt"] = description
        for kind, checksum in INDEX_HASHES[split].items():
            suffix = f"-{kind}_index.npy"
            files[new + suffix] = source / (old + suffix), checksum

    def verify(folder):
        for name, (original, expected) in files.items():
            path = original if folder is None else folder / name
            if digest(path) != expected:
                raise ValueError(f"Changed historical input: {path}")

    if target.exists():
        for name, description in descriptions.items():
            if (target / name).read_text() != description:
                raise ValueError(f"Unexpected cache description: {target / name}")
        verify(target)
    elif publish:
        # Publish a complete private cache before any sbatch. Never edit the shared indices.
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "indices"
            stage.mkdir()
            for name, (original, _) in files.items():
                shutil.copyfile(original, stage / name)
            for name, description in descriptions.items():
                (stage / name).write_text(description)
            verify(stage)
            stage.rename(target)
    else:
        verify(None)


def preflight(*, publish=False):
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
    sft = Path(omi.settings(SEED, 500000, 1, "00")["SFT_DATA_DIR"])
    hashes = {
        sft / "train.parquet": "d14863c756b6bbd63b36fdc30602d0989922f428958ee4d260677b65f2c558a9",
        sft / "valid.parquet": "b8373d79413b62071dc39c24bc5c877b9afbf73825666c11e66f9cfdf238915b",
    }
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
    prepare_indices(env, publish=publish)
    print("Verified ClimbMix indices, OMI2 500k x 1 and all nine baseline arms.")


def sft_directions(sft_zero_only):
    return ("0",) if sft_zero_only else tuple(omi.STAGES)


def jobs(conditions, *, sft_zero_only=False):
    for condition in conditions:
        evaluations = []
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
            for fin in sft_directions(sft_zero_only):
                arm = key + fin
                env = settings(condition, pre + fin)
                yield "sft-" + arm, [branch], env, qwen.SFT
                evaluations.append("eval-" + arm)
                yield "eval-" + arm, ["sft-" + arm], env, [
                    *qwen.EVAL,
                    "--wrap",
                    qwen.wrapped(omi.EVALUATE),
                ]
        # Reuse identical training and evaluation jobs when expanding to a full matrix.
        # Only the reports have different dependencies and must not share a journal key.
        name = "report-" + condition
        report = "python -m ladder.margin.report_pretrain_data " + condition
        if sft_zero_only:
            name += "-sft0"
            report += " --sft-zero-only"
        yield name, evaluations, {}, [*omi.CPU, "-c4", "--mem=16G", "--wrap", qwen.wrapped(report)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sft-zero-only",
        action="store_true",
        help="run 00, F0, R0 only (default conditions: %s)" % " ".join(FOLLOWUP),
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--random-docs",
        dest="conditions",
        action="store_const",
        const=tuple(RANDOM_DOCS),
        help="run all four random-document rates (5, 10, 20 and 30 percent)",
    )
    selection.add_argument(
        "--conditions",
        nargs="+",
        choices=CONDITIONS,
        help="override the selected conditions (full matrix defaults to rep10 noise30)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    if args.check or args.submit:
        preflight(publish=args.submit)
    if args.check:
        return
    conditions = args.conditions or (FOLLOWUP if args.sft_zero_only else DEFAULT)
    graph = jobs(dict.fromkeys(conditions), sft_zero_only=args.sft_zero_only)
    if args.submit:
        submit_jobs(graph, environment(), LOG, "mdv1-", retry_failed=True)
    else:
        for name, deps, env, options in graph:
            print(
                name, ",".join(deps) or "-", env, shlex.join(options).replace("\n", " ; "), sep="\t"
            )


if __name__ == "__main__":
    main()
