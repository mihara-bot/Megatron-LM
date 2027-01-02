"""Evaluate Qwen3 R2 repetition/noise base checkpoints on Polaris shared scaling ladder."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from ladder import polaris_archive
from ladder.eval import lm_eval_util
from ladder.margin import run_omi2_scaling as omi
from ladder.margin import run_pretrain_data as sweep
from ladder.margin import run_qwen3_r2_margin_matrix as qwen
from ladder.margin.run_r2_margin_matrix import REPO, ROOT, submit_jobs

QOS = "polaris_std_shared_scaling_ladder"
MODULE = "python -m ladder.margin.run_pretrain_data_eval"
STEPS = {"main": 22000, "tpp50": 27500}
ADDITIONAL = (*sweep.FOLLOWUP, *sweep.RANDOM_DOCS)
# Keep the original ten results visible even when submitting from a new worktree.
RESULTS = ROOT / "Megatron-LM-mdv1/logs/pretrain_evals"
ARCHIVE = "users/zhuangxinlin/archive/20261219-B"
INDEX = ROOT / "runs/storage-move-20261219-B/index.json"
COMMON = [*qwen.CPU, "--qos=" + QOS]


@dataclass(frozen=True)
class Target:
    condition: str
    arm: str
    tag: str

    @property
    def key(self):
        return f"{self.condition}-{self.arm}" + ("" if self.tag == "main" else "-tpp50")

    @property
    def run(self):
        base = omi.pretrain(sweep.SEED, self.arm)
        return base if self.condition == "clean" else f"{base}_{self.condition}"

    @property
    def legacy_hf(self):
        return self.condition == "clean" and self.tag == "tpp50"

    @property
    def root(self):
        return ROOT / "ckpts" if self.legacy_hf else ROOT / "ckpts" / sweep.NAME

    @property
    def checkpoint(self):
        return self.root / "runs" / self.run / "ckpt" / self.tag

    @property
    def model(self):
        return self.root / "runs" / self.run / "hf" / f"{self.tag}_iter{STEPS[self.tag]}"

    @property
    def result(self):
        return RESULTS / self.run / (self.model.name + "_main") / "results.json"

    def environment(self):
        _, margin, reverse = omi.STAGES[self.arm]
        return dict(
            CONFIG="qwen3_r2",
            LR="2e-3",
            OPT="muon",
            HEAD="sfn",
            RESID="prenorm",
            MARGIN_D=margin,
            MARGIN_REVERSE=reverse,
            HEAD_SCALE="60",
            SFN_WEIGHT="1e-3",
            TOKENIZER=str(polaris_archive.PUBLIC_QWEN_TOKENIZER),
            SEED=str(sweep.SEED),
            RUN=self.run,
            OUT_ROOT=str(self.root),
            TAGS=self.tag,
            ITERS=str(STEPS[self.tag]),
            VALIDATE_SEQS="4",
            VALIDATE_LEN="512",
            MODEL=str(self.model),
            EVAL_ROOT=str(RESULTS),
            TASK_SET="main",
            TOKENS="auto",
        )


def targets(all_ready=False):
    # Freeze the requested backfill even if more runs finish between preview and submission.
    for condition in ("clean", *sweep.DEFAULT):
        for arm in omi.STAGES:
            for tag in STEPS:
                yield Target(condition, arm, tag)
    if not all_ready:
        yield Target("noise10", "F", "main")
        return
    for condition in ADDITIONAL:
        for arm in omi.STAGES:
            for tag in STEPS:
                yield Target(condition, arm, tag)


def environment():
    env = os.environ.copy()
    for name in (
        "TASKS",
        "LIMIT",
        "NUM_FEWSHOT",
        "EVAL_DIR",
        "FORCE",
        "DRY_RUN",
        "MODEL_ARGS",
        "ALLOW_HF_MISMATCH",
        "ALLOW_UNFINISHED",
        "GPUS",
        "PYTHONPATH",
        "LOG_SAMPLES",
    ):
        env.pop(name, None)
    env.update(
        VENV=str(ROOT / "envs/megatron"),
        VLLM_PYTHON=str(ROOT / "envs/vllm/bin/python"),
        EVAL_DATA_DIR=str(ROOT / "data/lm_eval_hf"),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
    )
    return env


def check_checkpoint(t):
    step = STEPS[t.tag]
    marker = t.checkpoint / "latest_checkpointed_iteration.txt"
    folder = t.checkpoint / f"iter_{step:07d}"
    shards = list(folder.glob("*.distcp"))
    if (
        not marker.exists()
        or marker.read_text().strip() != str(step)
        or not (folder / ".metadata").is_file()
        or not (folder / ".metadata").stat().st_size
        or len(shards) != 16
        or not all(p.stat().st_size for p in shards)
    ):
        raise ValueError(f"Incomplete {t.key} at step {step}: {t.checkpoint}")


def check_export(t):
    meta = json.loads((t.model / "export_meta.json").read_text())
    head = meta["lm_head"]
    _, margin, reverse = omi.STAGES[t.arm]
    if (
        meta["iteration"] != STEPS[t.tag]
        or Path(meta["source_checkpoint"]) != t.checkpoint
        or meta["architecture"] != "Qwen3ForCausalLM"
        or (meta.get("validation") or {}).get("passed") is not True
        or head["lm_head_feature_norm"] != "sfn"
        or head["token_margin"] != float(margin)
        or head["token_margin_reverse"] != bool(int(reverse))
        or not (t.model / "model.safetensors").is_file()
        or not (t.model / "model.safetensors").stat().st_size
    ):
        raise ValueError(f"Unexpected or unvalidated export: {t.model}")


def check_result(t, tasks):
    data = json.loads(t.result.read_text())
    cfg = data["config"]
    args = cfg["model_args"]
    metrics = lm_eval_util.flatten_metrics({**(data.get("groups") or {}), **data["results"]})
    missing = []
    for task in tasks:
        score = lm_eval_util.task_score(metrics, task)
        if score is None or not math.isfinite(score[1]):
            missing.append(task)
    if (
        missing
        or cfg["model"] != "vllm"
        or args["pretrained"] != str(t.model)
        or args["seed"] != sweep.SEED
        or cfg.get("limit") is not None
        or args.get("prefix_token_id") != 151645
        or args.get("add_bos_token") is not False
        or set(data["n-shot"].values()) != {0}
        or not data["n-samples"]
        or any(n["effective"] != n["original"] for n in data["n-samples"].values())
    ):
        raise ValueError(f"Unexpected base evaluation: {t.result}, missing tasks: {missing}")


def archive_root(t):
    return Path("ckpts/runs") / t.run / "ckpt"


def check_archive(t):
    payload = INDEX.read_bytes()
    if hashlib.sha256(payload).hexdigest() != omi.INDEX_B:
        raise ValueError(f"Bad archive index: {INDEX}")
    index = json.loads(payload)
    root = archive_root(t)
    prefix = f"{root}/main/iter_{STEPS['main']:07d}/"
    paths = [f["path"] for f in index["files"] if f["path"].startswith(prefix)]
    if (
        str(root) not in index["roots"]
        or prefix + ".metadata" not in paths
        or sum(name.endswith(".distcp") for name in paths) != 16
    ):
        raise ValueError(f"Missing archived Main: {root}")


def restore(arm):
    t = Target("clean", arm, "main")
    dest = t.checkpoint
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            polaris_archive.restore_tree(
                archive_root(t), Path(tmp), dest, ARCHIVE, omi.INDEX_B, subtree=Path("main")
            )
    check_checkpoint(t)


def task_names():
    cmd = 'source ladder/eval/task_sets.sh && echo "$TASKS"'
    tasks = (
        subprocess.check_output(
            ["bash", "-c", cmd], text=True, env=dict(environment(), TASK_SET="main")
        )
        .strip()
        .split(",")
    )
    if len(tasks) != 18 or len(set(tasks)) != 18:
        raise ValueError(f"Unexpected main task set: {tasks}")
    return tasks


def evaluate(t, tasks):
    if t.result.exists():
        check_result(t, tasks)
        return
    env = {**environment(), **t.environment()}
    if not t.legacy_hf and not (t.model / "export_meta.json").exists():
        check_checkpoint(t)
        subprocess.run(["bash", "ladder/eval/export.sh"], check=True, env=env)
    check_export(t)
    subprocess.run(["bash", "ladder/eval/lm_eval.sh"], check=True, env=env)
    check_result(t, tasks)


def check_runtime(env):
    for path in (
        Path(env["VENV"]) / "bin/activate",
        Path(env["VLLM_PYTHON"]),
        polaris_archive.PUBLIC_QWEN_TOKENIZER / "tokenizer.json",
        Path(env["EVAL_DATA_DIR"]),
    ):
        if not path.exists():
            raise FileNotFoundError(path)


def jobs(all_ready=False, *, random_docs=False, check=False):
    tasks = task_names() if check else None
    for t in targets(all_ready or random_docs):
        if random_docs and t.condition not in sweep.RANDOM_DOCS:
            continue
        if t.result.exists():
            if check:
                check_result(t, tasks)
            print("Already evaluated", t.key)
            continue
        deps = []
        if t.legacy_hf or (t.model / "export_meta.json").exists():
            if check:
                check_export(t)
        elif t.condition == "clean" and not t.checkpoint.exists():
            if check:
                check_archive(t)
            deps.append("restore-" + t.key)
            yield deps[0], [], {}, [
                *COMMON,
                "-c4",
                "--mem=16G",
                "-t",
                "02:00:00",
                "--wrap",
                qwen.wrapped(f"{MODULE} --restore {t.arm}"),
            ]
        else:
            if (all_ready or random_docs) and t.condition in ADDITIONAL:
                marker = t.checkpoint / "latest_checkpointed_iteration.txt"
                if not marker.exists() or int(marker.read_text()) < STEPS[t.tag]:
                    print("Not ready", t.key)
                    continue
            if check:
                check_checkpoint(t)
        yield t.key, deps, t.environment(), [
            *COMMON,
            "--gpus-per-node=1",
            "-c16",
            "--mem=128G",
            "-t",
            "03:00:00",
            "--wrap",
            qwen.wrapped(f"{MODULE} --evaluate {t.key}"),
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all-ready", action="store_true", help="include future completed arms")
    selection.add_argument(
        "--random-docs", action="store_true", help="only ready random-document checkpoints"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify local inputs without submitting")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--restore", choices=omi.STAGES, help=argparse.SUPPRESS)
    mode.add_argument("--evaluate", choices=[t.key for t in targets(True)], help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.chdir(REPO)
    if args.restore or args.evaluate:
        if os.environ.get("SLURM_JOB_QOS") != QOS:
            raise RuntimeError(f"Run workers under {QOS}")
        if args.restore:
            return restore(args.restore)
        return evaluate(next(t for t in targets(True) if t.key == args.evaluate), task_names())

    # Materialize before submitting so one missing input cannot leave a partial batch.
    graph = list(
        jobs(args.all_ready, random_docs=args.random_docs, check=args.check or args.submit)
    )
    env = environment()
    if graph and (args.check or args.submit):
        check_runtime(env)
        if any(not overrides for _, _, overrides, _ in graph) and not shutil.which("polaris-data"):
            raise FileNotFoundError("polaris-data is required to restore the clean checkpoints")
    for name, deps, overrides, _ in graph:
        print(name, ",".join(deps) or "-", overrides.get("MODEL", "CPU restore"), sep="\t")
    count = sum(bool(overrides) for _, _, overrides, _ in graph)
    print(f"{QOS}: {count} single-GPU evaluations, {len(graph)-count} CPU restores")
    if args.submit and graph:
        submit_jobs(graph, env, RESULTS / "mdv1-jobs", "mdv1-base-", retry_failed=True)


if __name__ == "__main__":
    main()
