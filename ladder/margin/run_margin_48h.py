"""Polaris Qwen3 R2 follow-up. Default is an offline preview, never a submission."""

import argparse
import json
import os
import shlex
from pathlib import Path

from ladder.margin import run_omi2_scaling as omi
from ladder.margin import run_pretrain_data as data
from ladder.margin import run_qwen3_r2_margin_matrix as qwen
from ladder.margin.pretrain_data import COMBINED, SEED
from ladder.margin.report_qwen3_r2_margin_matrix import read_scores, write_table
from ladder.margin.run_r2_margin_matrix import REPO, ROOT, TRAIN_SCRIPT, submit_jobs

LOG = Path("logs/qwen3_r2_margin_48h")
OUT = ROOT / "ckpts" / data.NAME
BASE = REPO / "logs/pretrain_evals"
STD = "--qos=polaris_std_zhuangxinlin"
PRETRAIN = [
    "-N2",
    "--gpus-per-node=8",
    STD,
    "--kill-on-invalid-dep=yes",
    "-t",
    "12:00:00",
    TRAIN_SCRIPT,
]
SFT = [STD if x == "--qos=polaris_idle" else x for x in qwen.SFT]
CONDITIONS = ("rep20", "clean", "noise50")
# Existing 18-task base results were checked separately from the generation reports.
BACKFILL = (
    ("rep20", "0FR", "tpp50"),
    ("noise50", "R", "main"),
    ("noise50", "0FR", "tpp50"),
    ("rep2", "FR", "tpp50"),
    ("rep5", "0F", "tpp50"),
    ("noise10", "0FR", "tpp50"),
)
BASE_BODY = """
if [[ -s "$EVAL_ROOT/$RUN/${TAGS}_iter${ITERS}_main/results.json" ]]; then
    echo "Using existing $RUN $TAGS $ITERS evaluation"
    exit 0
fi
bash ladder/eval/export.sh
export MODEL="$OUT_ROOT/runs/$RUN/hf/${TAGS}_iter${ITERS}"
TASK_SET=main bash ladder/eval/lm_eval.sh
"""


def environment():
    env = data.environment()
    for key in (
        "BRANCH_PARENT",
        "FORK_ITER",
        "SAVE_KEEP",
        "LIMIT",
        "TASK_SET",
        "TASKS",
        "TOKENS",
        "NUM_FEWSHOT",
        "MODEL_ARGS",
        "LOG_SAMPLES",
        "GPUS",
        "TAGS",
        "ITERS",
        "TOP_P",
        "TEMPERATURE",
        "SKIP_GREEDY",
        "EVAL_STEP",
        "SFT_EVAL_RESUME_ONLY",
    ):
        env.pop(key, None)
    # Do not inherit command-line overrides from a previous interactive sbatch.
    return {k: v for k, v in env.items() if not k.startswith("SBATCH_")}


def historical(condition, direction):
    name = omi.pretrain(SEED, direction)
    return name if condition == "clean" else f"{name}_{condition}"


def margin(direction):
    _, d, reverse = omi.STAGES[direction]
    return dict(MARGIN_D=d, MARGIN_REVERSE=reverse)


def base_job(key, deps, run, direction, tag):
    params = dict(
        margin(direction),
        RUN=run,
        TAGS=tag,
        ITERS="22000" if tag == "main" else "27500",
        EVAL_ROOT=str(BASE),
    )
    return "base-" + key, deps, params, [*qwen.EVAL, "--wrap", qwen.wrapped(BASE_BODY)]


def history():
    for condition, directions, tag in BACKFILL:
        for pre in directions:
            run = historical(condition, pre)
            yield base_job(f"{condition}-{pre}-{tag}", [], run, pre, tag)


def jobs():
    """Order training waves by success. No training job depends on an evaluation."""
    yield from history()
    barrier = []
    # Each endpoint is (key, run directory name, final pretraining margin).
    extra = []
    for phase in "ABCD":
        endpoints = []
        for condition in COMBINED if phase == "D" else CONDITIONS:
            pair = []
            for final in "0R" if phase == "B" else "FR":
                key = f"{phase}-{condition}-{final}"
                run = f"{omi.pretrain(SEED, final)}_m48_{phase}_{condition}"
                params = dict(margin(final), ENTRY="ladder/train.sh", GPUS_PER_NODE="8", RUN=run)
                if condition != "clean":
                    params["MARGIN_DATA"] = condition
                if phase in "AB":
                    parent = historical(condition, "0" if phase == "A" else "F")
                    params["BRANCH_PARENT"] = str(OUT / "runs" / parent / "ckpt/main")
                    parents = barrier
                else:
                    if phase == "C":
                        params["INIT_SEED"] = "2345"
                    stable = "main-" + key
                    train = dict(
                        params,
                        MODE="stable",
                        STOP_TPP="50",
                        EXTRA_ARGS="--save-retain-interval 22000",
                    )
                    yield stable, barrier, train, PRETRAIN
                    yield base_job(stable, [stable], run, final, "main")
                    parents = [stable]
                branch = "decay-" + key
                yield branch, parents, dict(params, MODE="branch", TPP="50"), PRETRAIN
                yield base_job(branch, [branch], run, final, "tpp50")
                pair.append(branch)
                endpoints.append((key, run, final))
            barrier = pair

        # Fill each 8 x 4 GPU wave. Six historical positive SFTs, and four
        # positive SFTs from A on the same parents as their zero counterparts.
        if phase == "A":
            extra = [arm for arm in endpoints if arm[0].startswith(("A-clean-", "A-rep20-"))]
        if phase != "D":
            pre = {"A": "0", "B": "F", "C": "R"}[phase]
            extra_now = [(f"old-{c}-{pre}", historical(c, pre), pre) for c in ("rep20", "noise50")]
        else:
            extra_now = extra
        wave = []
        for fin, arms in (("0", endpoints), ("F", extra_now)):
            for key, run, pre in arms:
                params = omi.settings(SEED, 500000, 1, pre + fin)
                params["PRETRAIN_RUN"] = run
                name = f"sft-{key}-{fin}"
                yield name, barrier, params, SFT
                wave.append(name)
                yield (
                    "eval-" + name,
                    [name],
                    params,
                    [*qwen.EVAL, "--wrap", qwen.wrapped(omi.EVALUATE)],
                )
        barrier = wave


def lanes(graph):
    """Eight single-GPU lanes. A failed evaluation must not cancel an unrelated one."""
    idle = [name for name, _, _, _ in graph if name.startswith(("base-", "eval-"))]
    return dict(zip(idle[8:], idle))


def check_input(path, step):
    tracker = path / "latest_checkpointed_iteration.txt"
    folder = path / f"iter_{step:07d}"
    if not tracker.is_file() or tracker.read_text().strip() != str(step):
        raise ValueError(f"Expected step {step} at {path}")
    if not (folder / ".metadata").is_file() or not any(folder.glob("*.distcp")):
        raise ValueError(f"Incomplete distributed checkpoint: {folder}")


def preflight(graph):
    data.preflight()
    inputs = set()
    for name, deps, env, _ in graph:
        if "BRANCH_PARENT" in env:
            inputs.add((Path(env["BRANCH_PARENT"]), 22000))
        if name.startswith("base-") and not deps:
            inputs.add((OUT / "runs" / env["RUN"] / "ckpt" / env["TAGS"], int(env["ITERS"])))
        if name.startswith("sft-old-"):
            inputs.add((OUT / "runs" / env["PRETRAIN_RUN"] / "ckpt/tpp50", 27500))
    for path, step in sorted(inputs):
        check_input(path, step)
    fs = os.statvfs(OUT)
    print(
        f"Verified {len(inputs)} parents. Free: {fs.f_bavail * fs.f_frsize / 2**30:.1f} GiB, {fs.f_favail} inodes."
    )


def base_result(env):
    """Find the exact main-suite export, even when the summary also lists other iterations."""
    run, tag, it = (env[k] for k in ("RUN", "TAGS", "ITERS"))
    folder = BASE / run
    result = folder / f"{tag}_iter{it}_main/results.json"
    summary = folder / "summary.jsonl"
    if not result.is_file() or not summary.is_file():
        return None
    for line in reversed(summary.read_text().splitlines()):
        row = json.loads(line)
        if (row["run"], row["tag"], row["iteration"], row["task_set"]) != (
            run,
            tag,
            int(it),
            "main",
        ):
            continue
        if len(row["tasks"]) != 18 or row.get("limit") is not None:
            raise ValueError(f"Unexpected suite: {result}")
        return {task: row["score/" + task] for task in row["tasks"]}
    return None


def report(graph):
    base, sft = [], []
    for name, _, env, _ in graph:
        if name.startswith("base-"):
            scores = base_result(env)
            if not scores:
                raise ValueError(f"Missing main evaluation for {name}")
            base.append(dict(job=name, run=env["RUN"], step=env["ITERS"], **scores))
        elif name.startswith("eval-"):
            run = f"{env['PRETRAIN_RUN']}_tpp50_sft_{env['SFT_TAG']}_B_d{env['SFT_MARGIN_D']}"
            for tasks in (("gsm8k", "math"), ("harp_multi",)):
                _, rows = read_scores(REPO / data.LOG / "evals", run, "iter_2500", tasks, "0.6")
                for task, scores in rows.items():
                    sft.append(
                        dict(
                            job=name, run=run, task=task, **{k: 100 * v for k, v in scores.items()}
                        )
                    )
    LOG.mkdir(parents=True, exist_ok=True)
    write_table(LOG / "base.csv", base)
    write_table(LOG / "sft_pct.csv", sft)
    print(f"Collected {len(base)} base evaluations and {len(sft)} task rows in {LOG}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="read-only validation on Polaris")
    mode.add_argument("--submit", action="store_true", help="submit or resume the checked graph")
    mode.add_argument("--report", action="store_true", help="collect completed evaluations locally")
    args = parser.parse_args()
    os.chdir(REPO)
    graph = list(jobs())
    if args.report:
        report(graph)
        return
    limits = lanes(graph)
    if args.submit or args.check:
        # Backfill jobs have no data consumers. Preserve each lane's ordering on retries.
        done = {name for name, _, params, _ in history() if base_result(params)}
        graph = [job for job in graph if job[0] not in done]
        for name, prior in list(limits.items()):
            while prior in done:
                prior = limits.get(prior)
            limits[name] = prior
        print(f"Already evaluated: {len(done)} backfills. Graph: {len(graph)} jobs.")
        preflight(graph)
    if args.submit:
        env = environment()
        data.prepare_indices(env, publish=True)
        submit_jobs(graph, env, LOG, "m48-", retry_failed=True, afterany=limits)
    elif not args.check:
        for name, deps, env, cmd in graph:
            print(
                name,
                ",".join(deps) or "-",
                limits.get(name, "-"),
                env,
                shlex.join(cmd).replace("\n", " ; "),
                sep="\t",
            )


if __name__ == "__main__":
    main()
