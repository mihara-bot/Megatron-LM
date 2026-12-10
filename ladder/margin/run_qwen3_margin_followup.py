"""Plan or submit the Qwen3 SFN seed replication, Fresh Grid sweep and R3 scale check.

python3 -m ladder.margin.run_qwen3_margin_followup [--through r2|r3|weak] [--submit]
Without --submit this only prints the dependency graph. The default stops after R3.
R2 uses the published seed 1234 and trains 2345/3456. R3 uses 1234. The optional
weak phase adds two SFT margins to each of the seven original pretraining starts.
Rerun with the same or a later --through to resume or extend the jobs.tsv journal.
"""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

from ladder.margin import run_qwen3_r2_margin_matrix as original
from ladder.margin.run_r2_margin_matrix import REPO, ROOT, TRAIN_SCRIPT, submit_jobs

RUN_DIR = Path("logs/qwen3_margin_followup")
ARMS = tuple(s for s in original.STAGES if s[0] in ("zero", "f02", "r02"))
WEAK = (("r005", "0.005", "1"), ("r010", "0.01", "1"))
OLD_SEED = 1234
NEW_SEEDS = (2345, 3456)
TPP50 = {"r2": 27500, "r3": 35000}
DATA = ROOT / "data/sft_megatron" / (original.TAG + "_qwen3")
REPORT = "python -m ladder.margin.report_qwen3_margin_followup"


def run_name(rung, seed, pre, fin=None):
    legacy = rung == "r2" and seed == OLD_SEED
    return original.model_name(pre, fin, config="qwen3_" + rung, seed=None if legacy else seed)


def data_dir(seed):
    return DATA if seed == OLD_SEED else DATA.with_name(DATA.name + f"_order{seed}")


def training_env(rung, seed, pre):
    name = run_name(rung, seed, pre)
    return dict(CONFIG="qwen3_" + rung, SEED=str(seed), RUN=name, PRETRAIN_RUN=name,
                PRETRAIN_DATA_CACHE=str(ROOT / "ckpts/runs" / name / "data_cache"),
                MARGIN_D=pre[1], MARGIN_REVERSE=pre[2], TPP50_ITER=str(TPP50[rung]),
                SFT_DATA_DIR=str(data_dir(seed)), MBS="8" if rung == "r2" else "4",
                SFT_TOKENS_PER_RANK="16384" if rung == "r2" else "8192")


def report_job(phase, deps):
    return ("report-" + phase, deps, {}, [*original.CPU, "-c4", "--mem=32G", "-t", "08:00:00",
            "--wrap", original.wrapped(f"{REPORT} {phase}")])


def sft_jobs(prefix, fin, env, deps):
    key = prefix + "-" + fin[0]
    settings = dict(env, SFT_MARGIN_D=fin[1], SFT_MARGIN_REVERSE=fin[2])
    yield "sft-" + key, deps, dict(settings, GPUS_PER_NODE="4", ENTRY="ladder/margin/r2_matrix_stage.sh"), original.SFT
    yield ("eval-" + key, ["sft-" + key], settings,
           [*original.EVAL, "--wrap", original.wrapped(original.evaluation_body("final", original.TEMPS))])


def replication(rung, seeds, deps):
    for seed in seeds:
        ready = deps
        if seed in NEW_SEEDS:
            data = f"order-{seed}"
            yield (data, deps, dict(SFT_SHUFFLE_SEED=str(seed), SFT_DATA_DIR=str(data_dir(seed))),
                   [*original.CPU, "-c16", "--mem=128G", "-t", "06:00:00", "--wrap", original.wrapped(original.DATA_JOB)])
            ready = [data]
        for pre in ARMS:
            key = f"{rung}-{seed}-{pre[0]}"
            env = training_env(rung, seed, pre)
            fork = TPP50[rung] * 4 // 5
            resources = ["-N2" if rung == "r2" else "-N4", "--kill-on-invalid-dep=yes", "-t", "48:00:00", TRAIN_SCRIPT]
            yield ("main-" + key, deps, dict(env, MODE="stable", STOP_TPP="50",
                   EXTRA_ARGS=f"--save-retain-interval {fork}"), resources)
            branch = "tpp50-" + key
            yield branch, ["main-" + key], dict(env, MODE="branch", TPP="50"), resources
            parents = [branch, *ready]
            ref = "pre-eval-" + key
            yield (ref, parents, env,
                   [*original.EVAL, "--wrap", original.wrapped(original.evaluation_body("pretrained", original.TEMPS))])
            for fin in ARMS:
                yield from sft_jobs(key, fin, env, parents)


def evaluation_jobs(plan):
    return [key for key, *_ in plan if key.startswith(("eval-", "pre-eval-"))]


def legacy_dependency():
    """Attach to the original plot when submitting early; finished outputs also survive Slurm history expiry."""
    folder = REPO / original.RUN_DIR
    journal = folder / "jobs.tsv"
    if journal.is_file():
        job = dict(line.split() for line in journal.read_text().splitlines()).get("plot")
        if job and job.isdecimal():
            active = subprocess.check_output(["squeue", "--me", "-h", "-o", "%i|%j"], text=True).splitlines()
            if f"{job}|q2mx-plot" in active:
                return ["--dependency=afterok:" + job]
    if (folder / "plots/matrix_pass@64.pdf").is_file():
        return []
    raise RuntimeError(f"Original Qwen3 matrix has no final plot or active plot job in {journal}")


def jobs(through="r3", legacy_dep=()):
    ready = "original-ready"
    marker = shlex.quote(str(REPO / original.RUN_DIR / "plots/matrix_pass@64.pdf"))
    yield ready, [], {}, [*original.CPU, "-c1", "--mem=1G", "-t", "00:10:00", *legacy_dep, "--wrap", f"test -s {marker}"]
    r2 = list(replication("r2", NEW_SEEDS, [ready]))
    yield from r2

    # Reuse the original Fresh Grid scores at T=0.6 and restore any missing HF
    # export from its checkpoint before evaluating the other five temperatures.
    sweep = original.fresh_grid_body([t for t in original.TEMPS if t != "0.6"])
    ends = []
    for pre in original.STAGES:
        for fin in (None, *original.STAGES):
            run = run_name("r2", OLD_SEED, pre, fin)
            key = "grid-" + pre[0] + "-" + (fin[0] if fin else "pretrained")
            base, ckpt = ("sft", "iter_8652") if fin else ("runs", "tpp50_iter27500")
            model = ROOT / "ckpts" / base / run / "hf" / ckpt
            env = training_env("r2", OLD_SEED, pre)
            if fin:
                env.update(SFT_MARGIN_D=fin[1], SFT_MARGIN_REVERSE=fin[2])
            env.update(MODEL=str(model), TARGET="sft" if fin else "pretrained")
            body = ('if [[ ! -s "$MODEL/config.json" || ! -s "$MODEL/export_meta.json" ]]; then\n'
                    '  ITERS=latest bash ladder/sft/export.sh\nfi\n' + sweep)
            yield key, [ready], env, [*original.EVAL, "--wrap", original.wrapped(body)]
            ends.append(key)
    yield report_job("grid", ends)
    yield report_job("r2", [*evaluation_jobs(r2), "report-grid"])
    if through == "r2":
        return
    r3 = list(replication("r3", (OLD_SEED,), ["report-r2"]))
    yield from r3
    yield report_job("r3", evaluation_jobs(r3))
    if through == "weak":
        ends = []
        for pre in original.STAGES:
            for fin in WEAK:
                key = "weak-" + pre[0]
                yield from sft_jobs(key, fin, training_env("r2", OLD_SEED, pre), ["report-r3"])
                ends.append("eval-" + key + "-" + fin[0])
        yield report_job("weak", ends)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--through", choices=("r2", "r3", "weak"), default="r3")
    args = parser.parse_args()
    os.chdir(REPO)
    graph = jobs(args.through, legacy_dependency() if args.submit else ())
    if args.submit:
        env = original.environment()
        env["EVAL_ROOT"] = str(REPO / RUN_DIR / "evals")
        submit_jobs(graph, env, RUN_DIR, "qmf-", retry_failed=True)
    else:
        for name, deps, env, options in graph:
            print(name, ",".join(deps) or "-", env, shlex.join(options).replace("\n", " ; "), sep="\t")


if __name__ == "__main__":
    main()
