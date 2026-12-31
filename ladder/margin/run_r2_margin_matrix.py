"""From the Megatron checkout: python3 ladder/margin/run_r2_margin_matrix.py [--submit].

Print the Polaris dependency graph by default. Submission records job IDs under logs/r2_sfn_5x5
so rerunning after an interrupted submission continues the same graph.
"""
import argparse
import fcntl
import os
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
ROOT = Path("/fast/users/zhuangxinlin")
STAGES = (("zero", "0", "0"), ("f02", "0.02", "0"), ("f05", "0.05", "0"),
          ("r02", "0.02", "1"), ("r05", "0.05", "1"))
SFT_TAG = "omi2_cdhalf50k_multi_x2_ep3"
WORKER = "bash ladder/margin/r2_matrix_stage.sh"
CASE_ROOT = "logs/r2_sfn_5x5"
TRAIN_SCRIPT = "ladder/launch/slurm.sbatch"
WRAPPED = "srun --ntasks=1 ht-run " + WORKER


def pre_name(stage):
    _, d, reverse = stage
    return "llama3_r2_muon_lr2e-3_sfn" + ("_rev" if reverse == "1" else "") + "_d" + d


def sft_name(pre, sft, tag=SFT_TAG):
    _, d, reverse = sft
    return pre_name(pre) + "_tpp50_sft_" + tag + "_B" + ("_rev" if reverse == "1" else "") + "_d" + d


def jobs():
    data = str(ROOT / "data")
    yield "data", [], {"DATA_ROOT": data, "RAYON_NUM_THREADS": "12"}, ["-N1", "-c12", "--mem=96G", "-t", "04:00:00",
        "--wrap", WORKER + " data"]
    ends = []
    for pre in STAGES:
        key, d, reverse = pre
        env = {"MARGIN_D": d, "MARGIN_REVERSE": reverse}
        pre_resources = ["-N2", "-t", "24:00:00", TRAIN_SCRIPT]
        yield "main-" + key, [], dict(env, MODE="stable", STOP_TPP="50", EXTRA_ARGS="--save-retain-interval 22000"), pre_resources
        branch = "tpp50-" + key
        yield branch, ["main-" + key], dict(env, MODE="branch", TPP="50"), pre_resources
        eval_resources = ["-N1", "--ntasks-per-node=1", "--gpus-per-node=1", "-c16", "--mem=128G",
                          "--qos=polaris_idle", "-t", "48:00:00", "--wrap"]
        reference = "pre-eval-" + key
        yield reference, [branch], dict(env, DATA_ROOT=data), [*eval_resources, WRAPPED + " pretrained"]
        ends.append(reference)
        for sft_key, sft_d, sft_reverse in STAGES:
            pair = key + "-" + sft_key
            params = dict(env, SFT_MARGIN_D=sft_d, SFT_MARGIN_REVERSE=sft_reverse)
            train = "sft-" + pair
            yield train, [branch, "data"], dict(params, ENTRY=WORKER.removeprefix("bash "), GPUS_PER_NODE="4"), [
                "-N1", "--gpus-per-node=4", "-c64", "--mem=256G", "--qos=polaris_idle", "-t", "24:00:00", TRAIN_SCRIPT]
            end = "eval-" + pair
            yield end, [train], dict(params, DATA_ROOT=data), [*eval_resources, WRAPPED + " final"]
            ends.append(end)
    yield "plot", ends, {}, ["-N1", "-c8", "--mem=96G", "-t", "24:00:00", "--wrap", WORKER + " plot"]


def matrix_environment():
    env = dict(os.environ, CONFIG="llama3_r2", OPT="muon", LR="2e-3", SEED="1234", HEAD="sfn",
               HEAD_SCALE="60", SFN_WEIGHT="1e-3", PRETRAIN_TAG="tpp50", SFT_TAG=SFT_TAG,
               VENV=str(ROOT / "envs/megatron"), VLLM_PYTHON=str(ROOT / "envs/vllm/bin/python"),
               TOKENIZER=str(ROOT / "tokenizers/llama-3"), OUT_ROOT=str(ROOT / "ckpts"),
               SFT_DATA_DIR=str(ROOT / "data/sft_megatron" / (SFT_TAG + "_llama3")), SFT_GBS="312",
               SFT_EVAL="1", SFT_TOKENS_PER_RANK="16384", EVAL_ROOT=str(REPO / CASE_ROOT / "evals"))
    # Always pick the historical R2 pretraining corpus, even if the caller was running SFT or a mix sweep.
    base = "/fast/public/datasets/megatron_data/llama3/climbmix_v1_m1"
    env.update(TRAIN_DATA=base + "/train_merged", VALID_DATA=base + "/val_all/val")
    for k in ("VALID_SETS", "VALID_NAMES", "RUN", "PRETRAIN_RUN", "EXTRA_ARGS", "DRY_RUN", "MODEL",
              "SFT_MARGIN_D", "SFT_MARGIN_REVERSE", "MAX_PROBLEMS", "EVAL_DIR", "FORCE", "EVAL_ONLY"):
        env.pop(k, None)
    return env


def submit_jobs(graph, env, run_dir, prefix, retry_failed=False, *, afterany=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "jobs.tsv").open("a+") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX)
        journal.seek(0)
        ids = dict(line.rstrip().split("\t") for line in journal if line.strip())
        live = subprocess.check_output(["squeue", "--me", "-h", "-o", "%j|%i"], text=True)
        active = dict(line.split("|", 1) for line in live.splitlines())
        failed, completed = set(), set()
        if retry_failed and ids:
            states = subprocess.check_output(["sacct", "-XnP", "-j", ",".join(ids.values()),
                                              "-o", "JobIDRaw,State"], text=True)
            for line in states.splitlines():
                jobid, state = line.split("|")
                if state == "COMPLETED":
                    completed.add(jobid)
                if state.split()[0].rstrip("+") in {"FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                                                     "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED"}:
                    failed.add(jobid)
        for name, deps, overrides, args in graph:
            if name in ids and ids[name] not in failed:
                continue
            jobname = prefix + name
            jobid = active.get(jobname)
            if not jobid:
                cmd = ["sbatch", "--parsable", "-A", "polaris", "-p", "polaris", "-J", jobname,
                       "--open-mode=append", "-o", str(run_dir / "%x-%j.out")]
                conditions = []
                parents = [ids[k] for k in deps if ids[k] not in completed]
                if parents:
                    conditions.append("afterok:" + ":".join(parents))
                # Optional resource ordering, independent of the success of the previous job.
                prior = (afterany or {}).get(name)
                if prior and ids[prior] not in completed | failed:
                    conditions.append("afterany:" + ids[prior])
                if conditions:
                    cmd += ["--dependency=" + ",".join(conditions)]
                jobid = subprocess.check_output(cmd + args, env={**env, **overrides}, text=True).strip().split(";")[0]
            if not jobid.isdecimal():
                raise RuntimeError(f"Invalid job ID for {name}: {jobid!r}")
            ids[name] = jobid
            journal.write(f"{name}\t{jobid}\n")
            journal.flush()
            os.fsync(journal.fileno())
            print(name, jobid, flush=True)


def submit():
    submit_jobs(jobs(), matrix_environment(), Path(CASE_ROOT), "r2mx-")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    if args.submit:
        submit()
    else:
        for job, parents, env, options in jobs():
            print(job, ",".join(parents) or "-", env, " ".join(options), sep="\t")
