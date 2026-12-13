"""Zero-RL phase 0: would GRPO straight from a pretrained model get a training signal? No training.

From the Megatron-LM root on Polaris:

    python3 -m ladder.rl.zero_phase0                       # print the jobs; check models and data exist
    python3 -m ladder.rl.zero_phase0 --submit              # one 1-GPU vLLM job per model
    python3 -m ladder.rl.zero_phase0_report                # afterwards: logs/zero_rl_phase0/report.md

Each model samples 64 answers at temperature 1 and top-p 1 (the GRPO rollout settings) for the first 1024 GSM8K
training problems, with the SFT prompt (task gsm8k_train) and, for the pretrained models, also after two worked
examples (gsm8k_train_fewshot). The reference is the R2 SFT model the Llama R2 Countdown GRPO runs started from
(5x5 matrix, no margin in either stage): the same GSM8K problems, plus the Countdown RL validation problems at the
512-token context of those runs, where a ±1.2 GRPO margin changed nothing. Every job passes --token-stats, so the
sampled tokens' probabilities give the fork-token share and the relative GRPO margin weights
(ladder/sft/eval/eval_vllm.py).

--rungs picks the pretrained models: r2 = the five Llama3-R2 SFN pretraining margins of the 5x5 matrix (default),
r1 = the five Llama3-R1 runs (plain, HFN / SFN d=0.02 forward and reverse). The reference is always included.
Submission journals job IDs in logs/zero_rl_phase0/jobs.tsv; rerunning reuses them and --retry-failed resubmits
failed jobs. A job skips a task whose summary.json exists (FORCE=1 redoes it).
"""

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(REPO))
ROOT = Path("/fast/users/zhuangxinlin")
CASE_ROOT = Path("logs/zero_rl_phase0")
WORKER = "bash ladder/rl/zero_phase0_stage.sh"
BASE_TASKS = "gsm8k_train gsm8k_train_fewshot"
REFERENCE_TASKS = "gsm8k_train countdown_rl_validation"

# (label, pretraining run, its TPP50 iteration)
PRETRAINED = {
    "r2": (("r2_sfn_d0", "llama3_r2_muon_lr2e-3_sfn_d0", 27500),
           ("r2_sfn_f0.02", "llama3_r2_muon_lr2e-3_sfn_d0.02", 27500),
           ("r2_sfn_f0.05", "llama3_r2_muon_lr2e-3_sfn_d0.05", 27500),
           ("r2_sfn_r0.02", "llama3_r2_muon_lr2e-3_sfn_rev_d0.02", 27500),
           ("r2_sfn_r0.05", "llama3_r2_muon_lr2e-3_sfn_rev_d0.05", 27500)),
    "r1": (("r1_plain", "llama3_r1_muon_lr2.8e-3", 17500),
           ("r1_hfn_f0.02", "llama3_r1_muon_lr2.8e-3_hfn_d0.02", 17500),
           ("r1_sfn_f0.02", "llama3_r1_muon_lr2.8e-3_sfn_d0.02", 17500),
           ("r1_hfn_r0.02", "llama3_r1_muon_lr2.8e-3_hfn_rev_d0.02", 17500),
           ("r1_sfn_r0.02", "llama3_r1_muon_lr2.8e-3_sfn_rev_d0.02", 17500)),
}
REFERENCE = ("r2_sft_d0_B_d0", "llama3_r2_muon_lr2e-3_sfn_d0_tpp50_sft_omi2_cdhalf50k_multi_x2_ep3_B_d0")
DATA_FILES = ("gsm8k/main/train-00000-of-00001.parquet", "rlvr/countdown_half50k_k4_multi.json")


def latest_export(sft_run, out_root):
    """The SFT run's highest exported iteration, hf/iter_<N> (the final one: the GRPO starting point)."""
    hf = out_root / "sft" / sft_run / "hf"
    iters = sorted((int(p.name[5:]), p) for p in hf.glob("iter_*") if p.name[5:].isdecimal())
    return iters[-1][1] if iters else hf / "iter_<missing>"


def models(rungs, out_root):
    """(label, HF model directory, tasks), pretrained models of the rungs first, then the SFT reference."""
    from ladder.polaris_archive import map_path

    out = [(label, Path(map_path(out_root / "runs" / run)) / "hf" / f"tpp50_iter{it}", BASE_TASKS)
           for rung in rungs for label, run, it in PRETRAINED[rung]]
    out.append((REFERENCE[0], latest_export(REFERENCE[1], out_root), REFERENCE_TASKS))
    return out


def labels():
    """Every label in report order (zero_phase0_report sorts by it)."""
    return [label for rung in ("r2", "r1") for label, _, _ in PRETRAINED[rung]] + [REFERENCE[0]]


def missing_models(model_dirs):
    """HF model directories without config.json (not exported, or moved to object storage)."""
    return [str(d) for d in model_dirs if not (Path(d) / "config.json").is_file()]


def missing_data(data_root):
    return [str(data_root / f) for f in DATA_FILES if not (data_root / f).is_file()]


def jobs(rungs, out_root, qos, hours):
    for label, model, tasks in models(rungs, out_root):
        resources = ["-N1", "--ntasks-per-node=1", "--gpus-per-node=1", "-c16", "--mem=128G",
                     f"--qos={qos}", "-t", f"{hours}:00:00", "--wrap", "srun --ntasks=1 ht-run " + WORKER]
        env = {"MODEL": str(model), "OUT_DIR": str(REPO / CASE_ROOT / label), "TASKS": tasks}
        yield label, [], env, resources


def environment(data_root):
    env = dict(os.environ)
    for key in ("MODEL", "OUT_DIR", "TASKS", "TEMPERATURE", "EVAL_DIR", "FORCE", "DRY_RUN"):
        env.pop(key, None)
    env.update(DATA_ROOT=str(data_root), VLLM_PYTHON=str(ROOT / "envs/vllm/bin/python"),
               NUM_SAMPLES="64", MAX_PROBLEMS="1024", SEED="1234")
    return env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rungs", nargs="+", choices=sorted(PRETRAINED), default=["r2"])
    parser.add_argument("--out-root", type=Path, default=ROOT / "ckpts")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--qos", default="polaris_idle")
    parser.add_argument("--hours", type=int, default=8)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--retry-failed", action="store_true", help="resubmit failed jobs of the journal")
    parser.add_argument("--skip-missing", action="store_true", help="submit the models that exist, skip the rest")
    args = parser.parse_args(argv)
    os.chdir(REPO)
    graph = list(jobs(args.rungs, args.out_root, args.qos, args.hours))
    if args.submit and not args.skip_missing:
        from ladder.polaris_archive import ensure_local

        ensure_local(*(env["MODEL"] for _, _, env, _ in graph))
    gone_models = missing_models(env["MODEL"] for _, _, env, _ in graph)
    gone_data = missing_data(args.data_root)
    for name, _, env, options in graph:
        print(name, env["MODEL"], env["TASKS"], " ".join(options), sep="\t")
    for path in gone_models + gone_data:
        print(f"MISSING {path}", file=sys.stderr)
    if not args.submit:
        return
    if gone_data or (gone_models and not args.skip_missing):
        raise SystemExit("not submitted: missing models or data (see above); --skip-missing drops missing models. "
                         "GSM8K train is HF openai/gsm8k main/train-00000-of-00001.parquet; the Countdown pool is "
                         "written by ladder/rl/prepare_countdown.py (ladder/rl/README.md)")
    graph = [job for job in graph if job[2]["MODEL"] not in gone_models]
    from ladder.margin.run_r2_margin_matrix import submit_jobs

    submit_jobs(graph, environment(args.data_root), CASE_ROOT, "zr0-", retry_failed=args.retry_failed)


if __name__ == "__main__":
    main()
