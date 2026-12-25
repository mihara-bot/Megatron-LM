"""CPU-only tests for the pretraining eval scripts (ladder/EVAL.md): export.sh, lm_eval.sh, run_eval.sh (DRY_RUN plans)
and lm_eval_util.py (token convention, result collection).

    python -m pytest ladder/tests/test_eval_scripts.py -p no:cacheprovider -o addopts=""

No GPU, SLURM, Megatron, vLLM or lm-eval needed: the scripts run with DRY_RUN=1 and lm_eval_util.py is stdlib only.
"""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ladder" / "eval"))

import lm_eval_util as util  # noqa: E402

SCRUB = ("HEAD", "MARGIN_D", "MARGIN_REVERSE", "HEAD_SCALE", "SFN_WEIGHT", "CONFIG", "OPT", "LR", "RUN", "TAGS", "ITERS",
         "TOKENIZER", "OUT_ROOT", "FORCE", "ALLOW_UNFINISHED", "MODEL", "TASK_SET", "TASKS", "NUM_FEWSHOT", "LIMIT",
         "TOKENS", "EVAL_DIR", "EVAL_ROOT", "EVAL_DATA_DIR", "VLLM_PYTHON", "LOG_SAMPLES", "MODEL_ARGS", "ALLOW_HF_MISMATCH",
         "CHAINS", "RUNGS", "IDLE", "STEPS", "MODE", "TPP", "STOP_TPP", "DRY_RUN", "RESID", "MHC_FUSED",
         "MHC_RECOMPUTE", "GPUS", "CUDA_VISIBLE_DEVICES", "EVAL_GPUS")
SMALL = ("hellaswag,arc_easy,arc_challenge,piqa,winogrande,openbookqa,sciq,boolq,lambada_openai,copa,social_iqa,"
         "commonsense_qa")
EXTRA6 = "mmlu_continuation,mmlu,race,record,multirc,truthfulqa_mc2"
MAIN = ("lambada_standard,lambada_openai,hellaswag,piqa,ladder_csqa_cloze,xstorycloze_en,triviaqa,ladder_mmlu_cloze,"
        "mmlu_continuation,arc_easy,arc_challenge,sciq,record,squad_completion,ladder_gsm8k_bpb,ladder_math500_bpb,"
        "ladder_mbpp_bpb,ladder_humaneval_bpb")
RUN = "llama3_r1_muon_lr2.8e-3_hfn_d0.02"


def run_script(script, env, dry=True):
    full = {k: v for k, v in os.environ.items() if k not in SCRUB}
    if dry:
        full["DRY_RUN"] = "1"
    full.update({k: str(v) for k, v in env.items()})
    return subprocess.run(["bash", script], cwd=REPO, env=full, capture_output=True, text=True)


def plus_lines(text):
    return [line[2:] for line in text.splitlines() if line.startswith("+ ")]


def make_tag(run_dir, tag, latest, cmd=None, iters=()):
    ckpt = run_dir / "ckpt" / tag
    ckpt.mkdir(parents=True)
    (ckpt / "latest_checkpointed_iteration.txt").write_text(str(latest))
    for it in iters:
        (ckpt / f"iter_{it:07d}").mkdir()
    if cmd is not None:
        (run_dir / f"cmd_{tag}_20261126-000000.sh").write_text(
            f"pretrain_gpt.py --tokenizer-model /tok/llama-3 {cmd}\n")
    return ckpt


def make_run(tmp_path):
    """A run with a stable run stopped at STOP_TPP=50, a finished TPP50 branch and a TPP20 branch still running."""
    run_dir = tmp_path / "runs" / RUN
    make_tag(run_dir, "main", 14000, "--train-iters 35000 --exit-interval 14000", iters=(2800, 5600, 11200, 14000))
    make_tag(run_dir, "tpp50", 17500, "--train-iters 35000 --exit-interval 17500", iters=(17500,))
    make_tag(run_dir, "tpp20", 6300, "--train-iters 35000 --exit-interval 7000", iters=(6300,))
    return run_dir


EXPORT_ENV = {"CONFIG": "llama3_r1", "LR": "2.8e-3", "HEAD": "hfn", "MARGIN_D": "0.02"}


# ---- export.sh -------------------------------------------------------------------------------------
def test_export_final_checkpoints(tmp_path):
    run_dir = make_run(tmp_path)
    res = run_script("ladder/eval/export.sh", {**EXPORT_ENV, "OUT_ROOT": tmp_path})
    assert res.returncode == 0, res.stderr
    lines = plus_lines(res.stdout)
    assert len(lines) == 1                                  # main is mid-schedule, tpp20 still running
    line = lines[0]
    assert "HEAD=hfn MARGIN_D=0.02 MARGIN_REVERSE=0" in line and f"CKPT={run_dir}/ckpt/tpp50 " in line
    assert "ITER=17500 " in line and f"OUT={run_dir}/hf/tpp50_iter17500 " in line
    assert "TOKENIZER=/tok/llama-3 " in line                 # the training run's tokenizer
    assert line.endswith("bash ladder/export/export_hf.sh")
    assert "main: latest checkpoint 14000, but the LR decays to 0 at 35000" in res.stdout
    assert "tpp20: latest checkpoint 6300, but the LR decays to 0 at 7000" in res.stdout
    assert res.stdout.rstrip().endswith(f"{run_dir}/hf/tpp50_iter17500")

    res = run_script("ladder/eval/export.sh", {**EXPORT_ENV, "OUT_ROOT": tmp_path, "ALLOW_UNFINISHED": "1"})
    assert [l.split("OUT=")[1].split()[0] for l in plus_lines(res.stdout)] == [
        f"{run_dir}/hf/{t}" for t in ("main_iter14000", "tpp20_iter6300", "tpp50_iter17500")]

    (run_dir / "ckpt" / "main" / "latest_checkpointed_iteration.txt").write_text("35000")   # stable run finished
    res = run_script("ladder/eval/export.sh", {**EXPORT_ENV, "OUT_ROOT": tmp_path, "TAGS": "main"})
    lines = plus_lines(res.stdout)
    assert len(lines) == 1 and f"OUT={run_dir}/hf/main_iter35000 " in lines[0]


def test_export_iters_and_skips(tmp_path):
    run_dir = make_run(tmp_path)
    ok = run_dir / "hf" / "main_iter5600"
    ok.mkdir(parents=True)
    (ok / "export_meta.json").write_text(json.dumps({"validation": {"passed": True}}))
    bad = run_dir / "hf" / "main_iter11200"
    bad.mkdir()
    (bad / "export_meta.json").write_text(json.dumps({"validation": {"passed": False}}))
    res = run_script("ladder/eval/export.sh", {**EXPORT_ENV, "OUT_ROOT": tmp_path, "TAGS": "main", "ITERS": "all"})
    assert res.returncode == 0, res.stderr
    assert [l.split("ITER=")[1].split()[0] for l in plus_lines(res.stdout)] == ["2800", "11200", "14000"]
    assert "iteration 5600: " in res.stdout and "already exported" in res.stdout
    res = run_script("ladder/eval/export.sh", {**EXPORT_ENV, "OUT_ROOT": tmp_path, "TAGS": "main", "ITERS": "all",
                                               "FORCE": "1"})
    assert len(plus_lines(res.stdout)) == 4
    res = run_script("ladder/eval/export.sh", {**EXPORT_ENV, "OUT_ROOT": tmp_path, "TAGS": "tpp20", "ITERS": "6300",
                                               "TOKENIZER": "/other"})
    lines = plus_lines(res.stdout)
    assert len(lines) == 1 and "ITER=6300 " in lines[0] and "TOKENIZER=/other " in lines[0]


def test_export_no_cmd_file_and_no_run(tmp_path):
    run_dir = tmp_path / "runs" / RUN
    make_tag(run_dir, "tpp50", 17500)                        # copied run: no cmd_tpp50_*.sh
    res = run_script("ladder/eval/export.sh", {**EXPORT_ENV, "OUT_ROOT": tmp_path})
    assert res.returncode == 0 and not plus_lines(res.stdout)
    assert "no cmd_tpp50_*.sh" in res.stdout
    res = run_script("ladder/eval/export.sh", {**EXPORT_ENV, "OUT_ROOT": tmp_path, "ALLOW_UNFINISHED": "1"})
    line = plus_lines(res.stdout)[0]
    assert "TOKENIZER=/fast/users/zhuangxinlin/tokenizers/llama-3 " in line   # family default
    res = run_script("ladder/eval/export.sh", {**EXPORT_ENV, "OUT_ROOT": tmp_path, "MARGIN_D": "0.05"}, dry=False)
    assert res.returncode == 1 and "no checkpoint directories" in res.stderr


def train_run_dir(out_root, env):
    full = {"TRAIN_DATA": "x", "VALID_DATA": "x", "TOKENIZER": "x", "OUT_ROOT": out_root, "CONFIG": "llama3_r1",
            "LR": "2.8e-3", "OPT": "muon", **env}
    res = run_script("ladder/train.sh", full)
    assert res.returncode == 0, res.stderr
    line = next(l for l in res.stdout.splitlines() if l.startswith("== run "))
    return line.split()[2].rstrip(",")


def test_export_names_runs_as_train(tmp_path):
    for env in ({}, {"HEAD": "hfn", "MARGIN_D": "0.02"}, {"HEAD": "sfn", "MARGIN_D": "0.02", "MARGIN_REVERSE": "1"},
                {"HEAD": "hfn", "MARGIN_D": "0", "HEAD_SCALE": "30"}, {"HEAD": "nfn", "MARGIN_D": "0.05"}):
        run_dir = Path(train_run_dir(tmp_path, env))
        make_tag(run_dir, "tpp50", 17500, "--exit-interval 17500")
        res = run_script("ladder/eval/export.sh", {"CONFIG": "llama3_r1", "LR": "2.8e-3", "OUT_ROOT": tmp_path, **env})
        assert res.returncode == 0, res.stderr
        assert f"== export {run_dir.name}:" in res.stdout
        assert f"OUT={run_dir}/hf/tpp50_iter17500 " in plus_lines(res.stdout)[0]


# ---- lm_eval.sh ------------------------------------------------------------------------------------
def make_export(path, eos=128001, passed=True, iteration=17500):
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"bos_token_id": 128000, "eos_token_id": eos}))
    (path / "export_meta.json").write_text(json.dumps({
        "iteration": iteration, "source_checkpoint": "/ckpt", "validation": {"passed": passed},
        "hf_versions": {"transformers": "5.9.0", "tokenizers": "0.22.2"},
        "lm_head": {"lm_head_feature_norm": "hfn", "token_margin": 0.02, "token_margin_reverse": False}}))
    return path


def model_args(line):
    cmd = shlex.split(line.split(") ", 1)[1])
    return dict(kv.split("=", 1) for kv in cmd[cmd.index("--model_args") + 1].split(",")), cmd


def test_lm_eval_export_convention_and_layout(tmp_path):
    hf = tmp_path / "runs" / RUN / "hf"
    for name in ("tpp50_iter17500", "main_iter14000", "main_iter2800", "tpp20_iter7000"):
        make_export(hf / name)
    res = run_script("ladder/eval/lm_eval.sh", {"MODEL": f"{hf}/*_iter*", "VLLM_PYTHON": "/venv/bin/python",
                                                "EVAL_DATA_DIR": tmp_path / "nope"})
    assert res.returncode == 0, res.stderr
    lines = plus_lines(res.stdout)
    outs = [model_args(l)[1] for l in lines]
    assert [c[c.index("--output_path") + 1] for c in outs] == [
        f"{REPO}/logs/pretrain_evals/{RUN}/{n}_main/results.json"
        for n in ("main_iter2800", "main_iter14000", "tpp20_iter7000", "tpp50_iter17500")]   # version order
    args, cmd = model_args(lines[0])
    assert lines[0].startswith("(tokens: eos) /venv/bin/python -m lm_eval run --model vllm ")
    assert args["pretrained"] == f"{hf}/main_iter2800" and args["add_bos_token"] == "False"
    assert args["prefix_token_id"] == "128001" and args["dtype"] == "bfloat16"
    assert cmd[cmd.index("--tasks") + 1] == MAIN and cmd[cmd.index("--batch_size") + 1] == "auto"
    assert "--num_fewshot" not in cmd and "--limit" not in cmd and "--confirm_run_unsafe_code" not in cmd
    assert "(no " in res.stdout                               # no local datasets: the Hub

    (tmp_path / "data").mkdir()
    res = run_script("ladder/eval/lm_eval.sh", {"MODEL": f"{hf}/tpp50_iter17500/", "TASK_SET": "core",
                                                "NUM_FEWSHOT": "5", "EVAL_DATA_DIR": tmp_path / "data",
                                                "EVAL_ROOT": tmp_path / "evals",
                                                "MODEL_ARGS": "max_model_len=2048"})
    args, cmd = model_args(plus_lines(res.stdout)[0])
    assert cmd[cmd.index("--output_path") + 1] == f"{tmp_path}/evals/{RUN}/tpp50_iter17500_core_5shot/results.json"
    assert cmd[cmd.index("--tasks") + 1].startswith(SMALL + ",mmlu,race,wikitext")
    assert cmd[cmd.index("--num_fewshot") + 1] == "5" and args["max_model_len"] == "2048"
    assert "(offline)" in res.stdout

    res = run_script("ladder/eval/lm_eval.sh", {"MODEL": f"{hf}/tpp50_iter17500", "TASKS": "arc_easy, humaneval",
                                                "LIMIT": "200"})
    args, cmd = model_args(plus_lines(res.stdout)[0])
    assert cmd[cmd.index("--tasks") + 1] == "arc_easy,humaneval" and cmd[cmd.index("--limit") + 1] == "200"
    assert "--confirm_run_unsafe_code" in cmd
    assert cmd[cmd.index("--output_path") + 1].endswith("/tpp50_iter17500_arc_easy_humaneval_limit200/results.json")


def test_extra6_plans_and_cache(tmp_path):
    env = {"TASK_SET": "extra6", "EVAL_DATA_DIR": tmp_path}
    check = run_script("ladder/eval/check_datasets.sh", env)
    assert check.returncode == 0 and f"--tasks {EXTRA6} " in check.stdout
    plan = run_script("ladder/eval/download_datasets.sh", {**env, "HFD": __file__})
    assert plan.returncode == 0, plan.stderr
    assert {line.split("]")[0][5:] for line in plan.stdout.splitlines() if line.startswith(">>> [")} == {
        "cais/mmlu", "EleutherAI/race", "aps/super_glue", "truthfulqa/truthful_qa"}
    model = make_export(tmp_path / RUN / "hf" / "tpp20_iter7000")
    root = tmp_path / "evals"
    done = root / RUN / model.name
    done.mkdir(parents=True)
    (done / "results.json").write_text("{}")
    env.update(MODEL=model, EVAL_ROOT=root)
    plan = run_script("ladder/eval/lm_eval.sh", env)
    assert plan.returncode == 0, plan.stderr
    cmd = model_args(plus_lines(plan.stdout)[0])[1]
    assert cmd[cmd.index("--tasks") + 1] == EXTRA6
    extra = root / RUN / f"{model.name}_extra6"
    assert cmd[cmd.index("--output_path") + 1] == str(extra / "results.json")
    extra.mkdir()
    (extra / "results.json").write_text("{}")
    assert "results.json exists, skipped" in run_script("ladder/eval/lm_eval.sh", env).stdout
    assert not set(SMALL.split(",")) & set(EXTRA6.split(","))


def test_lm_eval_reference_model_and_overrides(tmp_path):
    ref = tmp_path / "models" / "Qwen3-0.6B-Base"
    ref.mkdir(parents=True)
    (ref / "config.json").write_text(json.dumps({"eos_token_id": 151643}))
    res = run_script("ladder/eval/lm_eval.sh", {"MODEL": ref, "EVAL_ROOT": tmp_path / "evals"})
    assert res.returncode == 0, res.stderr
    line = plus_lines(res.stdout)[0]
    args, cmd = model_args(line)
    assert line.startswith("(tokens: default) ") and "add_bos_token" not in args and "prefix_token_id" not in args
    assert cmd[cmd.index("--output_path") + 1] == f"{tmp_path}/evals/models/Qwen3-0.6B-Base_main/results.json"
    res = run_script("ladder/eval/lm_eval.sh", {"MODEL": ref, "TOKENS": "eos", "EVAL_DIR": tmp_path / "x"})
    args, cmd = model_args(plus_lines(res.stdout)[0])
    assert args["prefix_token_id"] == "151643" and cmd[cmd.index("--output_path") + 1] == f"{tmp_path}/x/results.json"
    res = run_script("ladder/eval/lm_eval.sh", {"MODEL": ref, "TOKENS": "eos", "EVAL_ROOT": "logs/x"})   # relative
    cmd = model_args(plus_lines(res.stdout)[0])[1]
    assert cmd[cmd.index("--output_path") + 1] == f"{REPO}/logs/x/models/Qwen3-0.6B-Base_main_tokeos/results.json"


def test_lm_eval_skips_and_refusals(tmp_path):
    hf = tmp_path / "runs" / RUN / "hf"
    make_export(hf / "tpp50_iter17500")
    make_export(hf / "tpp20_iter7000", passed=False)
    done = tmp_path / "evals" / RUN / "main_iter35000_main"
    make_export(hf / "main_iter35000")
    done.mkdir(parents=True)
    (done / "results.json").write_text("{}")
    res = run_script("ladder/eval/lm_eval.sh", {"MODEL": f"{hf}/*", "EVAL_ROOT": tmp_path / "evals"})
    assert res.returncode == 1                               # the failed export
    assert "failed the Megatron vs HF logits check" in res.stderr
    assert "results.json exists, skipped" in res.stdout
    assert [model_args(l)[0]["pretrained"] for l in plus_lines(res.stdout)] == [f"{hf}/tpp50_iter17500"]
    assert run_script("ladder/eval/lm_eval.sh", {"MODEL": f"{hf}/*", "EVAL_DIR": "/x"}).returncode != 0
    assert run_script("ladder/eval/lm_eval.sh", {"MODEL": f"{hf}/tpp50_iter17500", "TASK_SET": "huge"}).returncode != 0
    res = run_script("ladder/eval/lm_eval.sh", {"MODEL": "/nope"}, dry=False)
    assert res.returncode != 0 and "export.sh" in res.stderr
    # a tag with nothing exported yet: its pattern is skipped, the others still run
    res = run_script("ladder/eval/lm_eval.sh", {"MODEL": f"{hf}/tpp100_iter* {hf}/tpp50_iter*"})
    assert res.returncode == 0, res.stderr
    assert "tpp100_iter* matches no directory" in res.stderr
    assert [model_args(l)[0]["pretrained"] for l in plus_lines(res.stdout)] == [f"{hf}/tpp50_iter17500"]
    res = run_script("ladder/eval/lm_eval.sh", {"MODEL": f"{hf}/tpp100_iter*"}, dry=False)
    assert res.returncode == 1 and "matches no directory" in res.stderr


# ---- lm_eval_util.py -------------------------------------------------------------------------------
def test_token_args(tmp_path):
    exp = make_export(tmp_path / "exp")
    assert util.token_args(str(exp)) == ("eos", "add_bos_token=False,prefix_token_id=128001")
    assert util.token_args(str(exp), "default") == ("default", "")
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "config.json").write_text(json.dumps({"eos_token_id": [7]}))
    assert util.token_args(str(ref)) == ("default", "")
    assert util.token_args(str(ref), "eos") == ("eos", "add_bos_token=False,prefix_token_id=7")
    (ref / "config.json").write_text(json.dumps({"eos_token_id": [1, 2]}))
    with pytest.raises(SystemExit):
        util.token_args(str(ref), "eos")
    with pytest.raises(SystemExit):
        util.token_args(str(ref), "bos")


def test_remote_code_args(tmp_path):
    """An mHC / DA-mHC export ships its model code (auto_map): trust it, and run it on vLLM's Transformers backend."""
    exp = make_export(tmp_path / "exp")
    assert util.remote_code_args(str(exp)) == ""
    cfg = json.loads((exp / "config.json").read_text())
    cfg["auto_map"] = {"AutoModelForCausalLM": "modeling_ladder_mhc.LadderMHCForCausalLM"}
    (exp / "config.json").write_text(json.dumps(cfg))
    assert util.remote_code_args(str(exp)) == "trust_remote_code=True,model_impl=transformers"
    res = subprocess.run([sys.executable, "ladder/eval/lm_eval_util.py", "model-args", str(exp)], cwd=REPO,
                         capture_output=True, text=True)
    assert res.stdout.split() == ["eos", "add_bos_token=False,prefix_token_id=128001,trust_remote_code=True,"
                                         "model_impl=transformers"]


def test_mhc_runs_export_and_evaluate(tmp_path):
    for resid, layout_flag in (("ihc4", "--mhc-connection-variant ihc"), ("mhc4", "--mhc-num-residual-streams 4"), ("da_front", "--mhc-depth-layout front"),
                               ("da_spread4", "--mhc-depth-layout spread4")):
        run_dir = tmp_path / "runs" / f"llama3_r2_muon_lr2e-3_{resid}"
        make_tag(run_dir, "tpp20", 11000, "--train-iters 55000 --exit-interval 11000", iters=(11000,))
        res = run_script("ladder/eval/export.sh", {"CONFIG": "llama3_r2", "LR": "2e-3", "RESID": resid,
                                                   "OUT_ROOT": tmp_path})
        assert res.returncode == 0, res.stderr
        (line,) = plus_lines(res.stdout)
        assert f"RESID={resid} MHC_FUSED=1 " in line and f"OUT={run_dir}/hf/tpp20_iter11000 " in line
        res = run_script("ladder/export/export_hf.sh", {"CONFIG": "llama3_r2", "RESID": resid, "TOKENIZER": "/tok",
                                                        "CKPT": run_dir / "ckpt" / "tpp20"})
        assert "--enable-mhc-connections" in res.stdout and layout_flag in res.stdout and "--use-fused-mhc" in res.stdout
    res = run_script("ladder/export/export_hf.sh", {"CONFIG": "llama3_r2", "TOKENIZER": "/tok",
                                                    "CKPT": tmp_path / "ckpt"})
    assert res.returncode == 0 and "--enable-mhc-connections" not in res.stdout   # Pre-Norm stays plain
    res = run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "RUNGS": "dahc"})
    assert res.returncode == 0, res.stderr
    lines = plus_lines(res.stderr)
    assert len(lines) == 8 and "RESID=prenorm " in lines[0] and "RESID=da_front " in lines[4]
    assert f"MODEL={tmp_path}/runs/llama3_r2_muon_lr2e-3_mhc3/hf/*_iter* " in lines[7]
    res = run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "RUNGS": "dahc-qwen3", "CHAINS": "q2-mhc4"})
    assert f"{tmp_path}/runs/qwen3_r2_muon_lr2.8e-3_mhc4" in res.stdout
    res = run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "RUNGS": "dahc-qwen3", "STEPS": "eval"})
    resids = [line.split("RESID=")[1].split()[0] for line in plus_lines(res.stderr)]
    assert resids == ["prenorm", "mhc4", "mhc3", "da_front", "da_middle", "da_back", "da_spread"]


def test_numbered_spread_eval_paths(tmp_path):
    res = run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "RUNGS": "dahc-spread dahc-qwen3-spread",
                                                  "STEPS": "eval"})
    assert res.returncode == 0, res.stderr
    models = {line.split("MODEL=")[1].split()[0] for line in plus_lines(res.stderr)}
    assert models == {f"{tmp_path}/runs/{run}_da_spread{offset}/hf/*_iter*"
                      for run in ("llama3_r2_muon_lr2e-3", "qwen3_r2_muon_lr2.8e-3")
                      for offset in (0, 4, 8, 12)}


def test_version_diff(tmp_path):
    exp = make_export(tmp_path / "exp")
    here = {"transformers": "5.9.0", "tokenizers": "0.22.2"}
    assert util.version_diff(str(exp), here) == (here, [])
    assert util.version_diff(str(exp), {**here, "tokenizers": "0.23.0"})[1] == ["tokenizers 0.22.2 (export) vs 0.23.0 (here)"]
    assert util.version_diff(str(tmp_path), here) == (None, [])


RESULTS = {
    "results": {
        "hellaswag": {"alias": "hellaswag", "acc,none": 0.40, "acc_stderr,none": 0.005, "acc_norm,none": 0.50,
                      "acc_norm_stderr,none": 0.005},
        "winogrande": {"alias": "winogrande", "acc,none": 0.55, "acc_stderr,none": 0.01},
        "lambada_openai": {"alias": "lambada_openai", "perplexity,none": 20.0, "perplexity_stderr,none": 1.0,
                           "acc,none": 0.35, "acc_stderr,none": 0.01},
        "wikitext": {"alias": "wikitext", "word_perplexity,none": 30.0, "byte_perplexity,none": 1.8,
                     "bits_per_byte,none": 0.85, "word_perplexity_stderr,none": "N/A"},
        "gsm8k": {"alias": "gsm8k", "exact_match,strict-match": 0.02, "exact_match,flexible-extract": 0.03},
    },
    "n-shot": {"hellaswag": 0},
}


def test_flatten_and_scores():
    m = util.flatten_metrics(RESULTS["results"])
    assert m["hellaswag/acc_norm"] == 0.5 and m["hellaswag/acc_stderr"] == 0.005
    assert "wikitext/word_perplexity_stderr" not in m        # "N/A"
    assert m["gsm8k/exact_match,strict-match"] == 0.02
    assert util.task_score(m, "hellaswag") == ("acc_norm", 0.5)
    assert util.task_score(m, "lambada_openai") == ("acc", 0.35)
    assert util.task_score(m, "gsm8k") == ("exact_match,strict-match", 0.02)
    assert util.task_score(m, "wikitext")[0] == "word_perplexity"
    assert util.task_score(m, "piqa") is None
    assert util.task_score({"humaneval/sample_len": 164, "humaneval/pass@1,create_test": 0.02},
                           "humaneval") == ("pass@1,create_test", 0.02)
    assert util.name_tag_iter(f"/o/runs/{RUN}/hf/tpp50_iter17500") == (RUN, "tpp50", 17500)
    assert util.name_tag_iter("/o/sft/x/hf/iter_1602/") == ("x", None, 1602)
    assert util.name_tag_iter("/m/Qwen3-0.6B-Base") == (None, None, None)


def test_collect(tmp_path):
    exp = make_export(tmp_path / "runs" / RUN / "hf" / "tpp50_iter17500")
    out = tmp_path / "runs" / RUN / "lm_eval" / "tpp50_iter17500"
    out.mkdir(parents=True)
    (out / "results_2026-11-28T09-00-00.000000.json").write_text(json.dumps({"results": {}}))
    (out / "results_2026-11-28T10-00-00.000000.json").write_text(json.dumps(RESULTS))
    tasks = "hellaswag,winogrande,lambada_openai,wikitext,gsm8k,piqa"
    every_run = tmp_path / "evals" / "summary.jsonl"
    util.main(["collect", "--model", str(exp), "--out", str(out), "--tasks", tasks, "--task-set", "custom",
               "--num-fewshot", "", "--limit", "200", "--tokens", "eos", "--summary", str(out.parent / "summary.jsonl"),
               "--summary", str(every_run), "--summary", str(out.parent / "." / "summary.jsonl")])   # the last: a duplicate
    assert every_run.read_text() == (out.parent / "summary.jsonl").read_text()
    assert json.loads((out / "results.json").read_text()) == RESULTS
    rows = [json.loads(l) for l in (out.parent / "summary.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert (row["run"], row["tag"], row["iteration"], row["lm_head"], row["token_margin"]) == (RUN, "tpp50", 17500,
                                                                                               "hfn", 0.02)
    assert row["score/hellaswag"] == 0.5 and row["score/wikitext"] == 30.0
    assert row["avg_score"] == pytest.approx((0.5 + 0.55 + 0.35 + 0.02) / 4) and row["avg_score_tasks"] == 4
    assert row["missing_tasks"] == ["piqa"] and row["limit"] == 200 and row["num_fewshot"] is None
    assert row["tokens"] == "eos" and row["results_file"].startswith("results_2026-11-28T10")
    assert row["hellaswag/acc"] == 0.4
    with pytest.raises(SystemExit):
        util.main(["collect", "--model", str(exp), "--out", str(tmp_path), "--tasks", "hellaswag"])


def test_extra6_collection_and_report(tmp_path):
    run = "llama3_r2_muon_lr2e-3_mhc4"
    model = make_export(tmp_path / run / "hf" / "tpp20_iter11000", iteration=11000)
    summary = tmp_path / "summary.jsonl"
    summary.write_text(json.dumps(dict(run=run, tag="tpp20", iteration=11000, task_set="small",
                                       tasks=["piqa"], avg_score=0.7, **{"score/piqa": 0.7})) + "\n")
    results = {"results": {"record": {"sample_len": 10000, "f1,none": 0.45, "em,none": 0.42},
                           "race": {"acc,none": 0.3}, "multirc": {"acc,none": 0.5},
                           "truthfulqa_mc2": {"acc,none": 0.48}},
               "groups": {"mmlu": {"acc,none": 0.25}, "mmlu_continuation": {"acc,none": 0.32}}}
    raw = tmp_path / "results_2026-12-17.json"
    raw.write_text(json.dumps(results))
    args = (str(model), str(tmp_path), EXTRA6.split(","), [str(summary)], {"task_set": "extra6"})
    row = util.collect(*args)
    assert row["score/record"] == 0.42 and row["score_metric"]["record"] == "em"
    assert row["avg_score"] is None and row["avg_score_tasks"] == 0
    for preset in ("small", "extra6"):
        subprocess.run([sys.executable, "ladder/DAHC/report.py", "--bench", str(summary), "--task-set", preset,
                        "--out-dir", str(tmp_path)], cwd=REPO, check=True)
    assert "avg_score,piqa" in (tmp_path / "bench.csv").read_text()
    header, values = (tmp_path / "bench_extra6.csv").read_text().splitlines()
    columns = dict(zip(header.split(","), values.split(",")))
    assert "avg_score" not in columns and "piqa" not in columns
    assert columns["mmlu"] == "0.25" and columns["mmlu_continuation"] == "0.32"
    assert columns["record_em"] == "0.42" and columns["record_f1"] == "0.45"
    del results["groups"]["mmlu"]
    raw.write_text(json.dumps(results))
    (tmp_path / "results.json").unlink()
    with pytest.raises(SystemExit, match="mmlu/acc"):
        util.collect(*args)
    assert not (tmp_path / "results.json").exists() and len(summary.read_text().splitlines()) == 2


FAKE_VLLM_PYTHON = """#!/bin/bash
# Stands in for the vLLM env's python: preflight passes; `-m lm_eval run` writes a results file (fails for a model whose
# path contains "bad") and records which GPU it was given.
case " $* " in *" preflight "*) echo preflight ok; exit 0 ;; esac
model=$(printf '%s\\n' "$@" | sed -n 's/^pretrained=\\([^,]*\\).*/\\1/p')
prev=""
for a in "$@"; do [ "$prev" = --output_path ] && out=$(dirname "$a"); prev=$a; done
echo "$(basename "$model") $CUDA_VISIBLE_DEVICES" >> "$GPU_LOG"
sleep 1
case "$model" in *bad*) echo "lm-eval crashed"; exit 1 ;; esac
cp "$RESULTS_FILE" "$out/results_2026-12-17T10-00-00.json"
"""


def test_lm_eval_one_model_per_gpu(tmp_path):
    hf = tmp_path / "runs" / RUN / "hf"
    for name in ("tpp20_iter7000", "tpp50_iter17500", "main_bad_iter35000"):
        make_export(hf / name)
    fake = tmp_path / "python"
    fake.write_text(FAKE_VLLM_PYTHON)
    fake.chmod(0o755)
    (tmp_path / "results.json").write_text(json.dumps(RESULTS))
    evals = tmp_path / "evals"
    res = run_script("ladder/eval/lm_eval.sh", {
        "MODEL": f"{hf}/*_iter*", "VLLM_PYTHON": fake, "EVAL_ROOT": evals, "EVAL_DATA_DIR": tmp_path / "nope",
        "TASKS": "hellaswag,winogrande", "CUDA_VISIBLE_DEVICES": "3,5", "GPU_LOG": tmp_path / "gpus.log",
        "RESULTS_FILE": tmp_path / "results.json"}, dry=False)
    assert res.returncode == 1 and "main_bad_iter35000: lm-eval failed" in res.stderr   # one failure, the rest done
    assert "== 3 model(s) on 2 GPU(s): 3 5" in res.stdout
    gpus = dict(line.split() for line in (tmp_path / "gpus.log").read_text().splitlines())
    # version order main, tpp20, tpp50 -> GPUs 3, 5, 3 (round-robin)
    assert gpus == {"main_bad_iter35000": "3", "tpp20_iter7000": "5", "tpp50_iter17500": "3"}
    rows = [json.loads(l) for l in (evals / "summary.jsonl").read_text().splitlines()]
    assert [r["name"] for r in rows] == ["tpp20_iter7000", "tpp50_iter17500"]   # in model order, after all finished
    assert "crashed" in (evals / RUN / "main_bad_iter35000_hellaswag_winogrande").glob("lm_eval_*.log").__next__().read_text()
    # one GPU: as before, the output is also on stdout
    res = run_script("ladder/eval/lm_eval.sh", {
        "MODEL": f"{hf}/tpp20_iter7000", "VLLM_PYTHON": fake, "EVAL_ROOT": evals, "FORCE": "1",
        "EVAL_DATA_DIR": tmp_path / "nope", "TASKS": "hellaswag,winogrande", "GPUS": "7",
        "GPU_LOG": tmp_path / "gpus1.log", "RESULTS_FILE": tmp_path / "results.json"}, dry=False)
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "gpus1.log").read_text().split() == ["tpp20_iter7000", "7"]


def test_run_eval_eval_job_gpus(tmp_path):
    res = run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "CHAINS": "r2-plain"})
    export, ev = plus_lines(res.stderr)
    assert "--gpus-per-node=1 " in export and "--gpus-per-node=2 " in ev and "--cpus-per-task=32 " in ev
    res = run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "CHAINS": "r2-plain", "EVAL_GPUS": "4"})
    assert "--gpus-per-node=4 " in plus_lines(res.stderr)[1]


# ---- run_eval.sh -----------------------------------------------------------------------------------
def test_run_eval_chain(tmp_path):
    res = run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "CHAINS": "r1-hfn-d0.02"})
    assert res.returncode == 0, res.stderr
    export, ev = plus_lines(res.stderr)
    assert "CONFIG=llama3_r1 OPT=muon LR=2.8e-3 HEAD=hfn MARGIN_D=0.02 " in export
    assert "-J pre-export-r1-hfn-d0.02 " in export and "--dependency" not in export and "qos" not in export
    assert export.endswith("ht-run bash ladder/eval/export.sh")
    assert f"MODEL={tmp_path}/runs/{RUN}/hf/*_iter* " in ev
    assert "--dependency=afterok:pre-export-r1-hfn-d0.02 " in ev and ev.endswith("ht-run bash ladder/eval/lm_eval.sh")
    assert "export pre-export-r1-hfn-d0.02  eval lm-eval-r1-hfn-d0.02" in res.stdout

    res = run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "CHAINS": "r2-plain", "IDLE": "eval"})
    export, ev = plus_lines(res.stderr)
    assert "--qos" not in export and "--qos=polaris_idle" in ev
    assert f"MODEL={tmp_path}/runs/llama3_r2_muon_lr2e-3/hf/*_iter* " in ev
    res = run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "RUNGS": "r1"})
    assert len(plus_lines(res.stderr)) == 6
    assert run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "IDLE": "train"}).returncode != 0
    # caller-wide STEPS / TAGS / TASK_SET
    res = run_script("ladder/eval/run_eval.sh", {"OUT_ROOT": tmp_path, "CHAINS": "r1-plain", "STEPS": "eval",
                                                 "TAGS": "tpp20 tpp50", "TASK_SET": "core"})
    (ev,) = plus_lines(res.stderr)
    run = tmp_path / "runs" / "llama3_r1_muon_lr2.8e-3" / "hf"
    assert f"TAGS=tpp20 tpp50 MODEL={run}/tpp20_iter* {run}/tpp50_iter* TASK_SET=core " in ev
    assert "--dependency" not in ev and "-J lm-eval-r1-plain " in ev


# ---- check_datasets ---------------------------------------------------------------------------------
import check_datasets as chk  # noqa: E402

FAKE_LM_EVAL = '''
import types


def _entry(kind, cfg=None, tags=()):
    return types.SimpleNamespace(kind=types.SimpleNamespace(name=kind), cfg=cfg or {}, tags=set(tags))


class _Task:
    def __init__(self, path, name=None):
        self.config = types.SimpleNamespace(dataset_path=path, dataset_name=name)
        self.eval_docs = list(range(7))


class TaskManager:
    task_index = {"hellaswag": _entry("TASK"), "social_iqa": _entry("TASK"), "broken": _entry("TASK"),
                  "mmlu": _entry("GROUP", {"task": ["mmlu_a", "mmlu_b"]}), "mmlu_a": _entry("TASK"),
                  "mmlu_b": _entry("TASK")}

    def load_task_or_group(self, names):
        n = names[0]
        if n == "social_iqa":
            raise ConnectionError("Couldn't reach 'lighteval/siqa' on the Hub (OfflineModeIsEnabled)")
        if n == "broken":
            raise RuntimeError("Dataset scripts are no longer supported, but found broken.py")
        path = {"hellaswag": "Rowan/hellaswag", "mmlu_a": "cais/mmlu", "mmlu_b": "cais/mmlu"}[n]
        return {n: _Task(path, n if n.startswith("mmlu") else None)}
'''


def test_check_datasets_helpers(tmp_path):
    assert chk.missing_repo("ConnectionError: Couldn't reach 'lighteval/siqa' on the Hub (OfflineModeIsEnabled)") \
        == "lighteval/siqa"
    assert chk.missing_repo(f"FileNotFoundError: Couldn't find any data file at {tmp_path}/allenai/sciq.",
                            str(tmp_path)) == "allenai/sciq"
    assert chk.missing_repo("ValueError: BuilderConfig 'x' not found") is None
    assert "refs/convert/parquet" in chk.hint("RuntimeError: Dataset scripts are no longer supported, but found x.py")

    repo = tmp_path / "org" / "done"
    (repo / ".hfd").mkdir(parents=True)
    (repo / "data").mkdir()
    (repo / "data" / "train.parquet").write_text("x")
    (repo / ".hfd" / "aria2c_urls.txt").write_text("")                       # aria2c finished: empty session
    assert chk.hfd_state(str(repo)) is None
    (repo / ".hfd" / "aria2c_urls.txt").write_text("https://hf-mirror.com/datasets/org/done/resolve/main/a\n dir=\n")
    assert "1 unfinished" in chk.hfd_state(str(repo))
    (repo / ".hfd" / "aria2c_urls.txt").write_text("")
    (repo / "data" / "test.parquet.aria2").write_text("")
    assert "partial" in chk.hfd_state(str(repo))
    (repo / "data" / "test.parquet.aria2").unlink()
    (repo / ".hfd" / "wget_urls.txt").write_text(
        "https://hf-mirror.com/datasets/org/done/resolve/main/data/train.parquet\n"
        "https://hf-mirror.com/datasets/org/done/resolve/refs%2Fconvert%2Fparquet/data/valid.parquet\n")
    assert "1 listed file(s) missing or empty, e.g. data/valid.parquet" in chk.hfd_state(str(repo))
    (repo / "data" / "valid.parquet").write_text("y")
    assert chk.hfd_state(str(repo)) is None
    assert chk.hfd_state(str(tmp_path / "nope")) == "absent"


def test_check_datasets_leaves():
    from types import SimpleNamespace as NS

    def e(kind, cfg=None, tags=()):
        return NS(kind=NS(name=kind), cfg=cfg or {}, tags=set(tags))

    index = {"core": e("GROUP", {"task": ["mmlu", "arc_easy"]}), "mmlu": e("GROUP", {"task": ["m1", "m2"]}),
             "m1": e("TASK"), "m2": e("TASK"), "arc_easy": e("TASK", tags=["ai2_arc"]),
             "arc_challenge": e("TASK", tags=["ai2_arc"]), "ai2_arc": e("TAG"),
             "inline": e("GROUP", {"task": [{"task": "x", "num_fewshot": 5}]})}
    assert chk.leaves(index, "core") == ["m1", "m2", "arc_easy"]
    assert chk.leaves(index, "ai2_arc") == ["arc_challenge", "arc_easy"]
    assert chk.leaves(index, "inline") == ["inline"]                         # inline member configs: as a whole
    assert chk.leaves(index, "unknown") == ["unknown"]
    old = {"g": {"type": "group", "task": ["t"]}, "t": {"type": "task"}}      # older lm-eval: dict entries
    assert chk.leaves(old, "g") == ["t"]


def test_check_datasets_main(tmp_path):
    pkg = tmp_path / "pkg" / "lm_eval"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "tasks.py").write_text(FAKE_LM_EVAL)
    data = tmp_path / "data"
    (data / "Rowan" / "hellaswag" / ".hfd").mkdir(parents=True)
    (data / "cais" / "mmlu").mkdir(parents=True)
    (data / "cais" / "mmlu" / "all.parquet.aria2").write_text("")             # unfinished download
    env = {k: v for k, v in os.environ.items() if k not in SCRUB}
    env.update(PYTHONPATH=str(tmp_path / "pkg"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    res = subprocess.run([sys.executable, str(REPO / "ladder/eval/check_datasets.py"), "--data-dir", str(data),
                          "--tasks", "hellaswag,social_iqa,mmlu,broken,nope"], env=env, capture_output=True, text=True)
    out = res.stdout
    assert res.returncode == 1, res.stderr
    assert "[ OK ] hellaswag: Rowan/hellaswag, 7 eval docs" in out
    assert "[MISS] social_iqa: lighteval/siqa is not under" in out
    assert "[ OK ] mmlu/mmlu_a: cais/mmlu/mmlu_a" in out and "[ OK ] mmlu/mmlu_b" in out
    assert "[FAIL] broken: RuntimeError: Dataset scripts are no longer supported" in out and "refs/convert" in out
    assert "[UNKN] nope" in out
    assert "[PART] cais/mmlu: hfd.sh download unfinished: 1 partial file(s)" in out
    assert 'EVAL_DATASETS="lighteval/siqa cais/mmlu" bash ladder/eval/download_datasets.sh' in out
    assert "3 task(s) OK, 1 missing, 2 failed, 1 unfinished" in out


def test_check_datasets_sh_plan(tmp_path):
    res = run_script("ladder/eval/check_datasets.sh", {"VLLM_PYTHON": "/venv/bin/python", "EVAL_DATA_DIR": tmp_path})
    assert res.returncode == 0, res.stderr
    cmd = shlex.split(plus_lines(res.stdout)[0])
    assert cmd[:2] == ["/venv/bin/python", f"{REPO}/ladder/eval/check_datasets.py"]
    assert cmd[cmd.index("--tasks") + 1] == MAIN and cmd[cmd.index("--data-dir") + 1] == str(tmp_path)
    res = run_script("ladder/eval/check_datasets.sh", {"TASK_SET": "core", "EVAL_DATA_DIR": tmp_path})
    assert ",mmlu,race," in plus_lines(res.stdout)[0]
    assert run_script("ladder/eval/check_datasets.sh", {"EVAL_DATA_DIR": tmp_path / "x"}, dry=False).returncode == 1


# ---- ladder tasks (ladder/eval/tasks) and task_signal.py -------------------------------------------------------
PROBE_LADDER = ("ladder_csqa_cloze,ladder_mmlu_cloze,ladder_gsm8k_bpb,ladder_math500_bpb,ladder_humaneval_bpb,"
                "ladder_mbpp_bpb")
PROBE = PROBE_LADDER + ",xstorycloze_en,lambada_standard,squad_completion,triviaqa"
import importlib.util  # noqa: E402

import task_signal  # noqa: E402

# ladder/eval/tasks/utils.py under its own name, so that no other "utils" module can be picked up instead
_spec = importlib.util.spec_from_file_location("ladder_eval_tasks_utils",
                                               REPO / "ladder" / "eval" / "tasks" / "utils.py")
ladder_tasks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ladder_tasks)


def test_ladder_task_yamls_match_utils_and_preset():
    tasks_dir = REPO / "ladder" / "eval" / "tasks"
    names = []
    for y in sorted(tasks_dir.glob("*.yaml")):
        text = y.read_text()
        name = text.split("\ntask: ", 1)[1].split("\n", 1)[0]
        assert y.stem == name
        names.append(name)
        assert 'target_delimiter: ""' in text and "process_results: !function utils." in text
        for fn in [line.split("utils.", 1)[1] for line in text.splitlines() if "!function utils." in line]:
            assert callable(getattr(ladder_tasks, fn)), (y.name, fn)
        metrics = [line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("  - metric: ")]
        assert {"bits_per_byte", "bpb_mean"} <= set(metrics)
        assert "aggregation: bits_per_byte" in text
    assert sorted(names) == sorted(PROBE_LADDER.split(","))


def test_ladder_task_requests():
    csqa = {"question": " Where do you keep milk? ", "answerKey": "C",
            "choices": {"label": ["A", "B", "C", "D", "E"], "text": ["car", "shoe", "fridge ", "sky", "pond"]}}
    assert ladder_tasks.csqa_text(csqa) == "Question: Where do you keep milk?\nAnswer:"
    assert ladder_tasks.csqa_choices(csqa)[2] == " fridge" and ladder_tasks.csqa_gold(csqa) == 2
    mmlu = {"subject": "high_school_physics", "question": "q?", "choices": ["a", "b", "c", "d"], "answer": 3}
    assert ladder_tasks.mmlu_text(mmlu).startswith("The following are questions (with answers) about high school "
                                                   "physics.\n\nQuestion: q?\nAnswer:")
    assert ladder_tasks.mmlu_choices(mmlu) == [" a", " b", " c", " d"] and ladder_tasks.mmlu_gold(mmlu) == 3
    gsm = {"question": "How many?", "answer": "She has 48/2 = <<48/2=24>>24 left.\n#### 24"}
    assert ladder_tasks.gsm8k_target(gsm) == " She has 48/2 = 24 left.\n#### 24"
    he = {"prompt": 'def f(x):\n    """doc"""\n', "canonical_solution": "    return x\n"}
    ctx, cont = ladder_tasks.humaneval_text(he), ladder_tasks.humaneval_target(he)
    assert ctx + cont == 'def f(x):\n    """doc"""\n    return x' and not ctx[-1].isspace()
    mbpp = {"text": "Add one.", "test_list": ["assert f(1) == 2", "assert f(2) == 3"],
            "code": "def f(x):\r\n  return x + 1"}
    ctx, cont = ladder_tasks.mbpp_text(mbpp), ladder_tasks.mbpp_target(mbpp)
    assert ctx == '"""\nAdd one.\nassert f(1) == 2\n"""' and cont == "\ndef f(x):\n  return x + 1"
    math_doc = {"problem": " 1+1? ", "solution": "It is $2$. "}
    assert ladder_tasks.math_text(math_doc) == "Problem: 1+1?\nSolution:"
    assert ladder_tasks.math_target(math_doc) == " It is $2$."


def test_ladder_task_metrics():
    import math
    # Gold " abc" (3 characters without the delimiter, 4 bytes with it) against " d": the gold choice loses on the
    # total log-likelihood (acc) and wins per character (acc_norm) and per byte (choice share).
    out = ladder_tasks.mc_metrics([-2.5, -2.0], [" abc", " d"], 0)
    assert out["acc"] == 0.0 and out["acc_norm"] == 1.0          # -2.5 < -2.0; -2.5 / 3 > -2.0 / 1
    per_byte = [-2.5 / 4, -2.0 / 2]
    share = math.exp(per_byte[0]) / sum(math.exp(x) for x in per_byte)
    assert out["choice_nll"] == pytest.approx(-math.log(share))
    assert out["bits_per_byte"] == (-2.5, 4) and out["bpb_mean"] == pytest.approx(2.5 / 4 / math.log(2))
    process = ladder_tasks.process_gsm8k
    res = process({"question": "q", "answer": "ab"}, [(-6.0, False)])
    assert res["bits_per_byte"] == (-6.0, 3) and res["bpb_mean"] == pytest.approx(2 / math.log(2))
    res = ladder_tasks.process_csqa({"answerKey": "B", "choices": {"label": ["A", "B"], "text": ["x", "yy"]}},
                                    [(-5.0, False), (-1.0, True)])
    assert res["acc"] == res["acc_norm"] == 1.0
    assert ladder_tasks.first_max([1.0, 3.0, 3.0]) == 1


def test_probe_preset_plans(tmp_path):
    env = {"TASK_SET": "probe", "EVAL_DATA_DIR": tmp_path}
    check = run_script("ladder/eval/check_datasets.sh", env)
    assert check.returncode == 0 and f"--tasks {PROBE} " in check.stdout
    assert f"--include-path {REPO}/ladder/eval/tasks" in check.stdout
    plan = run_script("ladder/eval/download_datasets.sh", {**env, "HFD": __file__})
    assert plan.returncode == 0, plan.stderr
    repos = {line.split("]")[0][5:] for line in plan.stdout.splitlines() if line.startswith(">>> [")}
    assert {"HuggingFaceH4/MATH-500", "openai/gsm8k", "openai/openai_humaneval", "google-research-datasets/mbpp",
            "cais/mmlu", "tau/commonsense_qa", "cimec/lambada", "hazyresearch/based-squad"} <= repos
    model = make_export(tmp_path / RUN / "hf" / "tpp50_iter17500")
    plan = run_script("ladder/eval/lm_eval.sh", {**env, "MODEL": model, "EVAL_ROOT": tmp_path / "evals"})
    assert plan.returncode == 0, plan.stderr
    cmd = model_args(plus_lines(plan.stdout)[0])[1]
    assert cmd[cmd.index("--tasks") + 1] == PROBE
    assert cmd[cmd.index("--include_path") + 1] == f"{REPO}/ladder/eval/tasks"
    assert cmd[cmd.index("--output_path") + 1] == f"{tmp_path}/evals/{RUN}/tpp50_iter17500_probe/results.json"


def test_main_preset(tmp_path):
    tasks = MAIN.split(",")
    assert len(tasks) == len(set(tasks)) == 18
    assert set(tasks) <= set(",".join((SMALL, EXTRA6, PROBE)).split(","))
    plan = run_script("ladder/eval/check_datasets.sh", {"TASK_SET": "small", "EVAL_DATA_DIR": tmp_path})
    assert f"--tasks {SMALL} " in plan.stdout
    plan = run_script("ladder/eval/download_datasets.sh", {"TASK_SET": "main", "EVAL_DATA_DIR": tmp_path, "HFD": __file__})
    assert plan.returncode == 0, plan.stderr
    repos = {line.split("]")[0][5:] for line in plan.stdout.splitlines() if line.startswith(">>> [")}
    assert {"Rowan/hellaswag", "allenai/ai2_arc", "baber/piqa", "allenai/sciq", "EleutherAI/lambada_openai",
            "aps/super_glue", "cimec/lambada", "mandarjoshi/trivia_qa", "openai/gsm8k", "cais/mmlu"} <= repos
    assert "allenai/winogrande" not in repos
    model = make_export(tmp_path / RUN / "hf" / "tpp50_iter17500")
    raw = tmp_path / "out" / "results_2026-12-18.json"
    raw.parent.mkdir()
    raw.write_text(json.dumps({"results": {"hellaswag": {"acc_norm,none": 0.55}, "ladder_gsm8k_bpb":
                                           {"bits_per_byte,none": 0.75, "bpb_mean,none": 0.82}}}))
    row = util.collect(str(model), str(raw.parent), ["hellaswag", "ladder_gsm8k_bpb"], [str(tmp_path / "s.jsonl")],
                       {"task_set": "main"})
    assert row["avg_score"] is None and row["score/hellaswag"] == 0.55 and row["score/ladder_gsm8k_bpb"] == 0.75


def test_probe_collection(tmp_path):
    model = make_export(tmp_path / RUN / "hf" / "tpp50_iter17500")
    results = {"results": {"ladder_gsm8k_bpb": {"bits_per_byte,none": 0.9, "bpb_mean,none": 0.95,
                                                "bpb_mean_stderr,none": 0.01},
                           "ladder_csqa_cloze": {"acc,none": 0.4, "acc_norm,none": 0.45, "choice_nll,none": 1.3}}}
    (tmp_path / "results_2026-12-18.json").write_text(json.dumps(results))
    summary = tmp_path / "summary.jsonl"
    row = util.collect(str(model), str(tmp_path), ["ladder_gsm8k_bpb", "ladder_csqa_cloze"], [str(summary)],
                       {"task_set": "probe"})
    assert row["avg_score"] is None and row["avg_score_tasks"] == 0
    assert row["score_metric"] == {"ladder_gsm8k_bpb": "bits_per_byte", "ladder_csqa_cloze": "acc_norm"}
    assert row["ladder_gsm8k_bpb/bpb_mean_stderr"] == 0.01
    # squad_completion reports "contains" after its sample_len; the score must not be the sample count
    squad = {"squad_completion/sample_len": 2984.0, "squad_completion/contains": 0.47}
    assert util.task_score(squad, "squad_completion") == ("contains", 0.47)


def _signal_rows(path, runs_scores, seeds=()):
    """Summary lines: runs_scores = {run: (early acc, late acc, early bpb, late bpb)}; seeds = [(run, acc)]."""
    lines = []
    for run, (ea, la, eb, lb) in runs_scores.items():
        for tag, it, acc, bpb in (("tpp20", 100, ea, eb), ("tpp50", 250, la, lb)):
            lines.append(dict(run=run, tag=tag, iteration=it, limit=None, tasks=["hellaswag", "ladder_gsm8k_bpb"],
                              **{"hellaswag/acc_norm": acc, "hellaswag/acc_norm_stderr": 0.005,
                                 "ladder_gsm8k_bpb/bits_per_byte": bpb, "ladder_gsm8k_bpb/bpb_mean_stderr": 0.002,
                                 "hellaswag/sample_len": 10042, "score/hellaswag": acc, "mmlu_x/acc": 0.3}))
    for run, acc in seeds:
        lines.append(dict(run=run, tag="tpp50", iteration=250, limit=None, tasks=["hellaswag"],
                          **{"hellaswag/acc_norm": acc}))
    lines.append(dict(run="a", tag="tpp50", iteration=250, limit=200, tasks=["hellaswag"],
                      **{"hellaswag/acc_norm": 0.99}))      # a LIMIT run: ignored
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_task_signal(tmp_path):
    summary = tmp_path / "summary.jsonl"
    _signal_rows(summary, {"a": (0.48, 0.53, 1.00, 0.95), "a_mhc3": (0.49, 0.55, 0.99, 0.94),
                           "b": (0.50, 0.50, 1.0, 1.0)},
                 seeds=[("m_s1", 0.50), ("m_s2", 0.51), ("n_s1", 0.53), ("n_s2", 0.54)])
    models = task_signal.read_models([str(summary)])
    assert models[("a", "tpp50", 250)]["hellaswag/acc_norm"] == 0.53      # the LIMIT line did not override it
    assert "hellaswag/sample_len" not in models[("a", "tpp50", 250)]
    rows, runs = task_signal.analyse(models, "a(_mhc3)?", "tpp20", "tpp50", seed_re="[mn]_s[0-9]+")
    assert runs == ["a", "a_mhc3"]
    by = {(r["task"], r["metric"]): r for r in rows}
    assert set(by) == {("hellaswag", "acc_norm"), ("ladder_gsm8k_bpb", "bits_per_byte")}
    h = by[("hellaswag", "acc_norm")]
    assert h["late"] == pytest.approx(54.0) and h["gain"] == pytest.approx(5.5)
    assert h["z_chance"] == pytest.approx((0.54 - 0.25) / 0.005)
    assert h["z_gain"] == pytest.approx(0.055 / (0.005 * (2 / 2) ** 0.5))
    assert h["agree"] == 1.0 and h["arms"] == 2
    assert h["seed_sd"] == pytest.approx(100 * 0.5 ** 0.5 * 0.01)       # each arm: two seeds 0.01 apart
    assert h["F"] == pytest.approx(2 * 0.03 ** 2 / 2 / (0.5 * 0.01 ** 2))
    b = by[("ladder_gsm8k_bpb", "bits_per_byte")]
    assert b["gain"] == pytest.approx(0.05) and b["se"] == 0.002 and b["chance"] is None   # lower is better
    assert b["verdict"] == "keep" and h["verdict"] == "keep"
    rows, _ = task_signal.analyse(models, "b|a", "tpp20", "tpp50", min_z_gain=100)
    assert {r["verdict"] for r in rows} == {"flat"}
    rows, _ = task_signal.analyse(models, "a", "tpp20", "tpp50", min_z_chance=1e9)
    assert {r["task"]: r["verdict"] for r in rows} == {"hellaswag": "random", "ladder_gsm8k_bpb": "keep"}
    with pytest.raises(SystemExit, match="no run matching"):
        task_signal.analyse(models, "zzz", "tpp20", "tpp50")
    task_signal.main(["--summary", str(summary), "--runs", "a(_mhc3)?", "--csv", str(tmp_path / "s.csv"),
                      "--md", str(tmp_path / "s.md")])
    assert "| hellaswag | acc_norm |" in (tmp_path / "s.md").read_text()
    assert (tmp_path / "s.csv").read_text().startswith("task,metric,")
