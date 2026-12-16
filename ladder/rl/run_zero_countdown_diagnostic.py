"""Preview or submit an evaluation-only Countdown diagnostic on existing HF checkpoints."""

import argparse
import json
import os
import re
from pathlib import Path

from ladder.margin.run_r2_margin_matrix import submit_jobs
from ladder.rl import run_zero_rl as pilot
from ladder.rl.zero_countdown import ARMS, FIXED_T, LONG_ARMS, SAMPLES, pretrain_key
from ladder.rl.zero_countdown.data import EXCLUSIONS
from ladder.rl.zero_countdown.diagnostic import TEST_SHA256

LOGS = pilot.REPO / "logs/zero_countdown_diagnostic"
WORKER = '"$VENV/bin/python" -m ladder.rl.zero_countdown.diagnostic'
DEFAULT_ARMS = LONG_ARMS


def jobs(arms, qos):
    yield pilot.stage("prepare", [], "prepare", 0, 1, qos, worker=WORKER)
    parents = []
    for arm in arms:
        label = f"eval-{arm}"
        parents.append(label)
        yield pilot.stage(label, ["prepare"], f"evaluate --arm {arm}", 1, 2, qos, worker=WORKER)
    yield pilot.stage("report", parents, "report", 0, 1, qos, worker=WORKER)


def study_settings(arms, out_root, source_runs, data_root, steps=(0, 500)):
    models = {
        arm: {
            str(step): (
                str(source_runs / arm / "hf" / f"iter_{step}")
                if step
                else pilot.start(pretrain_key(arm), out_root)["BASE_MODEL"]
            )
            for step in steps
        }
        for arm in arms
    }
    return dict(
        models=models,
        exclusions=[str(data_root / "countdown" / name) for name in EXCLUSIONS],
        temperature=FIXED_T,
        samples=SAMPLES,
        test_sha256=TEST_SHA256,
    )


def check_inputs(settings, env):
    files = [Path(env["VENV"]) / "bin/python", Path(env["VLLM_PYTHON"])]
    files.extend(Path(p) for p in settings["exclusions"])
    for checkpoints in settings["models"].values():
        for step, folder in checkpoints.items():
            model = Path(folder)
            files.extend(
                model / name for name in ("config.json", "model.safetensors", "tokenizer.json")
            )
            metadata = model / "export_meta.json"
            if step != "0" or metadata.exists():
                meta = json.loads(metadata.read_text())
                expected = pilot.PRETRAIN_ITER if step == "0" else int(step)
                if meta.get("iteration") != expected:
                    raise ValueError(f"Expected step {expected} in {model}")
                if (meta.get("validation") or {}).get("passed") is False:
                    raise ValueError(f"HF export validation failed in {model}")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing input {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="contrastive-500")
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=DEFAULT_ARMS)
    parser.add_argument("--out-root", type=Path, default=pilot.ROOT / "ckpts")
    parser.add_argument(
        "--source-runs", type=Path, help="Existing run directory containing <arm>/hf/iter_500"
    )
    parser.add_argument("--data-root", type=Path, default=pilot.ROOT / "data")
    parser.add_argument("--qos", default="polaris_std_zhuangxinlin")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Invalid study name")
    if len(set(args.arms)) != len(args.arms):
        parser.error("Supply each arm only once")
    out_root, data_root = args.out_root.resolve(), args.data_root.resolve()
    source = (args.source_runs or out_root / "rlvr/zero_countdown/contrastive-500").resolve()
    settings = study_settings(args.arms, out_root, source, data_root)
    study = LOGS / args.name
    graph = list(jobs(args.arms, args.qos))
    print(study, json.dumps(settings, indent=2))
    for label, parents, _, options in graph:
        print(label, ",".join(parents) or "-", " ".join(options), sep="\t")
    if not args.submit:
        return

    env = pilot.environment(500, out_root, data_root)
    env.update(
        PYTHONPATH=os.pathsep.join((str(pilot.REPO), env["RL_EXTRA"])),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        CD_STUDY=str(study),
    )
    try:
        check_inputs(settings, env)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    manifest = study / "study.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            parser.error("Study inputs changed. Choose a new --name")
    else:
        if (study / "jobs.tsv").exists() or (study / "answers").exists():
            parser.error("Study directory already in use. Choose a new --name")
        study.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(settings, indent=2))
    os.chdir(pilot.REPO)
    submit_jobs(graph, env, study, f"cd-diag-{args.name}-", retry_failed=args.retry_failed)


if __name__ == "__main__":
    main()
