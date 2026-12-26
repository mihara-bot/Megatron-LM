"""Add one-site mean maps to a completed P1, keeping the original probe files immutable."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from ladder.DAHC.dense import run
from ladder.DAHC.dense.probe import connections
from ladder.DAHC.ticket import experiment as exp
from ladder.DAHC.ticket import probe


def check_hashes(hashes, repo, hf):
    """The original manifest used absolute paths. Only the code checkout may move."""
    expected = {
        "ladder/DAHC/ticket/probe.py",
        "ladder/DAHC/ticket/experiment.py",
        "ladder/DAHC/dense/run.py",
        "ladder/DAHC/dense/probe.py",
        "ladder/DAHC/dense/hres.py",
        "ladder/DAHC/dense/hres_report.py",
        "ladder/export/hf_mhc/configuration_ladder_mhc.py",
        "ladder/export/hf_mhc/modeling_ladder_mhc.py",
    }
    actual = {
        str(hf / name): exp.digest(hf / name)
        for name in ("config.json", "model.safetensors", "export_meta.json")
    }
    actual.update({name: exp.digest(repo / name) for name in expected})
    saved = {}
    for name, digest in hashes.items():
        if name.endswith(".py"):
            name = "ladder/" + name.rsplit("/ladder/", 1)[-1]
        if name in saved:
            raise ValueError(f"Ambiguous source file: {name}")
        saved[name] = digest
    if actual != saved:
        raise ValueError("P1 checkpoint or probe code changed")


def read_case(path, identity, count):
    row = json.loads(path.read_text())
    nll = np.asarray(row.pop("nll"), dtype=float)
    if row != identity or nll.shape != (count,) or not np.isfinite(nll).all():
        raise ValueError(f"Invalid paired input: {path}")
    return nll


def matched_inputs(path, count):
    """Verify all per-block inputs against the original matched summaries before GPU work."""
    meta = {k: exp.digest(path / f"{k}.json") for k in ("manifest", "calibration")}
    calibration = json.loads((path / "calibration.json").read_text())
    summary = path / "p1/results.json"
    prior = json.loads(summary.read_text())
    plan = exp.cases("p1", calibration["stats"])
    if any(prior[k] != v for k, v in meta.items()) or prior["results"].keys() != plan.keys():
        raise ValueError(f"Missing or changed P1 source: {path}")
    losses = {}
    for name, (arm, sites) in plan.items():
        identity = dict(**meta, name=name, arm=arm, sites=sites)
        nll = read_case(path / "p1" / f"{name}.json", identity, count)
        losses[name] = nll
        old = prior["results"][name]
        check = probe.paired(nll, losses["original"])
        if old["sites"] != sites or any(abs(old[k] - v) > 1e-10 for k, v in check.items()):
            raise ValueError(f"Changed P1 losses: {name}")
    return (
        dict(**meta, p1=exp.digest(summary), worker=exp.digest(Path(__file__))),
        calibration,
        losses,
    )


@torch.inference_mode()
def measure(model, test, batch, path):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected a frozen model")
    signature, calibration, matched = matched_inputs(path, len(test))
    means = torch.tensor(calibration["matrices"]["mean"], device=test.device, dtype=torch.float32)
    modules = connections(model)
    n = modules[0].n
    if (
        means.shape != (len(modules), n, n)
        or len(matched) != len(modules) + 1
        or not torch.isfinite(means).all()
        or (means < 0).any()
        or (means.sum(-2) - 1).abs().max() > 0.005
    ):
        raise ValueError("Invalid P0 mean maps")
    out = path / "p1-mean"
    out.mkdir(exist_ok=True)
    # Re-evaluate the original on every restart. All differences use the same P1 baseline.
    original = matched.pop("original")
    baseline = probe.evaluate(model, test, batch, None, [])
    if not np.allclose(baseline, original, rtol=0, atol=1e-5):
        raise ValueError("Original NLL differs from P1")
    run.save(
        out / "original.json", dict(**signature, name="original", arm=None, sites=[], nll=baseline)
    )
    results = {}
    for i, (name, hard) in enumerate(matched.items()):
        file = out / f"{name}.json"
        identity = dict(**signature, name=name, arm="mean", sites=[i])
        if not file.exists():
            nll = probe.evaluate(model, test, batch, means, [i])
            run.save(file, dict(**identity, nll=nll))
        soft = read_case(file, identity, len(test))
        row = dict(
            sites=[i],
            original_nll=float(original.mean()),
            mean_nll=float(soft.mean()),
            matched_nll=float(hard.mean()),
        )
        for key, left, right in (
            ("mean_minus_original", soft, original),
            ("matched_minus_original", hard, original),
            ("matched_minus_mean", hard, soft),
        ):
            # Bootstrap the paired block differences, never subtract interval endpoints.
            diff = probe.paired(left, right)
            row[key] = diff["delta"]
            row[key + "_lo"] = diff["lo"]
            row[key + "_hi"] = diff["hi"]
        results[name] = row
        print(
            f"{name}  Mean − Original {row['mean_minus_original']:+.6f}  "
            f"Matched − Mean {row['matched_minus_mean']:+.6f}",
            flush=True,
        )
    run.save(out / "results.json", dict(**signature, results=results))
    return results


def main():
    import transformers

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=exp.LR)
    p.add_argument("width", type=int, choices=(3, 4))
    p.add_argument("seed", type=int, choices=exp.SEEDS)
    p.add_argument("--valid", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path.home() / "ckpts/runs")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    tag = exp.key(args.family, args.width, args.seed)
    path = args.root / "probe" / tag
    hf = args.runs / exp.export_dir(args.family, args.width, args.seed)
    with (path / "probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = json.loads((path / "manifest.json").read_text())
        count, length, batch = (2, 256, 1) if args.smoke else (64, 4096, 4)
        test, blocks = run.sample(args.valid, count, length, 2401)
        expected = dict(
            tag=tag,
            family=args.family,
            width=args.width,
            seed=args.seed,
            iteration=55000,
            stage_size="smoke" if args.smoke else "full",
            batch=batch,
            length=length,
            checkpoint=str(hf),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
        )
        if old["blocks"]["heldout"] != blocks or any(old[k] != v for k, v in expected.items()):
            raise ValueError(f"Changed P1 model, environment or validation blocks: {tag}")
        check_hashes(old["hashes"], Path(__file__).resolve().parents[3], hf)
        model = run.load_model(hf, "cuda")
        measure(model, test.cuda(), batch, path)


if __name__ == "__main__":
    main()
