"""P0 group interventions and P1 one-site scans on the same frozen validation blocks."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from ladder.DAHC.dense import hres, probe, run
from ladder.DAHC.ticket import experiment as exp


def paired(nll, baseline):
    delta = np.asarray(nll) - baseline
    rng = np.random.default_rng(2403)
    samples = delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return dict(nll=float(np.mean(nll)), delta=float(delta.mean()), lo=float(lo), hi=float(hi))


@torch.inference_mode()
def evaluate(model, blocks, batch, matrices, sites):
    """Change only the H_res returned by read(), before it is used by write()."""
    selected = set(sites)
    counts = [0] * len(probe.connections(model))

    def replace(site, pre, post, res):
        if site in selected:
            res.copy_(matrices[site])
            counts[site] += res.numel() // matrices[site].numel()

    with probe.instrument(model, reads=replace):
        losses = run.score(model, blocks, batch)
    if any(counts[i] != len(blocks) * (blocks.size(1) - 1) for i in selected):
        raise RuntimeError("Missed H_res read hook")
    return losses.tolist()


@torch.inference_mode()
def measure(model, stage, cal, test, batch, path, manifest):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected a frozen model")
    mfile, cfile = path / "manifest.json", path / "calibration.json"
    out = path / stage
    if mfile.exists():
        if json.loads(mfile.read_text()) != manifest:
            raise ValueError(f"Changed model, inputs or code in {path}. Use a new root.")
    else:
        if stage != "p0" or cfile.exists() or out.exists():
            raise ValueError("P0 must create the manifest first")
        run.save(mfile, manifest)
    if not cfile.exists():
        if stage != "p0":
            raise ValueError("Missing P0 calibration")
        obs = hres.HRes(len(probe.connections(model)), manifest["width"], cal.device)
        with probe.instrument(model, reads=obs.read):
            for b in cal.split(batch):
                model.model(input_ids=b[:, :-1], use_cache=False)
        data = obs.finish(len(cal) * (cal.size(1) - 1))
        run.save(cfile, exp.calibrate(data))
    calibration = json.loads(cfile.read_text())
    signature = dict(manifest=exp.digest(mfile), calibration=exp.digest(cfile))
    plan = exp.cases(stage, calibration["stats"])
    if stage == "p1":
        prior = json.loads((path / "p0/results.json").read_text())
        if any(prior[k] != v for k, v in signature.items()):
            raise ValueError("P0 source changed")
    out.mkdir(exist_ok=True)
    matrices = {
        k: torch.tensor(v, device=test.device, dtype=torch.float32)
        for k, v in calibration["matrices"].items()
    }
    results = {}
    cache = {}
    for name, (arm, sites) in plan.items():
        file = out / f"{name}.json"
        identity = dict(**signature, name=name, arm=arm, sites=sites)
        key = (arm, tuple(sites)) if sites else (None, ())
        if not file.exists():
            nll = cache.get(key)
            if nll is None:
                nll = evaluate(model, test, batch, matrices.get(arm), sites)
            run.save(file, dict(**identity, nll=nll))
        row = json.loads(file.read_text())
        nll = np.asarray(row.pop("nll"))
        if row != identity or nll.shape != (len(test),) or not np.isfinite(nll).all():
            raise ValueError(f"Stale or invalid result: {file}")
        cache[key] = nll.tolist()
        if name == "original":
            baseline = nll
            if stage == "p1":
                old = json.loads((path / "p0/original.json").read_text())["nll"]
                if not np.allclose(baseline, old, rtol=0, atol=1e-5):
                    raise ValueError("P1 baseline differs from P0")
        results[name] = dict(sites=sites, **paired(nll, baseline))
        print(f"{stage} {name}   delta={results[name]['delta']:+.6f}", flush=True)
    run.save(out / "results.json", dict(**signature, results=results))
    return results


def main():
    import transformers

    from ladder.DAHC.dense import hres_report
    from ladder.export.hf_mhc import configuration_ladder_mhc, modeling_ladder_mhc

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["p0", "p1"])
    p.add_argument("family", choices=exp.LR)
    p.add_argument("width", type=int, choices=[3, 4])
    p.add_argument("seed", type=int, choices=exp.SEEDS)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--valid", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path.home() / "ckpts/runs")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    tag = exp.key(args.family, args.width, args.seed)
    hf = args.runs / exp.export_dir(args.family, args.width, args.seed)
    meta = json.loads((hf / "export_meta.json").read_text())
    if (
        not meta["validation"]["passed"]
        or meta["iteration"] != 55000
        or not Path(meta["source_checkpoint"]).match(f"{hf.parent.parent.name}/ckpt/main")
    ):
        raise ValueError(f"Wrong or unvalidated export: {hf}")
    count, length, batch = (2, 256, 1) if args.smoke else (64, 4096, 4)
    cal, test, blocks = run.inputs(args.train, args.valid, count, count, length, 2401)
    files = [
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (
                exp,
                hres,
                hres_report,
                probe,
                run,
                configuration_ladder_mhc,
                modeling_ladder_mhc,
            )
        ],
        hf / "model.safetensors",
        hf / "config.json",
        hf / "export_meta.json",
    ]
    manifest = dict(
        tag=tag,
        family=args.family,
        width=args.width,
        seed=args.seed,
        iteration=55000,
        stage_size="smoke" if args.smoke else "full",
        batch=batch,
        length=length,
        blocks=blocks,
        checkpoint=str(hf),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        hashes={str(f): exp.digest(f) for f in files},
    )
    path = args.root / "probe" / tag
    path.mkdir(parents=True, exist_ok=True)
    with (path / "probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = run.load_model(hf, "cuda")
        if (
            list(model.config.mhc_layer_widths) != [args.width] * exp.DEPTH[args.family]
            or model.config.qk_layernorm != (args.family == "qwen3")
            or any(x.min() < 0 or x.max() >= model.config.vocab_size for x in (cal, test))
        ):
            raise ValueError(f"Unexpected architecture or token IDs for {tag}")
        measure(model, args.stage, cal.cuda(), test.cuda(), batch, path, manifest)


if __name__ == "__main__":
    main()
