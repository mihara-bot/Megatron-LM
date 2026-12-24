"""One GPU, one validated uniform R2 HF export. Run with python -m ladder.DAHC.dense.run."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import struct
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .probe import Calibration, allocate, instrument, intervention, schedules

TAGS = {20: "tpp20_iter11000", 50: "tpp50_iter27500", 100: "main_iter55000"}


def sample(prefix, count, length, seed):
    """Uniformly draw distinct packed blocks including the last next-token label."""
    binary = Path(str(prefix) + ".bin")
    with open(str(prefix) + ".idx", "rb") as f:
        magic, version, code = struct.unpack("<9sQB", f.read(18))
    if magic != b"MMIDIDX\0\0" or version != 1 or code not in (4, 5, 8):
        raise ValueError(f"Unsupported Megatron index {prefix}")
    dtype = {4: "<i4", 5: "<i8", 8: "<u2"}[code]
    tokens = np.memmap(binary, dtype=dtype, mode="r")
    starts = [
        i * (length + 1)
        for i in random.Random(seed).sample(range(len(tokens) // (length + 1)), count)
    ]
    x = np.stack([tokens[k : k + length + 1] for k in starts]).astype(np.int64)
    hashes = [hashlib.sha256(row.tobytes()).hexdigest() for row in x]
    return torch.from_numpy(x), dict(prefix=str(prefix), offsets=starts, sha256=hashes)


def inputs(train, valid, cal_count, test_count, length, seed):
    if os.path.samefile(str(train) + ".bin", str(valid) + ".bin"):
        raise ValueError("Need distinct training and validation files")
    cal, c = sample(train, cal_count, length, seed)
    test, t = sample(valid, test_count, length, seed)
    if set(c["sha256"]) & set(t["sha256"]):
        raise ValueError("Calibration and evaluation contain identical blocks")
    return cal, test, dict(calibration=c, heldout=t)


def save(path, doc):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(doc, allow_nan=False, sort_keys=True) + "\n")
    temp.replace(path)


def score(model, blocks, batch_size, chunk_size=512):
    """Mean NLL per sequence in nats. Avoid a [batch, length, vocab] logits allocation."""
    losses = []
    for b in blocks.split(batch_size):
        h = model.model(input_ids=b[:, :-1], use_cache=False).last_hidden_state
        y = b[:, 1:].reshape(-1)
        parts = []
        for i, vec in enumerate(h.flatten(0, 1).split(chunk_size)):
            start = i * chunk_size
            logits = model.lm_head(vec).float()
            parts.append(F.cross_entropy(logits, y[start : start + len(vec)], reduction="none"))
        losses.append(torch.cat(parts).view(len(b), -1).double().mean(1))
    return torch.cat(losses).cpu()


def select(model, cal, batch, matrices, penalty, out):
    """Only the training split is visible to layout selection. Resume by layer."""
    depth = len(model.model.layers)
    path = out / "selection.json"
    if path.exists():
        state = json.loads(path.read_text())
    else:
        state = dict(baseline=score(model, cal, batch).mean().item(), costs={}, wide={})
    for method, p in matrices.items():
        costs = state["costs"].setdefault(method, [])
        for i in range(len(costs), depth):
            with intervention(model, (2 * i, 2 * i + 1), p):
                cost = score(model, cal, batch).mean().item() - state["baseline"]
            costs.append(cost)
            save(path, state)
        state["wide"][method] = list(allocate(costs, depth // 4, penalty))
        save(path, state)
        print(f"Guided {method}: {state['wide'][method]}", flush=True)
    return state["wide"]


@torch.inference_mode()
def run(model, cal, test, batch, phases, stride, out, manifest, penalty=None):
    if model.training:
        raise ValueError("Only frozen eval-mode models are supported")
    widths = model.config.mhc_layer_widths
    if len(set(widths)) != 1:
        raise ValueError("Expected uniform residual widths")
    depth, n = len(widths), widths[0]
    cases = schedules(depth, n, phases, stride)
    jobs = {"baseline": ("identity", ())}
    for key, sites in cases.items():
        if sites:
            for method in ("pca", "read"):
                jobs[f"{key}.{method}"] = (method, sites)
    if penalty is not None:
        if n != 4 or "layout" not in phases or penalty < 0 or not math.isfinite(penalty):
            raise ValueError(
                "Guided layouts require mHC-4, layout and a finite nonnegative penalty"
            )
        for method in ("pca", "read"):
            jobs["layout.guided." + method] = (method, None)
    manifest = dict(manifest, depth=depth, width=n, batch=batch, plan=jobs, penalty=penalty)
    manifest = json.loads(json.dumps(manifest))
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Run identity changed. Use a fresh output directory")
    else:
        if any(out.glob("*.json")):
            raise ValueError("Orphaned results without manifest")
        save(path, manifest)
    fit_path = out / "calibration.json"
    if not fit_path.exists():
        observer = Calibration(depth, n)
        with instrument(model, observer.read, observer.write):
            for b in cal.split(batch):
                model.model(input_ids=b[:, :-1], use_cache=False)
        stats, proj = observer.fit(len(cal) * (cal.shape[1] - 1))
        save(fit_path, dict(stats=stats, matrices={k: v.tolist() for k, v in proj.items()}))
    fit = json.loads(fit_path.read_text())
    matrices = {
        k: torch.tensor(v, dtype=torch.float32, device=test.device)
        for k, v in fit["matrices"].items()
    }
    if penalty is not None:
        wide = select(model, cal, batch, matrices, penalty, out)
    results = {}
    for name, (method, sites) in jobs.items():
        if sites is None:
            sites = tuple(s for s in range(2 * depth) if s // 2 not in wide[method])
        path = out / (name + ".json")
        if not path.exists():
            edit = intervention(model, sites, matrices[method]) if sites else nullcontext()
            with edit:
                nll = score(model, test, batch)
            save(path, dict(name=name, nll=nll.tolist()))
        data = json.loads(path.read_text())
        nll = torch.tensor(data["nll"], dtype=torch.float64)
        if data["name"] != name or nll.shape != (len(test),) or not torch.isfinite(nll).all():
            raise ValueError(f"Invalid result {path}")
        if name == "baseline":
            baseline = nll
        delta = nll - baseline
        results[name] = dict(
            loss=nll.mean().item(),
            delta=delta.mean().item(),
            paired_se=delta.std().item() / len(test) ** 0.5 if len(test) > 1 else None,
        )
        print(f"{name}  nll={nll.mean():.6f}  delta={delta.mean():+.6f}", flush=True)
    save(out / "results.json", results)
    return results


def load_model(path, device):
    from ladder.export.hf_mhc.modeling_ladder_mhc import LadderMHCForCausalLM

    model, loading = LadderMHCForCausalLM.from_pretrained(
        str(path),
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if loading.get(key):
            raise ValueError(f"Checkpoint mismatch: {key}={loading[key]}")
    return model.to(device).eval().requires_grad_(False)


def main():
    import transformers

    from ladder.DAHC import blueprint
    from ladder.export.hf_mhc import configuration_ladder_mhc, modeling_ladder_mhc

    from . import probe

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=["llama3", "qwen3"], required=True)
    p.add_argument("--width", type=int, choices=[3, 4], required=True)
    p.add_argument("--tpp", type=int, choices=TAGS, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--init-seed", type=int, default=1234)
    p.add_argument("--runs", type=Path, default=Path.home() / "ckpts/runs")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--valid", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--phases", default="layer,window,layout")
    p.add_argument(
        "--penalty", type=float, help="Fit a layout on training blocks with this per-switch cost"
    )
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--calibration", type=int, default=32)
    p.add_argument("--heldout", type=int, default=64)
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--sample-seed", type=int, default=2401)
    a = p.parse_args()
    if min(a.calibration, a.heldout, a.batch, a.length, a.stride) < 1 or a.length > 4096:
        p.error("Positive sizes and length <= 4096 required")
    suffix = "" if a.init_seed == 1234 else f"_is{a.init_seed}"
    lr = "2e-3" if a.family == "llama3" else "2.8e-3"
    name = f"{a.family}_r2_muon_lr{lr}_mhc{a.width}{suffix}"
    hf = a.runs / name / "hf" / TAGS[a.tpp]
    meta = json.loads((hf / "export_meta.json").read_text())
    expected = Path(name) / "ckpt" / TAGS[a.tpp].split("_iter")[0]
    if not Path(meta["source_checkpoint"]).match(str(expected)):
        raise ValueError(f"Expected a source checkpoint ending in {expected}")
    if not meta["validation"]["passed"] or meta["iteration"] != a.tpp * 550:
        raise ValueError("Wrong or unvalidated HF export")
    out = a.out / name / TAGS[a.tpp]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cal, test, blocks = inputs(
            a.train, a.valid, a.calibration, a.heldout, a.length, a.sample_seed
        )
        model = load_model(hf, a.device)
        depth = 20 if a.family == "llama3" else 28
        if list(model.config.mhc_layer_widths) != [
            a.width
        ] * depth or model.config.qk_layernorm != (a.family == "qwen3"):
            raise ValueError("Wrong model architecture")
        for b in (cal, test):
            if b.min() < 0 or b.max() >= model.config.vocab_size:
                raise ValueError("Invalid token IDs for checkpoint")
        files = [
            Path(__file__),
            Path(probe.__file__),
            Path(blueprint.__file__),
            Path(modeling_ladder_mhc.__file__),
            Path(configuration_ladder_mhc.__file__),
            hf / "config.json",
            hf / "export_meta.json",
            hf / "model.safetensors",
        ]
        hashes = {}
        for file in files:
            with file.open("rb") as f:
                hashes[file.name] = hashlib.file_digest(f, "sha256").hexdigest()
        manifest = dict(
            device=a.device,
            family=a.family,
            tpp=a.tpp,
            init_seed=a.init_seed,
            checkpoint=str(hf),
            torch=torch.__version__,
            transformers=transformers.__version__,
            length=a.length,
            seed=a.sample_seed,
            blocks=blocks,
            hashes=hashes,
        )
        run(
            model,
            cal.to(a.device),
            test.to(a.device),
            a.batch,
            a.phases.split(","),
            a.stride,
            out,
            manifest,
            a.penalty,
        )


if __name__ == "__main__":
    main()
