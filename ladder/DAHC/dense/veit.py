"""Backward path probes paired with a completed dense forward probe."""

import argparse
import fcntl
import hashlib
import json
import math
import random
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import probe, run
from .report import compare


def _write(original, modes, site, residual, branch_output, maps):
    def edge(x, exclude):
        # Gate only this edge. In particular residual also feeds the read and map networks.
        view = x.view_as(x)
        view.register_hook(lambda grad: torch.zeros_like(grad) if modes[site] == exclude else None)
        return view

    post, transport = maps
    return original(
        edge(residual, "branch"),
        edge(branch_output, "skip"),
        (edge(post, "skip"), edge(transport, "skip")),
    )


@contextmanager
def routes(model):
    """Reuse one forward graph. Skip holds H fixed, branch includes all map derivatives."""
    sites = probe.connections(model)
    modes = ["full"] * len(sites)
    installed = []
    try:
        for i, hc in enumerate(sites):
            if "write" in vars(hc) or hasattr(hc, "_probe_write") or hasattr(hc, "_probe_read"):
                raise RuntimeError("Nested mHC probes")
            hc.write = partial(_write, hc.write, modes, i)
            installed.append(hc)
        yield modes
    finally:
        for hc in installed:
            del hc.write


def head_vjp(model, hidden, targets, chunk=512):
    """Backpropagate mean next-token NLL once, without retaining full-vocabulary logits."""
    losses, grads = [], []
    for x, y in zip(hidden.detach().flatten(0, 1).split(chunk), targets.flatten().split(chunk)):
        x.requires_grad_(True)
        ce = F.cross_entropy(model.lm_head(x).float(), y, reduction="none")
        grads.append(torch.autograd.grad(ce.sum() / targets.numel(), x)[0])
        losses.append(ce.detach())
    return torch.cat(losses).double().mean(), torch.cat(grads).view_as(hidden)


@torch.enable_grad()
def measure(model, block, draws, seed):
    """One sequence per graph. Return additive products split at the first input token."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Expected frozen model in eval mode")
    rng = random.Random(seed)
    with routes(model) as modes:
        n = len(modes)
        leaf = model.model.embed_tokens(block[None, :-1]).detach().requires_grad_(True)
        h = model.model(inputs_embeds=leaf, use_cache=False).last_hidden_state
        loss, upstream = head_vjp(model, h, block[1:])

        def backward():
            return torch.autograd.grad(h, leaf, upstream, retain_graph=True)[0].double()

        def dot(a, b):
            per_token = (a * b).sum(dim=-1)[0]
            return torch.stack([per_token[0], per_token[1:].sum()])

        g = backward()
        repeat = backward() - g
        modes[:] = ["skip"] * n
        skip = backward()
        products = [dot(g, g), dot(repeat, repeat), dot(skip, g), dot(skip, skip)]
        modes[:] = ["full"] * n
        for s in range(n):
            modes[s] = "skip"
            diff = g - backward()
            products.extend([dot(diff, g), dot(diff, diff)])
            modes[s] = "full"

        norms = []
        for _ in range(draws):
            norms.append(skip.norm())
            for k in range(1, n + 1):
                modes[:] = ["skip"] * n
                for s in rng.sample(range(n), k):
                    modes[s] = "branch"
                norms.append(backward().norm())
        paths = torch.stack(norms).view(draws, n + 1).tolist() if draws else []
        return dict(nll=loss.item(), products=torch.stack(products).tolist(), paths=paths)


def participation(products):
    energy, repeat, skip, skip_sq = products[:4]
    if energy <= 0:
        return None
    shares = products[4::2] / energy
    length = shares.sum()
    centroid = np.arange(len(shares)) @ shares / length if abs(length) > 1e-12 else None
    return dict(
        energy=energy,
        repeat=math.sqrt(repeat / energy),
        skip=skip / energy,
        skip_norm=math.sqrt(skip_sq / energy),
        share=shares.tolist(),
        norm=np.sqrt(products[5::2] / energy).tolist(),
        length=length,
        centroid=centroid,
        relative_centroid=centroid / (len(shares) - 1) if centroid is not None else None,
    )


def path_stats(paths):
    if not paths:
        return None
    norms = np.asarray(paths)
    n = norms.shape[1] - 1
    avg = norms.mean(axis=0)
    mass = avg * np.array([math.comb(n, k) for k in range(n + 1)], dtype=float)
    if mass.sum() <= 0:
        raise ValueError("No path gradient reached the embeddings")
    mass /= mass.sum()
    return dict(
        samples_per_length=len(paths),
        mean_norm=avg.tolist(),
        mass=mass.tolist(),
        mean_length=mass @ np.arange(n + 1),
        max_draw_fraction=[max(col) / sum(col) if sum(col) else None for col in norms.T],
    )


def summarize(rows, forward, plan):
    products = np.sum([r["products"] for r in rows], axis=0)
    total = participation(products.sum(axis=1))
    if total is None:
        raise ValueError("Zero embedding gradient")
    result = dict(
        blocks=len(rows),
        all=total,
        first=participation(products[:, 0]),
        rest=participation(products[:, 1]),
        first_energy_fraction=products[0, 0] / total["energy"],
        paths=path_stats([draw for r in rows for draw in r["paths"]]),
    )

    def nll(name):
        data = json.loads((forward / (name + ".json")).read_text())
        if data["name"] != name or len(data["nll"]) < len(rows):
            raise ValueError(f"Invalid forward data for {name}")
        return np.array(data["nll"][: len(rows)])

    base = nll("baseline")
    result["max_abs_baseline_difference"] = max(abs(base - [r["nll"] for r in rows]))
    shares = np.array(total["share"]).reshape(-1, 2).sum(axis=1)
    result["layer_share"] = shares.tolist()
    result["forward"] = {}
    for method in ("pca", "read"):
        if f"layer.0.{method}" not in plan:
            continue
        delta = [(nll(f"layer.{i}.{method}") - base).mean() for i in range(len(shares))]
        rho = compare(
            {str(i): s for i, s in enumerate(shares)}, {str(i): d for i, d in enumerate(delta)}
        )["spearman"]
        result["forward"][method] = dict(layer_delta=delta, spearman=rho)
    return result


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def evaluate(forward, out, count, draws, seed, device):
    import transformers

    from ladder.export.hf_mhc import configuration_ladder_mhc, modeling_ladder_mhc

    manifest = forward / "manifest.json"
    meta = json.loads(manifest.read_text())
    if json.loads((forward / "results.json").read_text()).keys() != meta["plan"].keys():
        raise ValueError("Incomplete forward probe")
    held = meta["blocks"]["heldout"]
    if not 1 <= count <= len(held["offsets"]) or draws < 0:
        raise ValueError("Invalid block or draw count")
    blocks, identity = run.sample(
        Path(held["prefix"]), len(held["offsets"]), meta["length"], meta["seed"]
    )
    if identity != held:
        raise ValueError("Forward validation sample changed")
    hf = Path(meta["checkpoint"])
    for path in (
        hf / "model.safetensors",
        hf / "config.json",
        hf / "export_meta.json",
        Path(modeling_ladder_mhc.__file__),
        Path(configuration_ladder_mhc.__file__),
        Path(probe.__file__),
        Path(run.__file__),
    ):
        if digest(path) != meta["hashes"][path.name]:
            raise ValueError(f"Forward identity mismatch for {path.name}")
    spec = dict(
        forward_manifest=digest(manifest),
        code=digest(Path(__file__)),
        blocks=count,
        draws=draws,
        seed=seed,
        device=device,
        torch=torch.__version__,
        transformers=transformers.__version__,
    )
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError("Veit settings changed. Use a new output directory")
    else:
        if any(out.glob("*.json")):
            raise ValueError("Missing Veit manifest")
        run.save(path, spec)
    rows = []
    model = None
    for i, block in enumerate(blocks[:count]):
        path = out / f"block.{i}.json"
        if not path.exists():
            if model is None:
                model = run.load_model(hf, device)
            row = measure(model, block.to(device), draws, seed + i)
            run.save(path, row)
        rows.append(json.loads(path.read_text()))
        print(f"Veit {i+1}/{count}  nll={rows[-1]['nll']:.6f}", flush=True)
    result = summarize(rows, forward, meta["plan"])
    run.save(out / "results.json", result)
    print(f"length={result['all']['length']:.4f}  repeat={result['all']['repeat']:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--draws", type=int, default=1, help="Subsets per length per block")
    parser.add_argument("--seed", type=int, default=2402)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    out = args.out or args.forward / "veit"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args.forward, out, args.blocks, args.draws, args.seed, args.device)


if __name__ == "__main__":
    main()
