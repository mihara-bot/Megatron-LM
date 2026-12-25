"""Frozen H_res observations on validated uniform-width ladder R2 exports."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from ladder.DAHC.dense import probe, run


class HRes:
    """Keep joint winner counts as well as matrix sums. Never store activations."""

    def __init__(self, sites, width, device):
        if width not in (3, 4):
            raise ValueError("Joint histogram supports mHC-3 and mHC-4")
        self.n = width
        self.powers = width ** torch.arange(width, device=device)
        self.counts = torch.zeros(sites, width**width, device=device, dtype=torch.long)
        self.sharp_counts = torch.zeros_like(self.counts)
        self.strict = self.counts.new_zeros(sites)
        self.sources = torch.arange(width, device=device)
        self.total = torch.zeros(sites, width, width, device=device, dtype=torch.double)
        self.effective = self.total.new_zeros(sites)
        self.ties = self.counts.new_zeros(sites)

    def read(self, site, pre, post, res):
        h = res.reshape(-1, self.n, self.n).float()
        self.total[site] += h.sum(0, dtype=torch.double)
        p = h / h.sum(1, keepdim=True)
        self.effective[site] += (-torch.xlogy(p, p).sum(1)).exp().sum(dtype=torch.double)
        # H[source, destination]. Digit j (least significant first) is the source of j.
        top, source = h.max(1)
        code = (source * self.powers).sum(1)
        self.counts[site].scatter_add_(0, code, torch.ones_like(code))
        # For each token, keep only bijective winners with high mean weight.
        valid = (source.sort(dim=1).values == self.sources).all(1)
        sharp = valid & (top.mean(1) >= 0.90)
        self.sharp_counts[site].scatter_add_(0, code, sharp.long())
        self.strict[site] += (valid & (top.amin(1) >= 0.90)).sum()
        self.ties[site] += ((h == top[:, None]).sum(1) > 1).any(1).sum()

    def finish(self, tokens):
        if tokens <= 0 or not (self.counts.sum(1) == tokens).all():
            raise ValueError("Incomplete H_res observations")
        mean = self.total.cpu() / tokens
        effective = self.effective.cpu() / (tokens * self.n)
        if not torch.isfinite(effective).all() or not torch.isfinite(mean).all():
            raise ValueError("Invalid transport")
        return dict(
            tokens=tokens,
            mean=mean.tolist(),
            counts=self.counts.tolist(),
            sharp_counts=self.sharp_counts.tolist(),
            token_all_columns90=(self.strict.double() / tokens).tolist(),
            res_effective_streams=effective.tolist(),
            tie_fraction=(self.ties.double() / tokens).tolist(),
        )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.inference_mode()
def collect(args, blocks, sample, tpp, width, seed):
    import transformers

    from ladder.export.hf_mhc import configuration_ladder_mhc, modeling_ladder_mhc

    llama = args.family == "llama3"
    lr = "2e-3" if llama else "2.8e-3"
    name = f"{args.family}_r2_muon_lr{lr}_mhc{width}" + ("" if seed == 1234 else f"_is{seed}")
    tag = run.TAGS[tpp]
    hf = args.runs / name / "hf" / tag
    meta = json.loads((hf / "export_meta.json").read_text())
    expected = Path(name) / "ckpt" / tag.split("_iter")[0]
    if (
        not Path(meta["source_checkpoint"]).match(str(expected))
        or meta["iteration"] != 550 * tpp
        or not meta["validation"]["passed"]
    ):
        raise ValueError(f"Wrong or unvalidated export {hf}")
    files = [
        Path(m.__file__) for m in (probe, run, configuration_ladder_mhc, modeling_ladder_mhc)
    ] + [Path(__file__), hf / "model.safetensors", hf / "config.json", hf / "export_meta.json"]
    manifest = dict(
        family=args.family,
        width=width,
        init_seed=seed,
        tpp=tpp,
        iteration=meta["iteration"],
        checkpoint=str(hf),
        batch=args.batch,
        length=args.length,
        sample_seed=args.sample_seed,
        sample=sample,
        hashes={p.name: digest(p) for p in files},
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        device=torch.cuda.get_device_name(),
        job=os.environ.get("SLURM_JOB_ID"),
    )
    out = args.out / f"{name}_{tag}.json"
    if out.exists():
        old = json.loads(out.read_text())["manifest"]
        if dict(old, job=manifest["job"]) != manifest:
            raise ValueError(f"Run changed, choose a new output directory: {out}")
        return
    print(f"Probing {hf}", flush=True)
    model = run.load_model(hf, "cuda")
    depth = 20 if llama else 28
    if (
        list(model.config.mhc_layer_widths) != [width] * depth
        or model.config.qk_layernorm != (not llama)
        or blocks.min() < 0
        or blocks.max() >= model.config.vocab_size
    ):
        raise ValueError(f"Unexpected architecture or token IDs for {hf}")
    obs = HRes(depth * 2, width, "cuda")
    with probe.instrument(model, obs.read):
        for batch in blocks.split(args.batch):
            model.model(input_ids=batch[:, :-1].cuda(), use_cache=False)
    run.save(out, dict(manifest=manifest, **obs.finish(len(blocks) * args.length)))
    print(f"Saved {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=["llama3", "qwen3"], required=True)
    p.add_argument("--valid", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path.home() / "ckpts/runs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=64)
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--sample-seed", type=int, default=2401)
    p.add_argument("--tpp", type=int, nargs="+", choices=run.TAGS, default=[100, 50, 20])
    p.add_argument("--width", type=int, nargs="+", choices=[3, 4], default=[4, 3])
    p.add_argument("--init-seed", type=int, nargs="+", default=[1234])
    args = p.parse_args()
    if min(args.blocks, args.length, args.batch) < 1 or args.length > 4096:
        p.error("Expected positive sizes and length <= 4096")
    args.out.mkdir(exist_ok=True, parents=True)
    blocks, sample = run.sample(args.valid, args.blocks, args.length, args.sample_seed)
    for tpp in args.tpp:
        for width in args.width:
            for seed in args.init_seed:
                collect(args, blocks, sample, tpp, width, seed)


if __name__ == "__main__":
    main()
