"""Calibration and frozen post-write interventions for uniform ladder mHC exports."""

from contextlib import contextmanager
from functools import partial

import torch

from ladder.DAHC.blueprint import _diagnostics


def connections(model):
    return [
        hc
        for layer in model.model.layers
        for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection)
    ]


@contextmanager
def instrument(model, reads=None, writes=None):
    """Install only on this model. Writes must return the replacement state."""
    installed = []
    try:
        for site, hc in enumerate(connections(model)):
            for name, fn in (("_probe_read", reads), ("_probe_write", writes)):
                if fn is None:
                    continue
                if hasattr(hc, name):
                    raise RuntimeError("Nested mHC probes")
                setattr(hc, name, partial(fn, site))
                installed.append((hc, name))
        yield
    finally:
        for module, name in installed:
            delattr(module, name)


def future_gram(read, transport):
    """Pull future mean read shares back to each post-write boundary.

    H[source,destination] sends X to H.T @ X. The current branch has already read.
    The output is the stream mean, unlike the learned readout in the MoE study.
    """
    n = read.shape[-1]
    out = torch.empty_like(transport)
    out[-1].fill_(1 / n**2)
    for s in range(len(read) - 1, 0, -1):
        h = transport[s]
        r = read[s] / read[s].sum()
        out[s - 1] = torch.outer(r, r) + h @ out[s] @ h.T
    return out


def projectors(matrix):
    """Keep the mean and n-2 leading contrasts, returning rank n-1 orthoprojectors."""
    n = matrix.size(-1)
    # Helmert basis isolates contrasts even for a singular matrix.
    z = matrix.new_zeros((n, n - 1))
    for j in range(1, n):
        z[:j, j - 1] = 1
        z[j, j - 1] = -j
    z /= z.norm(dim=0)
    gram = z.T @ matrix @ z
    eigenvalues, axes = torch.linalg.eigh((gram + gram.mT) * 0.5)
    dropped = z @ axes[..., :1]
    return (
        torch.eye(n, dtype=matrix.dtype, device=matrix.device) - dropped @ dropped.mT,
        eigenvalues,
    )


class Calibration:
    """Token-weighted map moments and post-write geometry. No saved activations."""

    def __init__(self, depth, n):
        self.n = n
        self.sums = [dict(n=n, tokens=0, written=0) for _ in range(2 * depth)]

    def read(self, site, pre, post, res):
        d = self.sums[site]
        pre = pre.reshape(-1, self.n).float()
        d["tokens"] += len(pre)
        for k, a in (
            ("h_pre", pre),
            ("h_post", post.reshape(-1, self.n).float()),
            ("h_res", res.reshape(-1, self.n, self.n).float()),
        ):
            for name, v in ((k, a), (k + "_sq", a.square())):
                d[name] = d.get(name, 0) + v.sum(0, dtype=torch.float64)
        d["share"] = d.get("share", 0) + (pre / pre.sum(-1, keepdim=True)).sum(
            0, dtype=torch.float64
        )

    def write(self, site, state):
        d = self.sums[site]
        x = state.reshape(-1, self.n, state.shape[-1] // self.n).float()
        d["written"] += len(x)
        # Per-token cosine (not cosine of the mean). Accumulate small matrices only.
        gram = torch.bmm(x, x.mT) / x.size(-1)
        norm = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-30).rsqrt()
        cos = gram * norm.unsqueeze(-1) * norm.unsqueeze(-2)
        d["gram"] = d.get("gram", 0) + gram.sum(0, dtype=torch.float64)
        d["cos"] = d.get("cos", 0) + cos.sum(0, dtype=torch.float64)
        return state

    def fit(self, tokens):
        n = self.n
        if not all(d["tokens"] == d["written"] == tokens > 0 for d in self.sums):
            raise ValueError("Incomplete calibration or missed read/write hook")
        rows = [{k: v.cpu() if torch.is_tensor(v) else v for k, v in d.items()} for d in self.sums]

        def means(k):
            return torch.stack([r[k] for r in rows]) / tokens

        gram = means("gram")
        future = future_gram(means("share"), means("h_res"))
        proj, spectra = {}, {}
        for method, m in (("pca", gram), ("read", future)):
            proj[method], spectra[method] = projectors(m)
        q = torch.eye(n, dtype=torch.float64) - 1 / n
        stats = []
        for s, d in enumerate(rows):
            diag = _diagnostics(d)
            cosine = d["cos"] / tokens
            eig = torch.linalg.eigvalsh(gram[s]).clamp_min(0)
            if not eig.sum() > 0:
                raise ValueError(f"No activation energy at site {s}")
            probs = eig / eig.sum()
            contrast = q @ gram[s] @ q
            visible = (contrast * future[s]).sum().clamp_min(0)
            info = dict(
                site=s,
                layer=s // 2,
                kind="mlp" if s % 2 else "attn",
                depth_fraction=(s + 1) / len(rows),
                n=n,
                tokens=tokens,
                cosine=float((cosine.sum() - cosine.trace()) / (n * (n - 1))),
                effective_rank=float(torch.exp(-torch.special.xlogy(probs, probs).sum())),
                visible_energy=float(visible),
                **diag,
            )
            for name in ("h_pre", "h_post", "h_res", "share", "gram"):
                info[name] = (d[name] / tokens).tolist()
            for method, p in proj.items():
                lost = torch.eye(n, dtype=p.dtype) - p[s]
                info[method + "_contrast_spectrum"] = spectra[method][s].tolist()
                info[method + "_discarded_energy"] = float((lost * gram[s]).sum().clamp_min(0))
                info[method + "_discarded_visible"] = float(
                    (lost @ gram[s] @ lost * future[s]).sum().clamp_min(0)
                )
            stats.append(info)
        return stats, proj


def schedules(depth, n, phases, stride=1):
    """Each entry names the post-write sites to EDIT. Empty means untouched."""
    if depth < 4 or depth % 4 or n not in (3, 4) or stride < 1:
        raise ValueError("Expected uniform mHC-3/4 with depth divisible by four")
    if not phases or set(phases) - {"point", "layer", "window", "layout", "stats"}:
        raise ValueError("Unknown probe phase")
    cases = {"baseline": ()}
    q = depth // 4
    if "point" in phases:
        for s in range(2 * depth):
            cases[f"point.{s}"] = (s,)
    if "layer" in phases:
        for i in range(depth):
            cases[f"layer.{i}"] = (2 * i, 2 * i + 1)
    if "window" in phases:
        for i in sorted(set(range(0, depth - q + 1, stride)) | {depth - q}):
            cases[f"window.{i}"] = tuple(range(2 * i, 2 * (i + q)))
    if "layout" in phases:
        # Identical to the unnumbered spread in mhc_depth_widths for 20/28 layers.
        span = depth // 16 if depth % 16 == 0 else 1
        wide = {
            "flat": (),
            "front": range(q),
            "middle": range(2 * q, 3 * q),
            "back": range(3 * q, depth),
            "spread": [i for i in range(depth) if i % (4 * span) in range(span, 2 * span)],
        }
        for k, keep in wide.items():
            cases["layout." + k] = tuple(s for s in range(2 * depth) if s // 2 not in keep)
    return cases


def compress(state, matrix):
    """A projection in stream coordinates, applied to every channel and token."""
    x = state.unflatten(-1, (matrix.shape[0], -1)).float()
    return (matrix @ x).flatten(-2).to(state.dtype)


@contextmanager
def intervention(model, active, matrices):
    # Last write is immediately averaged. Bypass this exact null intervention to
    # avoid spuriously scoring a second BF16 rounding of the output mean.
    active = set(active) - {len(matrices) - 1}

    def edit(site, x):
        return compress(x, matrices[site]) if site in active else x

    with instrument(model, writes=edit):
        yield


def allocate(costs, budget, penalty):
    """Maximize protected calibration NLL minus penalty per internal width change."""
    if not 0 < budget <= len(costs) or penalty < 0:
        raise ValueError("Invalid wide-layer budget or transition penalty")
    states = {(0, None): (0.0, ())}
    for i, cost in enumerate(costs):
        nxt = {}
        for (used, last), (value, wide) in states.items():
            for bit in (0, 1):
                key = used + bit, bit
                if used + bit > budget:
                    continue
                gain = cost * bit - penalty * (last is not None and last != bit)
                candidate = value + gain, wide + ((i,) if bit else ())
                if key not in nxt or candidate[0] > nxt[key][0]:
                    nxt[key] = candidate
        states = nxt
    return max(v for (k, _), v in states.items() if k == budget)[1]
