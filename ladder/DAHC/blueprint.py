"""mHC blueprints from ladder/DAHC/mhc_probe.py statistics: merge, report, compare.

    python -m ladder.DAHC.blueprint merge PROBE_DIR [--out FILE]      # default PROBE_DIR/blueprint.json
    python -m ladder.DAHC.blueprint report FILE [--compare FILE2] [--csv OUT]

merge sums the rank files (tensor-parallel rank 0 only, the other TP ranks see the same tokens) and
writes the blueprint that --mhc-blueprint-path reads (megatron/core/transformer/mhc_blueprint.py):
per sublayer the token means of H_pre, H_post and H_res, plus diagnostics. H_res[i][j] is the weight
from source stream i to target stream j (the residual write is H_res^T X).

Diagnostics per sublayer (the measures of compass-merge's H_res analysis, docs/hres_to_da_hc.md):
  q, perm        best one-to-one share max_pi mean_j M[pi(j), j] (uniform 1/n, permutation 1) and that
                 pi as the source of each target stream
  diag           mean diagonal weight of M
  static_norm    ||M - U||_F, U = 1/n everywhere: how far the mean transport is from uniform mixing
  dynamic_rms    sqrt(E||H - M||_F^2): token-to-token spread around M
  pre_std, post_std   token spread of the gates (mean over streams)
  diff_energy    share of the sublayer input's energy in the stream differences, tr(QGQ) / tr(G)
  diff_spectrum  eigenvalues of the difference part of G, largest first, as shares of tr(QGQ)
report --compare matches the two files' stream labels with one permutation per width (the labels are
arbitrary up to a relabeling of the whole network) and lists the per-sublayer distance of M.
"""
import argparse
import glob
import itertools
import json
import math
import os
import sys

import torch

FORMAT = "mhc-blueprint-v1"


def _sort_key(key):
    layer, kind = key.split(".")
    return int(layer), kind != "attn"


def _best_perm(m):
    n = m.shape[0]
    best = max(itertools.permutations(range(n)), key=lambda p: sum(m[p[j], j] for j in range(n)))
    return float(sum(m[best[j], j] for j in range(n)) / n), list(best)


def _diagnostics(entry):
    n, t = entry["n"], entry["tokens"]
    pre, post, res = entry["h_pre"] / t, entry["h_post"] / t, entry["h_res"] / t
    q, perm = _best_perm(res)
    dyn = max(float(entry["h_res_sq"].sum() / t - res.square().sum()), 0.0)
    gram = entry["gram"] / t
    proj = torch.eye(n, dtype=torch.float64) - 1.0 / n
    diff = proj @ gram @ proj
    eig = torch.linalg.eigvalsh(diff).flip(0)[: n - 1].clamp_min(0)
    total_diff = float(eig.sum())
    var = lambda sq, mean: (sq / t - mean.square()).clamp_min(0).sqrt().mean()
    return {
        "q": q, "perm": perm,
        "diag": float(res.diagonal().mean()),
        "static_norm": float((res - 1.0 / n).norm()),
        "dynamic_rms": math.sqrt(dyn),
        "pre_std": float(var(entry["h_pre_sq"], pre)),
        "post_std": float(var(entry["h_post_sq"], post)),
        "row_sum_dev": float((res.sum(1) - 1).abs().max()),
        "col_sum_dev": float((res.sum(0) - 1).abs().max()),
        "stream_energy": float(gram.trace() / n),
        "diff_energy": float(diff.trace() / gram.trace()),
        "diff_spectrum": [float(v / total_diff) if total_diff > 0 else 0.0 for v in eig],
    }


def merge(probe_dir, out=None):
    files = sorted(glob.glob(os.path.join(probe_dir, "rank*.pt")))
    if not files:
        sys.exit(f"no rank*.pt in {probe_dir}")
    total, meta, transitions = {}, None, {}
    for f in files:
        payload = torch.load(f, map_location="cpu", weights_only=False)
        m = payload["meta"]
        if m.get("tp_rank", 0) != 0:
            continue
        keys = ("num_layers", "layout", "peak", "hidden_size", "iteration")
        if meta is None:
            meta, transitions = m, payload.get("transitions", {})
        elif any(m.get(k) != meta.get(k) for k in keys):
            sys.exit(f"{f}: meta {m} differs from {meta}")
        for key, entry in payload["stats"].items():
            acc = total.get(key)
            if acc is None:
                total[key] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in entry.items()}
                continue
            if acc["n"] != entry["n"]:
                sys.exit(f"{f}: {key} has width {entry['n']}, other ranks {acc['n']}")
            for k, v in entry.items():
                if torch.is_tensor(v):
                    acc[k] += v
            acc["tokens"] += entry["tokens"]
    sublayers = {}
    for key in sorted(total, key=_sort_key):
        e = total[key]
        t = e["tokens"]
        sublayers[key] = {
            "n": e["n"], "tokens": t,
            "h_pre": (e["h_pre"] / t).tolist(),
            "h_post": (e["h_post"] / t).tolist(),
            "h_res": (e["h_res"] / t).tolist(),
            "diag": _diagnostics(e),
        }
    blueprint = {
        "format": FORMAT,
        "num_layers": meta["num_layers"], "layout": meta["layout"], "peak": meta["peak"],
        "hidden_size": meta["hidden_size"], "contract": meta.get("contract", "mean"),
        "source": {"probe_dir": os.path.abspath(probe_dir), "iteration": meta.get("iteration"),
                   "ranks": len(files), "blueprint_used": meta.get("blueprint"),
                   "learned_transitions": meta.get("learned_transitions", False)},
        "sublayers": sublayers,
        "transitions": {k: v.tolist() for k, v in transitions.items()},
    }
    missing = [f"{l}.{k}" for l in range(1, meta["num_layers"] + 1) for k in ("attn", "mlp")
               if f"{l}.{k}" not in sublayers]
    if missing:
        sys.exit(f"probe has no tokens for {missing}")
    out = out or os.path.join(probe_dir, "blueprint.json")
    with open(out, "w") as f:
        json.dump(blueprint, f, indent=1)
    print(f"wrote {out}: {len(sublayers)} sublayers, iteration {meta.get('iteration')}, "
          f"{sublayers[next(iter(sublayers))]['tokens']} tokens each")
    return blueprint


def _load(path):
    with open(path) as f:
        bp = json.load(f)
    if bp.get("format") != FORMAT:
        sys.exit(f"{path} is not an mHC blueprint")
    return bp


def _permute(entry, sigma):
    """The entry with stream labels renamed old i -> new sigma[i]."""
    n = entry["n"]
    inv = [0] * n
    for i, s in enumerate(sigma):
        inv[s] = i
    m = torch.tensor(entry["h_res"], dtype=torch.float64)
    return m[inv][:, inv]


def _relabel(a, b):
    """Per width, the permutation of b's labels that best matches a over all sublayers of that width."""
    best = {}
    for n in sorted({e["n"] for e in a["sublayers"].values()}):
        keys = [k for k, e in a["sublayers"].items() if e["n"] == n]
        def cost(sigma):
            return sum(float((torch.tensor(a["sublayers"][k]["h_res"], dtype=torch.float64)
                              - _permute(b["sublayers"][k], sigma)).square().sum()) for k in keys)
        best[n] = min(itertools.permutations(range(n)), key=cost)
    return best


def report(path, compare=None, csv=None):
    bp = _load(path)
    other = _load(compare) if compare else None
    if other is not None and set(other["sublayers"]) != set(bp["sublayers"]):
        sys.exit(f"{path} and {compare} have different sublayers")
    sigma = _relabel(bp, other) if other is not None else {}
    src = bp["source"]
    print(f"{path}: {bp['num_layers']} layers, layout {bp['layout']}, iteration {src.get('iteration')}, "
          f"blueprint used {src.get('blueprint_used')}, learned transitions {src.get('learned_transitions')}")
    cols = ["key", "n", "q", "perm", "diag", "static", "dynamic", "pre_std", "post_std", "diffE", "spec0",
            "pre", "post"]
    if other is not None:
        cols += ["dist", "perm_match"]
    rows = []
    for key, e in bp["sublayers"].items():
        d = e["diag"]
        row = [key, e["n"], f"{d['q']:.3f}", "".join(map(str, d["perm"])), f"{d['diag']:.3f}",
               f"{d['static_norm']:.3f}", f"{d['dynamic_rms']:.3f}", f"{d['pre_std']:.3f}",
               f"{d['post_std']:.3f}", f"{d['diff_energy']:.3f}", f"{d['diff_spectrum'][0]:.2f}",
               " ".join(f"{v:.2f}" for v in e["h_pre"]), " ".join(f"{v:.2f}" for v in e["h_post"])]
        if other is not None:
            o = other["sublayers"][key]
            s = sigma[e["n"]]
            m_o = _permute(o, s)
            dist = float((torch.tensor(e["h_res"], dtype=torch.float64) - m_o).norm())
            q_o, perm_o = _best_perm(m_o)
            row += [f"{dist:.3f}", int(perm_o == d["perm"])]
        rows.append(row)
    widths = [max(len(str(c)), *(len(str(r[i])) for r in rows)) for i, c in enumerate(cols)]
    print("  ".join(str(c).rjust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(v).rjust(w) for v, w in zip(r, widths)))
    qs = [e["diag"]["q"] for e in bp["sublayers"].values()]
    print(f"mean q {sum(qs) / len(qs):.3f}; distinct dominant permutations "
          f"{len({tuple(e['diag']['perm']) for e in bp['sublayers'].values()})}")
    if other is not None:
        match = sum(r[-1] for r in rows)
        print(f"vs {compare} (labels matched per width: {sigma}): {match}/{len(rows)} dominant permutations equal")
    for layer, m in bp.get("transitions", {}).items():
        print(f"transition into layer {layer}:")
        for line in m:
            print("   " + " ".join(f"{v:+.3f}" for v in line))
    if csv:
        with open(csv, "w") as f:
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join(str(v) for v in r) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("probe_dir")
    m.add_argument("--out")
    r = sub.add_parser("report")
    r.add_argument("blueprint")
    r.add_argument("--compare")
    r.add_argument("--csv")
    args = ap.parse_args(argv)
    if args.cmd == "merge":
        merge(args.probe_dir, args.out)
    else:
        report(args.blueprint, args.compare, args.csv)


if __name__ == "__main__":
    main()
