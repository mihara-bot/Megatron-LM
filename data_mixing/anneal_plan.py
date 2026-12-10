"""Plan decay-phase (anneal) arms on the natural suffix of a frozen duration experiment.

Every arm forks from the duration experiment's A checkpoint at the decay start and trains
through the end of the decay, so each effect is measured on the final model:

  A        the natural order again: a rerun of the duration A, which sets the noise floor
  B        the natural order, with target label tokens weighted by --factor
  Burst    the natural blocks; in each window, every target-bearing block moves into the
           middle step(s), keeping the relative order of target and background blocks
  C-fresh  replaces target-free blocks with unseen target documents (target share x factor)
  C-rep    the same positions as C-fresh, filled with the target documents A itself sees in
           this phase, in order of first appearance: the same unique data as A and B, each
           document seen about factor times

The held-out code sets (target, target_large) and their content are excluded from C-fresh.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data_mixing.pilot_plan import (TARGETS, Replay, load_train, pack_documents, plan_orders, read_index,
                                    step_stats, unique_unseen, write_plan, write_spans)

ARMS = {
    "A": dict(order="A"),
    "B": dict(order="A", weighted=True),
    "Burst": dict(order="Burst"),
    "C-fresh": dict(order="C", extra="extra"),
    "C-rep": dict(order="C", extra="extra_rep"),
}


def burst(counts, gbs):
    """Move a window's target-bearing blocks into its middle step(s), keeping both relative orders."""
    steps = len(counts) // gbs
    ids = np.arange(len(counts))
    hits = ids[counts > 0]
    need = -(-len(hits) // gbs)
    if not need:
        return ids
    lo = (steps - need) // 2 * gbs
    order = np.empty_like(ids)
    order[lo:lo + len(hits)] = hits
    rest = np.ones(len(ids), dtype=bool)
    rest[lo:lo + len(hits)] = False
    order[rest] = ids[counts == 0]
    return order


def first_seen(replay, positions):
    """Target documents with labels in these blocks, in order of first appearance."""
    seen, docs = set(), []
    for position in positions:
        for doc in replay.target_docs(position):
            if doc not in seen:
                seen.add(doc)
                docs.append(doc)
    return np.asarray(docs, dtype=np.int64)


def prepare(args, out):
    manifest, index, labels, _, cache_hash, indices = load_train(args)
    lengths = index[0]
    replay = Replay(indices, lengths, labels)
    g, length = args.gbs, args.length
    dur = json.loads((args.duration_plan / "plan.json").read_text())
    if ((dur["cache_hash"], dur["gbs"], dur["length"], dur["seed"], dur["target"], dur["train_iters"])
            != (cache_hash, g, length, args.seed, args.target, args.train_iters)
            or dur.get("suffix") != "natural" or dur["start"] + dur["steps"] != args.start or dur["tail"] != args.steps):
        raise ValueError(f"the anneal phase must be the natural suffix of {args.duration_plan}")
    orders, counts, extra, stats = plan_orders(replay, SimpleNamespace(**{**vars(args), "tail": 0, "short_steps": 0}))
    del orders["E"], stats["E"]
    start, n = args.start * g, len(counts)
    natural = np.load(args.duration_plan / "A.npy", mmap_mode="r")[(args.start - dur["start"]) * g:]
    if not np.array_equal(orders["A"], natural):
        raise ValueError("the anneal stream differs from the duration experiment's A")
    window = args.window * g
    orders["Burst"] = orders["A"].copy()
    for lo in range(0, n, window):
        moved = burst(counts[lo:lo + window], g)
        orders["Burst"][lo:lo + window] = orders["A"][lo:lo + window][moved]
    stats["Burst"] = step_stats(counts[orders["Burst"] - start], g, length)
    for arm, order in orders.items():
        np.save(out / f"{arm}.npy", order)
    write_spans(out, replay, start, counts)

    rows = {}
    for arm, order in orders.items():
        mass = np.full(n, length)
        base = order >= 0
        mass[base] = counts[order[base] - start]
        rows[arm] = mass.reshape(-1, g).sum(1)
    with (out / "exposure.tsv").open("w") as f:
        columns = (("A", "A"), ("B", "A"), ("Burst", "Burst"), ("C-fresh", "C"), ("C-rep", "C"))
        print("iteration", *(name + "_tokens" for name, _ in columns), sep="\t", file=f)
        for i in range(args.steps):
            print(args.start + i + 1, *(int(rows[order][i]) for _, order in columns), sep="\t", file=f)

    need = extra * length + 1
    # C-fresh: documents never visible to A through the end of decay, nor equal in content to the
    # duration experiment's validation sets or to any other training document.
    excluded = []
    for name in ("target", "target_large"):
        held = read_index(args.duration_plan / name)
        excluded.append((held, np.arange(len(held[0]))))
    pool = unique_unseen(index, replay.fresh_docs(start + n, np.empty(0, dtype=np.int64)), excluded)
    if np.isin(np.load(args.duration_plan / "target_large_docs.npy"), pool).any():
        raise ValueError("held-out validation documents remain in the fresh pool")
    np.random.default_rng(args.seed).shuffle(pool)
    fresh = pack_documents(out / "extra.npy", index, pool, need, "fresh target documents for C-fresh")
    np.save(out / "extra_docs.npy", fresh)
    # C-rep: A's own target documents of this phase again, cycling when factor > 2.
    repeat = first_seen(replay, orders["A"][counts > 0])
    cycles = -(-need // int(lengths[repeat].sum()))
    pack_documents(out / "extra_rep.npy", index, np.tile(repeat, cycles), need, "repeated target documents")
    np.save(out / "repeat_docs.npy", repeat)

    (out / "manifest_pilot.json").write_text(json.dumps({"tokenizer": manifest["tokenizer"]}))
    report = dict(version=2, kind="anneal", target=args.target, root=str(args.root.resolve()), cache_hash=cache_hash,
                  train_iters=args.train_iters, seed=args.seed, gbs=g, length=length, start=args.start,
                  steps=args.steps, tail=0, window=args.window, factor=args.factor, arms=ARMS,
                  duration_plan=str(args.duration_plan.resolve()), duration_plan_id=dur["id"], stats=stats,
                  background_weight=(1 - args.factor * stats["A"]["token_share"]) / (1 - stats["A"]["token_share"]),
                  extra_target_blocks=extra, extra_fresh_docs=len(fresh), fresh_pool_tokens=int(lengths[pool].sum()),
                  repeat_docs=len(repeat), repeat_tokens=int(lengths[repeat].sum()), repeat_cycles=cycles,
                  treatment_target_tokens={"A": int(rows["A"].sum()), "C": int(rows["C"].sum())})
    write_plan(report, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("root", "raw-root", "cache", "out", "duration-plan"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--cache-hash")
    ap.add_argument("--target", choices=TARGETS, default="c11-code")
    for name, default in (("start", 22000), ("steps", 5500), ("window", 20), ("seed", 1234), ("gbs", 256),
                          ("length", 4096), ("train-iters", 55000)):
        ap.add_argument("--" + name, type=int, default=default)
    ap.add_argument("--factor", type=float, default=2)
    a = ap.parse_args()
    if (min(a.steps, a.gbs, a.length, a.window, a.start) < 1 or a.steps % a.window
            or a.start + a.steps > a.train_iters or not np.isfinite(a.factor) or a.factor <= 1):
        ap.error("invalid anneal dimensions, window or factor")
    if not a.manifest:
        files = [p for p in a.root.glob("manifest_*.json") if "files" in json.loads(p.read_text())]
        if len(files) != 1:
            ap.error(f"select one tokenizer piece manifest with --manifest: {files}")
        a.manifest = files[0]
    if a.out.exists():
        ap.error(f"{a.out} exists; reuse its plan or choose a new output directory")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        stage = Path(tmp) / "plan"
        stage.mkdir()
        prepare(a, stage)
        os.rename(stage, a.out)


if __name__ == "__main__":
    main()
