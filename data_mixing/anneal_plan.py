"""Plan decay-phase (anneal) arms on the natural suffix of a frozen duration experiment.

Every arm forks from the duration experiment's A checkpoint at the decay start and trains
through the end of the decay, so each effect is measured on the final model. The duration plan
fixes the stream (sampler cache, natural order); the target may differ from its own:

  A        the natural order again: a rerun of the duration A, which sets the noise floor
  B        the natural order, with target label tokens weighted by --factor
  Burst    the natural blocks; in each window, every target-bearing block moves into the
           middle step(s), keeping the relative order of target and background blocks
  C-fresh  replaces target-free blocks with unseen target documents (target share x factor)
  C-rep    the same positions as C-fresh, filled with the target label tokens A itself trains
           on in this phase, in A's order: the same unique tokens as A and B, each seen about
           factor times, the repeat within about one window of the original

Validation of the target (excluded from C-fresh together with its content duplicates):
  - the duration plan's target and target_large when it has the same target;
  - otherwise this plan's own: target from the v1 validation documents of the target's cluster
    (as pilot_plan.py), target_large reserved from the unique unseen target documents
    (--holdout-docs/--holdout-tokens) before C-fresh draws from the rest.
plan.json's group_tokens gives every topic group's training tokens in the phase for the A and C
orders (A, B and Burst train on the same blocks; C-fresh and C-rep on the same positions).

--order-seed K (default 0: the natural order) permutes the phase's natural blocks with seed K and uses that as A's
order: every arm then follows A's new order (B the same blocks, C's replacements and C-rep's repeats in that order),
a second data order of the same phase. The fresh pool and the validation sets do not depend on it.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data_mixing.pilot_plan import (TARGETS, Replay, holdout_pool, load_train, pack_documents, plan_orders,
                                    read_index, step_stats, unique_unseen, write_plan, write_spans, write_target)
from ladder.polaris_archive import map_path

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


def repeat_buffer(path, index, replay, positions, counts, need):
    """Concatenate the target label tokens of these blocks in order, cycling until need tokens.

    GPTDataset shuffles fixed-length samples, so a long document's other pieces fall elsewhere
    in the run. Only the pieces trained on in these blocks are repeated, not whole documents.
    """
    _, offsets, tokens = index
    pieces = []
    for position, count in zip(positions, counts):
        found = replay.target_pieces(position)
        if sum(n for _, _, n in found) != count:
            raise ValueError("target pieces disagree with replay")
        pieces.extend(found)
    pieces = np.asarray(pieces, dtype=np.int64).reshape(-1, 3)
    total = int(pieces[:, 2].sum())
    cycles = -(-need // total)
    buffer = np.lib.format.open_memmap(path, mode="w+", dtype=tokens.dtype, shape=(need,))
    cursor = 0
    for doc, offset, n in np.tile(pieces, (cycles, 1)):
        size = min(n, need - cursor)
        start = int(offsets[doc]) // tokens.itemsize + int(offset)
        buffer[cursor:cursor + size] = tokens[start:start + size]
        cursor += size
        if cursor == need:
            break
    buffer.flush()
    return pieces, total, cycles


def group_tokens(indices, lengths, clusters, orders, length, target_cluster):
    """Training tokens of every topic group over the phase, per order. An extra block is all target."""
    groups = json.loads((Path(__file__).parent / "configs/climbmix_groups_v1.json").read_text())["groups"]
    if not np.isin(clusters, [i for group in groups for i in group["clusters"]]).all():
        raise ValueError("training rows contain an unknown cluster ID")
    totals = {name: {} for name in orders}
    for group in groups:
        replay = Replay(indices, lengths, np.isin(clusters, group["clusters"]))
        for name, order in orders.items():
            base = order >= 0
            extra = int((~base).sum()) * length if target_cluster in group["clusters"] else 0
            totals[name][group["slug"]] = int(replay.counts(order[base]).sum()) + extra
    return totals


def prepare(args, out):
    manifest, index, labels, clusters, cache_hash, indices = load_train(args)
    lengths = index[0]
    replay = Replay(indices, lengths, labels)
    g, length = args.gbs, args.length
    dur = json.loads((args.duration_plan / "plan.json").read_text())
    if ((dur["cache_hash"], dur["gbs"], dur["length"], dur["seed"], dur["train_iters"])
            != (cache_hash, g, length, args.seed, args.train_iters)
            or dur.get("suffix") != "natural" or dur["start"] + dur["steps"] != args.start or dur["tail"] != args.steps):
        raise ValueError(f"the anneal phase must be the natural suffix of {args.duration_plan}")
    shared = dur["target"] == args.target
    start, n = args.start * g, args.steps * g
    natural = np.load(args.duration_plan / "A.npy", mmap_mode="r")[(args.start - dur["start"]) * g:]
    if not np.array_equal(natural, np.arange(start, start + n)):
        raise ValueError("the anneal stream differs from the duration experiment's A")
    # --order-seed: A trains on the same blocks in another order, a second data order for every arm.
    base = np.random.default_rng(args.order_seed).permutation(natural) if args.order_seed else None
    orders, slots, extra, stats = plan_orders(replay, SimpleNamespace(**{**vars(args), "tail": 0, "short_steps": 0}),
                                              base)
    del orders["E"], stats["E"]
    # slots: target labels per slot of A's order; counts: per natural position.
    counts = np.empty_like(slots)
    counts[orders["A"] - start] = slots
    window = args.window * g
    orders["Burst"] = orders["A"].copy()
    for lo in range(0, n, window):
        moved = burst(slots[lo:lo + window], g)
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
    # target's validation sets or to any other training document.
    unseen = replay.fresh_docs(start + n, np.empty(0, dtype=np.int64))
    if shared:
        excluded = []
        for name in ("target", "target_large"):
            held = read_index(args.duration_plan / name)
            excluded.append((held, np.arange(len(held[0]))))
        pool = unique_unseen(index, unseen, excluded)
        if np.isin(np.load(args.duration_plan / "target_large_docs.npy"), pool).any():
            raise ValueError("held-out validation documents remain in the fresh pool")
        np.random.default_rng(args.seed).shuffle(pool)
        validation = dict(validation_sets="duration")
    else:
        held, held_docs = write_target(manifest, args, out)
        pool, validation = holdout_pool(index, unseen, [(held, held_docs)], args, out)
        validation.update(validation_sets="plan", validation_docs=len(held_docs),
                          validation_tokens=int(held[0][held_docs].sum()))
    fresh = pack_documents(out / "extra.npy", index, pool, need, "fresh target documents for C-fresh")
    np.save(out / "extra_docs.npy", fresh)
    # C-rep: A's own target tokens of this phase again, in A's order, cycling when factor > 2.
    hit = slots > 0
    pieces, repeat_tokens, cycles = repeat_buffer(out / "extra_rep.npy", index, replay, orders["A"][hit],
                                                  slots[hit], need)
    np.save(out / "repeat_pieces.npy", pieces)

    (out / "manifest_pilot.json").write_text(json.dumps({"tokenizer": manifest["tokenizer"]}))
    report = dict(version=2, kind="anneal", target=args.target, root=str(args.root.resolve()), cache_hash=cache_hash,
                  train_iters=args.train_iters, seed=args.seed, gbs=g, length=length, start=args.start,
                  steps=args.steps, tail=0, window=args.window, factor=args.factor, arms=ARMS,
                  duration_plan=str(args.duration_plan.resolve()), duration_plan_id=dur["id"], stats=stats,
                  background_weight=(1 - args.factor * stats["A"]["token_share"]) / (1 - stats["A"]["token_share"]),
                  extra_target_blocks=extra, extra_fresh_docs=len(fresh), fresh_pool_tokens=int(lengths[pool].sum()),
                  repeat_pieces=len(pieces), repeat_docs=len(np.unique(pieces[:, 0])),
                  repeat_tokens=repeat_tokens, repeat_cycles=cycles,
                  treatment_target_tokens={"A": int(rows["A"].sum()), "C": int(rows["C"].sum())},
                  group_tokens=group_tokens(indices, lengths, clusters, {k: orders[k] for k in ("A", "C")},
                                            length, TARGETS[args.target][0]),
                  **validation)
    if args.order_seed:
        report["order_seed"] = args.order_seed
    write_plan(report, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", required=True, help="local directory or s3:// prefix")
    for name in ("root", "cache", "out", "duration-plan"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--cache-hash")
    ap.add_argument("--target", choices=TARGETS, default="c11-code")
    for name, default in (("start", 22000), ("steps", 5500), ("window", 20), ("seed", 1234), ("gbs", 256),
                          ("length", 4096), ("train-iters", 55000)):
        ap.add_argument("--" + name, type=int, default=default)
    ap.add_argument("--factor", type=float, default=2)
    ap.add_argument("--order-seed", type=int, default=0, help="permute the phase's blocks for A's order (0: natural)")
    ap.add_argument("--holdout-docs", type=int, default=1000, help="own target_large: at least these documents")
    ap.add_argument("--holdout-tokens", type=int, default=1_000_000, help="own target_large: at least these tokens")
    a = ap.parse_args()
    if (min(a.steps, a.gbs, a.length, a.window, a.start, a.holdout_docs, a.holdout_tokens) < 1 or a.steps % a.window
            or a.start + a.steps > a.train_iters or not np.isfinite(a.factor) or a.factor <= 1 or a.order_seed < 0):
        ap.error("invalid anneal dimensions, window or factor")
    a.root = Path(map_path(a.root))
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
