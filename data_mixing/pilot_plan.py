"""Plan paired R1 continuations on the original shuffled v1 train_merged stream."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from data_mixing import storage
from data_mixing.pool_tokenize import DTYPES, idx_parts
from ladder.polaris_archive import map_path

# These label documents. Every predicted token in a selected document, including EOS,
# belongs to the target. Use exactly the same predicate on disjoint validation documents.
TARGETS = {
    "c11-code": (11, r"(?im)(?:```(?:python|py|javascript|js|java|cpp|c\+\+)\b|^\s*def [A-Za-z_]\w*\s*\()"),
    "c01-qa": (1, r"(?is)\b(?:question|problem)\s*[:\d].*?\b(?:solution|answer)\s*:"),
    "c05-business": (5, None),
    "c06-research": (6, None),
}


def read_index(prefix):
    import struct

    path = str(prefix) + ".idx"
    with open(path, "rb") as f:
        magic, version, code, n, bounds = struct.unpack("<9sQBQQ", f.read(34))
    dtype = next((k for k, v in DTYPES.items() if v[0] == code), None)
    if (magic, version, bounds) != (b"MMIDIDX\0\0", 1, n + 1) or not dtype:
        raise ValueError(f"expected one sequence per document in {path}")
    lengths = np.memmap(path, dtype="<i4", mode="r", offset=34, shape=(n,))
    offsets = np.memmap(path, dtype="<i8", mode="r", offset=34 + n * 4, shape=(n,))
    tokens = np.memmap(str(prefix) + ".bin", mode="r", dtype=dtype)
    if offsets[-1] + lengths[-1] * tokens.itemsize != tokens.nbytes:
        raise ValueError(f"incomplete token file at {prefix}")
    return lengths, offsets, tokens


def document_labels(manifest, raw_root, split, cluster, pattern):
    """Recover merge_indexed.py's sorted piece order and tokenize_dataset.py's row filter."""
    import pyarrow.compute as pc

    raw_root = map_path(raw_root)
    source = Path(manifest["input_root"])
    pieces = []
    for record in manifest["files"]:
        rel = Path(record["input"]).relative_to(source)
        if rel.parts[0] == split and (split == "train" or rel.parts[1] == f"cluster_{cluster:02}"):
            pieces.append((record["prefix"], rel, record))
    if not pieces:
        raise ValueError(f"manifest has no {split} pieces")
    labels, clusters = [], []
    for _, rel, record in sorted(pieces, key=lambda x: x[0]):
        parquet = storage.parquet_file(storage.join(str(raw_root), rel.as_posix()))
        groups = record["row_groups"]
        rows = (parquet.metadata.num_rows if groups is None else
                sum(parquet.metadata.row_group(i).num_rows for i in groups))
        need_text = rows != record["docs"] or pattern is not None
        count = 0
        for batch in parquet.iter_batches(row_groups=groups, columns=["cluster_id", "text"] if need_text else ["cluster_id"]):
            if need_text:
                batch = batch.filter(pc.greater(pc.binary_length(batch.column(1)), 0))
            clusters.append(batch.column(0).to_numpy(zero_copy_only=False).astype(np.uint8))
            hits = pc.equal(batch.column(0), cluster)
            if pattern is not None:
                # Regex only the candidate cluster, even though parquet contains all topics.
                mask = hits.to_numpy(zero_copy_only=False).copy()
                mask[mask] = pc.match_substring_regex(pc.filter(batch.column(1), hits), pattern).to_numpy(
                    zero_copy_only=False)
            else:
                mask = hits.to_numpy(zero_copy_only=False)
            labels.append(mask)
            count += len(mask)
        if count != record["docs"]:
            raise ValueError(f"{rel}: {count} usable rows, tokenized piece has {record['docs']}")
    return np.concatenate(labels), np.concatenate(clusters)


def cached_indices(args):
    found = []
    for file in args.cache.glob("*-GPTDataset-train-description.txt"):
        d = json.loads(file.read_text())
        if (Path(map_path(d["dataset_path"])).resolve() == Path(map_path(args.root / "train_merged")).resolve()
                and d["num_samples"] == args.train_iters * args.gbs
                and d["sequence_length"] == args.length and d["random_seed"] == args.seed):
            if args.cache_hash is None or file.name.split("-")[0] == args.cache_hash:
                found.append(file)
    if len(found) != 1:
        raise ValueError(f"expected one parent train cache in {args.cache}, found {found}; "
                         "use --cache-hash to select the parent's cache")
    path = found[0]
    arrays = [np.load(path.with_name(path.name.replace("description.txt", name + ".npy")), mmap_mode="r")
              for name in ("document_index", "sample_index", "shuffle_index")]
    return path.name.split("-")[0], arrays


class Replay:
    def __init__(self, indices, lengths, targets):
        self.docs, self.samples, self.shuffle = indices
        self.lengths = lengths
        self.targets = targets
        self.target_prefix = np.empty(len(self.docs) + 1, dtype=np.int64)
        self.target_prefix[0] = 0
        np.cumsum(lengths[self.docs] * targets[self.docs], dtype=np.int64, out=self.target_prefix[1:])

    def counts(self, positions):
        packed = self.shuffle[positions]
        def boundary(i):
            doc, offset = self.samples[i].T
            # Labels are text[1:], so both cumulative endpoints move one token right.
            return self.target_prefix[doc] + (offset.astype(np.int64) + 1) * self.targets[self.docs[doc]]
        return boundary(packed + 1) - boundary(packed)

    def pieces(self, position):
        """Documents of one packed block and the number of labels each contributes."""
        i = self.shuffle[position]
        (lo, left), (hi, right) = self.samples[i:i + 2]
        docs = self.docs[lo:hi + 1]
        sizes = self.lengths[docs].copy()
        sizes[-1] = right + 1
        sizes[0] -= left + 1
        return docs, sizes

    def spans(self, position):
        docs, sizes = self.pieces(position)
        ends = np.cumsum(sizes)
        return [(int(b - n), int(b)) for b, n, hit in zip(ends, sizes, self.targets[docs]) if hit and n]

    def target_pieces(self, position):
        """(document, token offset, count) of every target label run in one block, in block order."""
        docs, sizes = self.pieces(position)
        # Labels are text[1:]: the first document's labels start one token after the block does.
        first = int(self.samples[self.shuffle[position]][1]) + 1
        return [(int(d), first if k == 0 else 0, int(n))
                for k, (d, n, hit) in enumerate(zip(docs, sizes, self.targets[docs])) if hit and n]

    def fresh_docs(self, consumed, tail):
        # Exclude even partially observed documents, including boundary/context tokens.
        delta = np.zeros(len(self.docs) + 1, dtype=np.int32)
        for offset in range(0, consumed, 100_000):
            ids = self.shuffle[offset:min(offset + 100_000, consumed)]
            np.add.at(delta, self.samples[ids, 0], 1)
            np.add.at(delta, self.samples[ids + 1, 0] + 1, -1)
        ids = self.shuffle[tail]
        np.add.at(delta, self.samples[ids, 0], 1)
        np.add.at(delta, self.samples[ids + 1, 0] + 1, -1)
        np.cumsum(delta, dtype=np.int32, out=delta)
        fresh = self.targets.copy()
        fresh[self.docs[delta[:-1] > 0]] = False
        return np.flatnonzero(fresh)


def spread(counts, gbs):
    """Balance target-label tokens across steps, retain the order of background blocks."""
    steps = len(counts) // gbs
    ids = np.arange(len(counts))
    hits = ids[counts > 0]
    if not len(hits):
        return ids
    occupied = min(steps, len(hits))
    active = ((np.arange(occupied) + 0.5) * steps / occupied).astype(int)
    # Partition the original target stream at equal cumulative-token quantiles.
    # The bounds reserve at least one block per active step and respect the GBS.
    prefix = np.r_[0, np.cumsum(counts[hits])]
    order = np.full(len(ids), -1)
    used = 0
    for k, step in enumerate(active, start=1):
        remaining = occupied - k
        low = max(used + 1, len(hits) - remaining * gbs)
        high = min(used + gbs, len(hits) - remaining)
        quota = prefix[-1] * k / occupied
        right = int(np.clip(np.searchsorted(prefix, quota), low, high))
        stop = right - 1 if right > low and quota - prefix[right - 1] < prefix[right] - quota else right
        count = stop - used
        slots = ((np.arange(count) + 0.5) * gbs / count).astype(int)
        order[step * gbs + slots] = hits[used:stop]
        used = stop
    order[order < 0] = ids[counts == 0]
    old = counts.reshape(-1, gbs).sum(1)
    new = counts[order].reshape(-1, gbs).sum(1)
    if np.array_equal(old, new) or new.var() > old.var() + 1e-8:
        return ids
    return order


def step_stats(counts, gbs, length):
    totals = counts.reshape(-1, gbs).sum(1)
    hits = np.flatnonzero(totals)
    gaps = np.diff(hits) - 1
    nz = totals[hits]
    return dict(token_share=float(totals.sum() / (len(counts) * length)),
                hit_steps=len(hits), steps=len(totals), std_tokens=float(totals.std()),
                gap_p95=float(np.percentile(gaps, 95)) if len(gaps) else None,
                hit_tokens_p50=float(np.median(nz)) if len(nz) else None,
                hit_tokens_p95=float(np.percentile(nz, 95)) if len(nz) else None)


def plan_orders(replay, args, base=None):
    """Arm orders over the phase. base: A's order of the phase's natural blocks (default: natural).

    counts, the window arithmetic and the C replacements follow base's slots."""
    g, length = args.gbs, args.length
    start, n, window = args.start * g, args.steps * g, args.window * g
    ids = np.arange(start, start + n) if base is None else np.asarray(base, dtype=np.int64)
    if not np.array_equal(np.sort(ids), np.arange(start, start + n)):
        raise ValueError("the base order must permute the phase's natural blocks")
    counts = replay.counts(ids)
    total = int(counts.sum())
    p = total / (n * length)
    if not 0 < p < 1 / args.factor:
        raise ValueError(f"cannot increase target share {p:.6g} by {args.factor}x")
    duration = bool(getattr(args, "short_steps", 0))
    orders = {arm: ids.copy() for arm in ("AC" if duration else "AEC")}
    c_counts = counts.copy()
    rng = np.random.default_rng(args.seed)
    num_extra, cumulative = 0, 0
    for lo in range(0, n, window):
        sl = slice(lo, lo + window)
        mass = counts[sl]
        if "E" in orders:
            permutation = spread(mass, g)
            if not np.array_equal(np.sort(permutation), np.arange(len(mass))):
                raise ValueError("E would change the sample multiset within a window")
            orders["E"][sl] = ids[sl][permutation]
        cumulative += int(mass.sum())
        want = round((args.factor - 1) * cumulative / length)
        k = want - num_extra
        available = np.flatnonzero(mass == 0)
        if k > len(available):
            raise ValueError("too few target-free blocks to replace in C; reduce --factor")
        replace = lo + np.sort(rng.choice(available, k, replace=False))
        orders["C"][replace] = -1 - np.arange(num_extra, want)
        c_counts[replace] = length
        num_extra = want
    if not num_extra:
        raise ValueError("branch too short for one extra target block in C")
    # Duration runs keep the natural suffix. The short pilot selects target-free blocks.
    tail = []
    left = args.tail * g
    pos = start + n
    while left and pos < len(replay.shuffle):
        block = np.arange(pos, min(pos + max(left, 4096), len(replay.shuffle)))
        selected = block[:left] if duration else block[replay.counts(block) == 0][:left]
        tail.extend(selected)
        left -= len(selected)
        pos = int(block[-1]) + 1
    if left:
        raise ValueError("not enough background for common suffix")
    stats = {"A": step_stats(counts, g, length), "C": step_stats(c_counts, g, length)}
    if "E" in orders:
        stats["E"] = step_stats(counts[orders["E"] - start], g, length)
    for k, arr in orders.items():
        orders[k] = np.concatenate([arr, np.asarray(tail, dtype=np.int64)])
    return orders, counts, num_extra, stats


def write_documents(prefix, index, docs):
    lengths, offsets, tokens = index
    with prefix.with_suffix(".bin").open("wb") as f:
        for doc in docs:
            start = int(offsets[doc]) // tokens.itemsize
            f.write(tokens[start:start + int(lengths[doc])])
    with prefix.with_suffix(".idx").open("wb") as f:
        f.writelines(idx_parts(lengths[docs], tokens.dtype.name))


def unique_unseen(index, fresh, excluded=()):
    """Keep fresh documents whose token sequence occurs nowhere else in the corpus.

    excluded lists (index, documents) pairs, such as validation sets, whose content is also removed.
    """
    lengths, offsets, tokens = index

    def fingerprint(idx, doc):
        sizes, starts, ids = idx
        start = int(starts[doc]) // ids.itemsize
        return hashlib.sha256(ids[start:start + int(sizes[doc])]).digest()

    # Reject duplicate token sequences, including copies with another cluster/row ID.
    # Length and middle token are a cheap prefilter; only SHA-256 decides identity.
    def signatures(docs):
        mid = offsets[docs] // tokens.itemsize + lengths[docs] // 2
        return (lengths[docs].astype(np.int64) << 32) | tokens[mid].astype(np.int64)

    keys = np.unique(signatures(fresh))
    candidates = {fingerprint(index, doc): int(doc) for doc in fresh}
    for other, docs in excluded:
        for doc in docs:
            candidates.pop(fingerprint(other, doc), None)
    for lo in range(0, len(lengths), 100_000):
        chunk = np.arange(lo, min(lo + 100_000, len(lengths)))
        for doc in chunk[np.isin(signatures(chunk), keys)]:
            digest = fingerprint(index, doc)
            if digest in candidates and candidates[digest] != doc:
                del candidates[digest]
    return np.array(sorted(candidates.values()), dtype=np.int64)


def holdout_pool(index, fresh, excluded, args, out):
    """Reserve independent target validation (out/target_large) before drawing extra documents from the rest.

    The unique unseen documents are shuffled with --seed; the held-out set takes the first --holdout-docs
    documents, or more until --holdout-tokens. Returns the remaining documents, still shuffled.
    """
    lengths = index[0]
    docs = unique_unseen(index, fresh, excluded)
    np.random.default_rng(args.seed).shuffle(docs)
    cumulative = np.cumsum(lengths[docs], dtype=np.int64)
    n = max(args.holdout_docs, int(cumulative.searchsorted(args.holdout_tokens)) + 1)
    if n > len(docs):
        raise ValueError(f"insufficient unique unseen target documents for validation: {len(docs)} docs, "
                         f"{int(lengths[docs].sum())} tokens")
    holdout = docs[:n]
    write_documents(out / "target_large", index, holdout)
    np.save(out / "target_large_docs.npy", holdout)
    return docs[n:], dict(unique_fresh_docs=len(docs), unique_fresh_tokens=int(cumulative[-1]),
                          large_validation_docs=n, large_validation_tokens=int(cumulative[n - 1]),
                          available_extra_tokens=int(lengths[docs[n:]].sum()))


def duration_pool(index, fresh, old_index, old_docs, args, out):
    """Reserve independent code validation before drawing the long arm's extra documents."""
    docs, stats = holdout_pool(index, fresh, [(old_index, old_docs)], args, out)
    return docs, dict(short_steps=args.short_steps, suffix="natural", **stats)


def write_target(manifest, args, out):
    """The target's documents among the v1 validation documents of its cluster, written as out/target."""
    cluster, pattern = TARGETS[args.target]
    index = read_index(args.root / "val" / f"cluster_{cluster:02}" / "val")
    mask, _ = document_labels(manifest, args.raw_root, "val", cluster, pattern)
    if len(mask) != len(index[0]) or index[0][mask].sum() < args.length + 1:
        raise ValueError("target validation has fewer than one full context or rows do not match")
    docs = np.flatnonzero(mask)
    write_documents(out / "target", index, docs)
    return index, docs


def load_train(args):
    """Label every merged training document and open the parent's sampler cache."""
    manifest = json.loads(args.manifest.read_text())
    cluster, pattern = TARGETS[args.target]
    index = read_index(args.root / "train_merged")
    lengths = index[0]
    labels, clusters = document_labels(manifest, args.raw_root, "train", cluster, pattern)
    train_pieces = [r for r in manifest["files"]
                    if Path(r["input"]).relative_to(manifest["input_root"]).parts[0] == "train"]
    offset = 0
    for record in sorted(train_pieces, key=lambda r: r["prefix"]):
        next_offset = offset + record["docs"]
        if int(lengths[offset:next_offset].sum()) != record["tokens"]:
            raise ValueError(f"merged document boundaries do not match piece {record['prefix']}")
        offset = next_offset
    if len(labels) != len(lengths):
        raise ValueError("training labels do not cover the merged prefix exactly")
    cache_hash, indices = cached_indices(args)
    return manifest, index, labels, clusters, cache_hash, indices


def pack_documents(path, index, docs, need, what):
    """Concatenate whole documents into a need-token buffer; return the documents used."""
    lengths, offsets, tokens = index
    available = int(lengths[docs].sum())
    if available < need:
        raise ValueError(f"insufficient {what}: need {need} tokens, have {available} across {len(docs)} documents")
    cutoff = int(np.searchsorted(np.cumsum(lengths[docs], dtype=np.int64), need)) + 1
    docs = docs[:cutoff]
    buffer = np.lib.format.open_memmap(path, mode="w+", dtype=tokens.dtype, shape=(need,))
    cursor = 0
    for doc in docs:
        offset = int(offsets[doc] // tokens.itemsize)
        size = min(need - cursor, int(lengths[doc]))
        buffer[cursor:cursor + size] = tokens[offset:offset + size]
        cursor += size
    buffer.flush()
    return docs


def write_spans(out, replay, start, counts):
    """Target label spans of every treatment block, indexed by its position in A's natural order."""
    pointers = np.zeros(len(counts) + 1, dtype=np.int64)
    spans = []
    for i in np.flatnonzero(counts):
        parts = replay.spans(start + i)
        if sum(b - a for a, b in parts) != counts[i]:
            raise ValueError("target label spans disagree with replay")
        spans.extend(parts)
        pointers[i + 1] = len(parts)
    np.save(out / "pointers.npy", np.cumsum(pointers))
    np.save(out / "spans.npy", np.asarray(spans, dtype=np.int32).reshape(-1, 2))


def plan_id(report, out):
    # Content identity also namespaces checkpoints across separately prepared plans.
    digest = hashlib.sha256(json.dumps(report, sort_keys=True).encode())
    for path in sorted(out.glob("*")):
        if path.name == "plan.json":
            continue
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def write_plan(report, out):
    report["id"] = plan_id(report, out)
    (out / "plan.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def prepare(args, out):
    manifest, (lengths, offsets, tokens), labels, clusters, cache_hash, indices = load_train(args)
    cluster = TARGETS[args.target][0]
    replay = Replay(indices, lengths, labels)
    orders, counts, extra, stats = plan_orders(replay, args)
    start = args.start * args.gbs
    short = getattr(args, "short_steps", 0)
    tail_counts = replay.counts(orders["A"][len(counts):]).reshape(-1, args.gbs).sum(1)
    with (out / "exposure.tsv").open("w") as f:
        arms = ("A", "C-short", "C-long") if short else ("A", "E", "B", "C")
        print("iteration", "phase", *(a + "_tokens" for a in arms), sep="\t", file=f)
        rows = {}
        for arm, order in orders.items():
            sources = order[:len(counts)]
            mass = np.full(len(sources), args.length)
            base = sources >= 0
            mass[base] = counts[sources[base] - start]
            rows[arm] = mass.reshape(-1, args.gbs).sum(1)
        for i in range(args.steps + args.tail):
            phase = "treatment" if i < args.steps else ("natural" if short else "background")
            sources = ("A", "C" if i >= args.steps - short else "A", "C") if short else ("A", "E", "A", "C")
            values = [int(rows[a][i] if i < args.steps else tail_counts[i - args.steps]) for a in sources]
            print(args.start + i + 1, phase, *values, sep="\t", file=f)
    for arm, order in orders.items():
        np.save(out / f"{arm}.npy", order)
    n = len(counts)
    if not short:  # Both B and D look up spans by original source block.
        write_spans(out, replay, start, counts)

    old_index, old_docs = write_target(manifest, args, out)

    # C draws fresh, uniformly shuffled target documents, packs through EOS, and uses
    # the same one-token lookahead as GPTDataset. Negative sample IDs index this buffer.
    docs = replay.fresh_docs(start + n, orders["A"][n:])
    duration_stats = {}
    if short:
        docs, duration_stats = duration_pool((lengths, offsets, tokens), docs, old_index, old_docs, args, out)
        early = args.steps - short
        duration_stats["treatment_target_tokens"] = {
            "A": int(rows["A"].sum()),
            "C-short": int(rows["A"][:early].sum() + rows["C"][early:].sum()),
            "C-long": int(rows["C"].sum()),
        }
        duration_stats["shared_suffix_target_tokens"] = int(tail_counts.sum())
    else:
        np.random.default_rng(args.seed).shuffle(docs)
    docs = pack_documents(out / "extra.npy", (lengths, offsets, tokens), docs, extra * args.length + 1,
                          "fresh target documents for C after exclusions")
    np.save(out / "extra_docs.npy", docs)

    # Audit collateral changes as well: E moves whole mixed blocks, and C replaces
    # only target-free blocks. Group totals should pair exactly for A/E at window ends.
    groups = json.loads((Path(__file__).parent / "configs/climbmix_groups_v1.json").read_text())["groups"]
    if not np.isin(clusters, [i for group in groups for i in group["clusters"]]).all():
        raise ValueError("training rows contain an unknown cluster ID")
    with (out / "group_exposure.tsv").open("w") as f:
        group_arms = ("A", "C-short", "C-long") if short else tuple(orders)
        print("group", "iteration", *(a + "_tokens" for a in group_arms), sep="\t", file=f)
        for group in groups:
            by_group = Replay(indices, lengths, np.isin(clusters, group["clusters"]))
            masses = {}
            for arm, order in orders.items():
                valid = order >= 0
                mass = np.full(len(order), args.length if cluster in group["clusters"] else 0)
                mass[valid] = by_group.counts(order[valid])
                masses[arm] = mass.reshape(-1, args.gbs).sum(1)
            if short:
                masses["C-long"] = masses.pop("C")
                masses["C-short"] = np.concatenate((masses["A"][:early], masses["C-long"][early:]))
            for i, values in enumerate(zip(*(masses[a] for a in group_arms))):
                print(group["slug"], args.start + i + 1, *values, sep="\t", file=f)

    (out / "manifest_pilot.json").write_text(json.dumps({"tokenizer": manifest["tokenizer"]}))
    report = dict(version=1, target=args.target, root=str(args.root.resolve()), cache_hash=cache_hash,
                  train_iters=args.train_iters, seed=args.seed, gbs=args.gbs, length=args.length, start=args.start, steps=args.steps,
                  tail=args.tail, window=args.window, factor=args.factor, stats=stats,
                  background_weight=(1 - args.factor * stats["A"]["token_share"]) / (1 - stats["A"]["token_share"]),
                  validation_docs=len(old_docs), validation_tokens=int(old_index[0][old_docs].sum()),
                  extra_fresh_docs=len(docs), extra_target_blocks=extra, repeated_extra_docs=0, **duration_stats)
    write_plan(report, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", required=True, help="local directory or s3:// prefix")
    for name in ("root", "cache", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--cache-hash")
    ap.add_argument("--target", choices=TARGETS, default="c11-code")
    ap.add_argument("--short-steps", type=int, default=0,
                    help="paired duration experiment: last N treatment steps shared by C-short and C-long, natural suffix")
    ap.add_argument("--holdout-docs", type=int, default=1000)
    ap.add_argument("--holdout-tokens", type=int, default=1_000_000)
    for name, default in (("start", 5600), ("steps", 960), ("window", 32), ("tail", 160),
                          ("seed", 1234), ("gbs", 256), ("length", 4096), ("train-iters", 35000)):
        ap.add_argument("--" + name, type=int, default=default)
    ap.add_argument("--factor", type=float, default=2)
    a = ap.parse_args()
    if (min(a.steps, a.gbs, a.length, a.window, a.train_iters) < 1 or a.start < 1 or a.tail < 0
            or a.steps % a.window or a.start + a.steps + a.tail > a.train_iters
            or not 0 <= a.short_steps < a.steps or a.short_steps % a.window
            or min(a.holdout_docs, a.holdout_tokens) < 1
            or not np.isfinite(a.factor) or a.factor <= 1):
        ap.error("invalid branch dimensions, window or factor")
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
