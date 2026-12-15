"""Change only the assignment of the frozen C-rep blocks to replacement slots."""

import csv
import hashlib
from bisect import bisect_right
from collections import Counter
from itertools import accumulate

import numpy as np

WINDOW = "C-rep-window"
HALF = "C-rep-half"
# The original experiments and their frozen metadata include only these two arms.
ARMS = (WINDOW, HALF)
GAPS = {f"C-rep-gap{gap}": gap for gap in (100, 500, 1000)}
SHIFTED_ARMS = (*ARMS, *GAPS)


def rotation_windows(plan, arm):
    """Keep full windows at both ends of decay. Put a partial window near the middle."""
    steps = plan["steps"]
    if arm == HALF:
        return [steps]
    width = plan["window"] if arm == WINDOW else 2 * GAPS[arm]
    count, remainder = divmod(steps, width)
    if count == 0 or (arm == WINDOW and remainder):
        raise ValueError(f"incompatible rotation window {width} for {steps} steps")
    windows = [width] * count
    if remainder:
        windows.insert(count // 2, remainder)
    return windows


def rotate(order, plan, arm):
    """Rotate negative block IDs left by floor(count / 2), locally or over the phase."""
    if arm not in SHIFTED_ARMS or plan["factor"] != 2 or plan["kind"] != "anneal":
        raise ValueError("repeat spacing requires a 2x anneal plan and a spacing arm")
    if order.shape != (plan["steps"] * plan["gbs"],):
        raise ValueError("unexpected C order size")
    shifted = order.copy()
    start = 0
    for steps in rotation_windows(plan, arm):
        stop = start + steps * plan["gbs"]
        row = shifted[start:stop]
        mask = row < 0
        row[mask] = np.roll(row[mask], -(int(mask.sum()) // 2))
        start = stop
    return shifted


def gap_stats(order, plan, original_counts, *, detailed=False):
    """Count repeated labels by distance to the original step, without materializing tokens."""
    ends = list(accumulate(original_counts))
    length = plan["length"]
    hist = Counter()
    # With at most one extra copy per original label position, an earlier copy
    # moves that position's first exposure from its natural step to the copy.
    if detailed:
        first = list(original_counts)
        if np.count_nonzero(order < 0) * length > ends[-1]:
            raise ValueError("first exposure requires at most one copy per original label")
    for slot in np.flatnonzero(order < 0):
        # PilotDataset reads labels from text[1:], with one lookahead token per block.
        offset = ((-1 - int(order[slot])) * length + 1) % ends[-1]
        dest = int(slot) // plan["gbs"]
        remaining = length
        while remaining:
            source = bisect_right(ends, offset)
            count = min(remaining, ends[source] - offset)
            hist[abs(dest - source)] += count
            if detailed and dest < source:
                first[dest] += count
                first[source] -= count
            offset = (offset + count) % ends[-1]
            remaining -= count
    total = sum(hist.values())

    def percentile(p):
        cumulative = 0
        for gap, n in sorted(hist.items()):
            cumulative += n
            if 100 * cumulative >= p * total:
                return gap

    stats = dict(labels=total, same_step=hist[0], median_steps=percentile(50), max_steps=max(hist),
                 order_sha256=hashlib.sha256(order.tobytes()).hexdigest())
    if detailed:
        # Record the cumulative number of distinct A positions at each validation
        # and at the midpoint. Repeated token values can occur at many positions.
        seen = list(accumulate(first))
        checkpoints = sorted({*range(500, len(seen), 500), (len(seen) + 1) // 2, len(seen)})
        stats.update(min_steps=min(hist), p05_steps=percentile(5), p95_steps=percentile(95),
                     mean_steps=sum(gap * n for gap, n in hist.items()) / total,
                     seen_labels={str(plan["start"] + i): seen[i - 1] for i in checkpoints})
    return stats


def audit(directory, plan, *, sweep=False):
    """Check the existing plan against the exposure log before allocating GPUs."""
    order = np.load(directory / "C.npy", mmap_mode="r")
    natural = np.load(directory / "A.npy", mmap_mode="r")
    extra = np.load(directory / "extra_rep.npy", mmap_mode="r")
    with (directory / "exposure.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    counts = [int(r["A_tokens"]) for r in rows]
    added = [int(r["C-rep_tokens"]) - n for r, n in zip(rows, counts)]
    blocks = plan["extra_target_blocks"]
    mask = order < 0
    if (blocks <= 0 or len(rows) != plan["steps"] or min(counts) < 0
            or sum(counts) != plan["repeat_tokens"] or sum(counts) <= 0
            or extra.shape != (blocks * plan["length"] + 1,)
            or not np.array_equal(order[mask], -1 - np.arange(blocks))
            or not np.array_equal(order[~mask], natural[~mask])
            or not np.array_equal(mask.reshape(-1, plan["gbs"]).sum(1) * plan["length"], added)):
        raise ValueError("frozen C-rep order, token buffer and exposures disagree")
    # Existing cohorts compare their metadata byte for byte on resubmission.
    stats = {"C-rep": gap_stats(order, plan, counts, detailed=sweep)}
    for arm in SHIFTED_ARMS if sweep else ARMS:
        shifted = rotate(order, plan, arm)
        if (not np.array_equal(shifted[~mask], order[~mask])
                or not np.array_equal(np.sort(shifted[mask]), order[mask][::-1])):
            raise ValueError(f"{arm} changed the replacement slots or block multiset")
        stats[arm] = gap_stats(shifted, plan, counts, detailed=sweep)
    return stats
