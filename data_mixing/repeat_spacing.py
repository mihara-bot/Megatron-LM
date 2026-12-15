"""Change only the assignment of the frozen C-rep blocks to replacement slots."""

import csv
import hashlib
from bisect import bisect_right
from collections import Counter
from itertools import accumulate

import numpy as np

WINDOW = "C-rep-window"
HALF = "C-rep-half"
ARMS = (WINDOW, HALF)


def rotate(order, plan, arm):
    """Rotate negative block IDs left by floor(count / 2), locally or over the phase."""
    if arm not in ARMS or plan["factor"] != 2 or plan["kind"] != "anneal":
        raise ValueError("repeat spacing requires a 2x anneal plan and a spacing arm")
    if order.shape != (plan["steps"] * plan["gbs"],):
        raise ValueError("unexpected C order size")
    shifted = order.copy()
    steps = plan["window"] if arm == WINDOW else plan["steps"]
    for row in shifted.reshape(-1, steps * plan["gbs"]):
        mask = row < 0
        row[mask] = np.roll(row[mask], -(int(mask.sum()) // 2))
    return shifted


def gap_stats(order, plan, original_counts):
    """Count repeated labels by distance to the original step, without materializing tokens."""
    ends = list(accumulate(original_counts))
    length = plan["length"]
    hist = Counter()
    for slot in np.flatnonzero(order < 0):
        # PilotDataset reads labels from text[1:], with one lookahead token per block.
        offset = ((-1 - int(order[slot])) * length + 1) % ends[-1]
        remaining = length
        while remaining:
            source = bisect_right(ends, offset)
            count = min(remaining, ends[source] - offset)
            hist[abs(int(slot) // plan["gbs"] - source)] += count
            offset = (offset + count) % ends[-1]
            remaining -= count
    total = sum(hist.values())
    cumulative = 0
    for median, n in sorted(hist.items()):
        cumulative += n
        if 2 * cumulative >= total:
            break
    return dict(labels=total, same_step=hist[0], median_steps=median, max_steps=max(hist),
                order_sha256=hashlib.sha256(order.tobytes()).hexdigest())


def audit(directory, plan):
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
    stats = {"C-rep": gap_stats(order, plan, counts)}
    for arm in ARMS:
        shifted = rotate(order, plan, arm)
        if (not np.array_equal(shifted[~mask], order[~mask])
                or not np.array_equal(np.sort(shifted[mask]), order[mask][::-1])):
            raise ValueError(f"{arm} changed the replacement slots or block multiset")
        stats[arm] = gap_stats(shifted, plan, counts)
    return stats
