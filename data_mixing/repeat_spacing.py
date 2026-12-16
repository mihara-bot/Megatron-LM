"""Schedule target blocks in the fixed replacement slots of an annealing plan."""

import csv
import hashlib
from collections import Counter
from itertools import accumulate

import numpy as np

WINDOW = "C-rep-window"
HALF = "C-rep-half"
# The original experiments and their frozen metadata include only these two arms.
ARMS = (WINDOW, HALF)
GAPS = {f"C-rep-gap{gap}": gap for gap in (100, 500, 1000)}
LATE = "C-rep-late"
DOSE = "C-rep-sixth"
DOSE_PLAN = "r2_c06_anneal_v1"
SWEEP_ARMS = (*ARMS, *GAPS)
SHIFTED_ARMS = (*SWEEP_ARMS, LATE, DOSE)


def supported(plan, arm):
    if plan.get("kind") != "anneal" or arm not in SHIFTED_ARMS:
        return False
    if arm == DOSE:
        return (plan.get("target") == "c06-research" and not plan.get("order_seed")
                and plan.get("factor") in (1.5, 2, 3))
    return plan.get("factor") == 2 and (arm != LATE or plan.get("target") == "c06-research")


def dose_ids(plan):
    """Use the same complete 2x blocks across doses, spaced by roughly one sixth of decay."""
    slots = plan["extra_target_blocks"]
    factor = plan["factor"]
    blocks = int(slots / (factor - 1))
    if not blocks or blocks % 6 or blocks * (factor - 1) != slots:
        raise ValueError("dose experiment needs six equal groups of full repeat blocks")
    sixth = blocks // 6
    ids = -1 - np.arange(blocks)
    if factor == 3:
        # In each half-phase, copy each third into both other thirds. In time
        # order the original and its two copies are one sixth of decay apart.
        halves = ids.reshape(2, -1)
        return np.stack([np.roll(halves, s, axis=1) for s in (sixth, -sixth)], axis=-1).ravel()
    # Swap adjacent sixths. Subsample across the whole stream for 1.5x.
    swapped = np.roll(ids.reshape(3, -1), sixth, axis=1).ravel()
    return swapped[swapped % 2 == 0] if factor == 1.5 else swapped


def rotation_windows(plan, arm):
    """Keep full windows at both ends of decay. Put a partial window near the middle."""
    steps = plan["steps"]
    if arm in (HALF, LATE):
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
    """Assign negative IDs deterministically, leaving the frozen plan untouched."""
    if not supported(plan, arm):
        raise ValueError(f"unsupported spacing arm {arm} for this anneal plan")
    if order.shape != (plan["steps"] * plan["gbs"],):
        raise ValueError("unexpected C order size")
    shifted = order.copy()
    if arm == DOSE:
        shifted[order < 0] = dose_ids(plan)
        return shifted
    start = 0
    for steps in rotation_windows(plan, arm):
        stop = start + steps * plan["gbs"]
        row = shifted[start:stop]
        mask = row < 0
        count = int(mask.sum())
        shift = count // 2
        if arm == HALF and plan.get("target") == "c01-qa" and count * plan["length"] > plan["repeat_tokens"]:
            # Block rounding cycles the QA buffer. Put its last and first
            # blocks on opposite sides of the nearest optimizer step boundary.
            dest = np.flatnonzero(mask) // plan["gbs"]
            cuts = np.flatnonzero(np.diff(dest)) + 1
            if not len(cuts):
                raise ValueError("no step boundary for the wrapped repeat buffer")
            shift = count - int(cuts[np.argmin(abs(cuts - (count - shift)))])
        row[mask] = np.roll(row[mask], -shift)
        start = stop
    if arm == LATE:
        slots = np.flatnonzero(shifted < 0)
        late = slots[len(slots) // 2:]
        shifted[late] = np.roll(shifted[late], -(len(late) // 2))
    return shifted


def exposure_intervals(order, plan, counts):
    """Yield (label count, sorted steps) for consecutive spans of the original target stream.

    Each original position has one natural exposure and zero or more copies. Split
    at block boundaries, including a copy wrapping around the repeat buffer.
    """
    length = plan["length"]
    size = sum(counts)
    events = []

    def add(lo, hi, step):
        if lo < hi:
            events.append((lo, step, 1))
            events.append((hi, step, -1))

    start = 0
    for step, n in enumerate(counts):
        add(start, start + n, step)
        start += n
    for slot in np.flatnonzero(order < 0):
        # PilotDataset reads labels from text[1:], including one lookahead token.
        offset = ((-1 - int(order[slot])) * length + 1) % size
        remaining = length
        while remaining:
            count = min(remaining, size - offset)
            add(offset, offset + count, int(slot) // plan["gbs"])
            offset = 0
            remaining -= count
    active = Counter()
    cursor = 0
    for offset, step, delta in sorted(events):
        if offset > cursor:
            yield offset - cursor, sorted(active.elements())
            cursor = offset
        active[step] += delta
        if not active[step]:
            del active[step]


def gap_stats(order, plan, original_counts, *, detailed=False, multiple=False):
    """Count gaps between consecutive appearances, including the middle exposure at 3x."""
    first = [0] * len(original_counts)
    hist = Counter()
    for count, steps in exposure_intervals(order, plan, original_counts):
        if detailed and not multiple and len(steps) > 2:
            raise ValueError("expected at most one copy per original label")
        first[steps[0]] += count
        for a, b in zip(steps, steps[1:]):
            hist[b - a] += count
    total = sum(hist.values())
    if total != np.count_nonzero(order < 0) * plan["length"] or sum(first) != sum(original_counts):
        raise ValueError("reconstructed label counts differ from the training stream")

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


def check_late(half, late, plan, counts):
    """Certify first exposure for every moved label, including each block's last label."""
    slots = np.flatnonzero(half < 0)
    split = len(slots) // 2
    moved = slots[split:]
    ends = np.cumsum(counts)
    if (len(slots) % 2 or np.array_equal(half, late)
            or not np.array_equal(half[slots[:split]], late[slots[:split]])):
        raise ValueError("late rotation must change only the second half of the extra blocks")
    for order in (half, late):
        last = -order[moved] * plan["length"]
        if (last.max() >= ends[-1]
                or np.any(np.searchsorted(ends, last, side="right") >= moved // plan["gbs"])):
            raise ValueError("moved block is not strictly after every natural label")


def audit(directory, plan, *, sweep=False, arms=None):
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
    detailed = sweep or arms is not None
    if arms is None:
        arms = SWEEP_ARMS if sweep else ARMS
    if LATE in arms and HALF not in arms:
        arms = (HALF, *arms)

    def measure(sequence):
        multiple = plan["factor"] == 3 or plan.get("target") == "c01-qa"
        return gap_stats(sequence, plan, counts, detailed=detailed, multiple=multiple)

    stats = {"C-rep": measure(order)}
    for arm in arms:
        shifted = rotate(order, plan, arm)
        expected = order[mask][::-1]
        if arm == DOSE:
            reference = directory.parent / DOSE_PLAN
            buffer = np.load(reference / "extra_rep.npy", mmap_mode="r")
            n, remainder = divmod(buffer.size - 1, plan["length"])
            if buffer.ndim != 1 or remainder or buffer.size > sum(counts):
                raise ValueError("invalid common dose buffer")
            ids = -1 - np.arange(n)
            expected = {1.5: ids[1::2], 2: ids, 3: np.repeat(ids, 2)}[plan["factor"]][::-1]
        if (not np.array_equal(shifted[~mask], order[~mask])
                or not np.array_equal(np.sort(shifted[mask]), expected)):
            raise ValueError(f"{arm} changed the replacement slots or block multiset")
        if arm == LATE:
            check_late(rotate(order, plan, HALF), shifted, plan, counts)
        stats[arm] = measure(shifted)
    if LATE in arms:
        if any(stats[HALF][key] != stats[LATE][key] for key in ("mean_steps", "seen_labels")):
            raise ValueError("late rotation changed mean spacing or first exposures")
    return stats
