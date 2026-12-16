"""Combine frozen, natural-order 2x experiments without changing any domain's exposure steps."""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from data_mixing import repeat_spacing
from data_mixing.pilot_plan import plan_id, write_plan
from ladder.polaris_archive import map_path

HALF = repeat_spacing.HALF
ARMS = {
    "A": dict(order="A"),
    "B": dict(order="A", weighted=True),
    "C-rep": dict(order="C", extra="extra_rep"),
    HALF: dict(order="C_half", extra="extra_rep"),
}


def allocate_slots(original, protected, gbs, seed):
    """Reserve every usable original slot before moving conflicts within the same step."""
    taken = protected.copy()
    destinations = {}
    missing = {}
    for domain, slots in original.items():
        missing[domain] = np.flatnonzero(taken[slots])
        taken[slots] = True
        destinations[domain] = slots.copy()

    rng = np.random.default_rng(seed)
    for domain, indices in missing.items():
        dest = destinations[domain]
        steps, counts = np.unique(dest[indices] // gbs, return_counts=True)
        cursor = 0
        for step, count in zip(steps, counts):
            lo = step * gbs
            free = lo + np.flatnonzero(~taken[lo : lo + gbs])
            if len(free) < count:
                raise ValueError(f"insufficient background blocks at decay step {step + 1}")
            chosen = rng.choice(free, count, replace=False)
            taken[chosen] = True
            dest[indices[cursor : cursor + count]] = chosen
            cursor += count
        dest.sort()
        if not np.array_equal(dest // gbs, original[domain] // gbs):
            raise ValueError(f"changed replay steps for {domain}")
    return destinations


def read_spans(directory, n, length):
    """Return sample indices and half-open label spans, both in natural order."""
    pointers = np.load(directory / "pointers.npy")
    spans = np.load(directory / "spans.npy")
    if (
        pointers.shape != (n + 1,)
        or pointers[0]
        or np.any(np.diff(pointers) < 0)
        or spans.shape != (pointers[-1], 2)
        or np.any(spans[:, 0] < 0)
        or np.any(spans[:, 1] > length)
        or np.any(spans[:, 1] <= spans[:, 0])
    ):
        raise ValueError(f"invalid target spans at {directory}")
    return np.repeat(np.arange(n), np.diff(pointers)), spans


def merge_spans(parts, n):
    """Different targets can share a block but cannot claim the same label."""
    samples = np.concatenate([indices for indices, _ in parts])
    spans = np.concatenate([ranges for _, ranges in parts])
    order = np.lexsort((spans[:, 0], samples))
    samples, spans = samples[order], spans[order]
    if np.any((samples[1:] == samples[:-1]) & (spans[1:, 0] < spans[:-1, 1])):
        raise ValueError("overlapping target labels in joint plan")
    pointers = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(samples, minlength=n), out=pointers[1:])
    return pointers, spans


def build(duration, root, spec, sources):
    """Reconstruct exposure counts from the loss masks, then audit each domain independently."""
    gbs, length, steps = spec["gbs"], spec["length"], spec["steps"]
    start, n = spec["start"] * gbs, steps * gbs
    natural = np.arange(start, start + n, dtype=np.int64)
    base = json.loads((duration / "plan.json").read_text())
    if (
        spec["factor"] != 2
        or base.get("suffix") != "natural"
        or base["tail"] != steps
        or base["start"] + base["steps"] != spec["start"]
        or any(base[k] != spec[k] for k in ("length", "seed", "gbs", "cache_hash", "train_iters"))
        or not np.array_equal(np.load(duration / "A.npy", mmap_mode="r")[-n:], natural)
    ):
        raise ValueError("joint plan requires the natural duration A suffix")
    report = dict(
        **spec,
        version=2,
        kind="joint",
        root=str(root),
        tail=0,
        arms=ARMS,
        duration_plan=str(duration),
        duration_plan_id=base["id"],
        domains={},
    )
    arrays = {"A": natural, "C": natural.copy(), "C_half": natural.copy()}
    slots, rotations, buffers, parts, exposures = {}, {}, [], [], {}
    for target, directory in sources.items():
        domain = target.split("-")[0]
        plan = json.loads((directory / "plan.json").read_text())
        expected = dict(
            spec,
            target=target,
            version=2,
            kind="anneal",
            tail=0,
            duration_plan=str(duration),
            duration_plan_id=base["id"],
        )
        if (
            any(plan.get(k) != v for k, v in expected.items())
            or plan.get("order_seed")
            or map_path(plan["root"]) != str(root)
            or not np.array_equal(np.load(directory / "A.npy", mmap_mode="r"), natural)
        ):
            raise ValueError(f"incompatible single-domain plan at {directory}")
        spacing = repeat_spacing.audit(directory, plan, arms=(HALF,))
        half = spacing[HALF]
        if half["same_step"] or abs(half["median_steps"] - steps / 2) > max(1, 0.01 * steps):
            raise ValueError(f"invalid half-phase spacing for {domain}")
        samples, spans = read_spans(directory, n, length)
        parts.append((samples, spans))
        counts = np.bincount(
            samples // gbs, weights=spans[:, 1] - spans[:, 0], minlength=steps
        ).astype(np.int64)
        with (directory / "exposure.tsv").open() as f:
            observed = [int(r["A_tokens"]) for r in csv.DictReader(f, delimiter="\t")]
        if not np.array_equal(counts, observed):
            raise ValueError(f"target spans disagree with exposure.tsv for {domain}")
        order = np.load(directory / "C.npy", mmap_mode="r")
        slots[domain] = np.flatnonzero(order < 0)
        rotations[domain] = repeat_spacing.rotate(order, plan, HALF)[slots[domain]]
        buffers.append(np.load(directory / "extra_rep.npy", mmap_mode="r"))
        added = np.bincount(slots[domain] // gbs, minlength=steps) * length
        exposures[domain] = (counts, counts + added)
        validation = (
            duration if plan.get("validation_sets", "duration") == "duration" else directory
        )
        report["domains"][domain] = dict(
            target=target,
            plan=str(directory),
            plan_id=plan["id"],
            validation=str(validation),
            natural_tokens=int(counts.sum()),
            extra_blocks=len(slots[domain]),
            replay_tokens=int(added.sum()),
            source_spacing=spacing,
        )

    arrays["pointers"], arrays["spans"] = merge_spans(parts, n)
    protected = np.diff(arrays["pointers"]) > 0
    destinations = allocate_slots(slots, protected, gbs, spec["seed"])
    offset = 0
    for domain, dest in destinations.items():
        # Within a domain the kth replacement retains its original step and block ID.
        # The source spacing audit therefore applies even when its DP rank changes.
        arrays["C"][dest] = -1 - offset - np.arange(len(dest))
        arrays["C_half"][dest] = rotations[domain] - offset
        report["domains"][domain].update(
            block_offset=offset, relocated=len(dest) - len(np.intersect1d(dest, slots[domain]))
        )
        offset += len(dest)
    expected_ids = -np.arange(offset, 0, -1)
    for key in ("C", "C_half"):
        order = arrays[key]
        if np.any(order[protected] < 0) or not np.array_equal(
            np.sort(order[order < 0]), expected_ids
        ):
            raise ValueError(f"invalid replacements in {key}")

    total = n * length
    target = sum(d["natural_tokens"] for d in report["domains"].values())
    if target * spec["factor"] >= total:
        raise ValueError("joint weighting leaves no positive background mass")
    report.update(
        background_weight=(total - spec["factor"] * target) / (total - target),
        extra_target_blocks=offset,
        treatment_target_tokens=dict(A=target, C=target + offset * length),
    )
    return report, arrays, buffers, exposures


def prepare(directory, duration, root, spec, sources, *, check_only=False):
    """Check in memory or atomically publish one immutable plan shared by all four arms."""
    report, arrays, buffers, exposures = build(duration, root, spec, sources)
    if directory.exists():
        frozen = json.loads((directory / "plan.json").read_text())
        identity = frozen.pop("id")
        if frozen != report or plan_id(frozen, directory) != identity:
            raise ValueError(f"joint plan or inputs changed at {directory}")
        return dict(frozen, id=identity)
    if check_only:
        return report
    with tempfile.TemporaryDirectory(dir=directory.parent) as stage:
        out = Path(stage) / directory.name
        out.mkdir()
        for key, values in arrays.items():
            np.save(out / f"{key}.npy", values)
        # Concatenating flat streams would change the last label at every domain boundary.
        length = spec["length"]
        extra = np.lib.format.open_memmap(
            out / "extra_rep.npy",
            mode="w+",
            dtype=np.result_type(*buffers),
            shape=(report["extra_target_blocks"], length + 1),
        )
        pos = 0
        for buffer in buffers:
            end = pos + (buffer.size - 1) // length
            extra[pos:end, :-1] = buffer[:-1].reshape(-1, length)
            extra[pos:end, -1] = buffer[length::length]
            pos = end
        extra.flush()
        del extra
        with (out / "exposure.tsv").open("w") as f:
            columns = {
                f"{domain}_{arm}_tokens": values
                for domain, pair in exposures.items()
                for arm, values in zip(("A", "C"), pair)
            }
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["iteration", *columns])
            for i, values in enumerate(zip(*columns.values()), spec["start"] + 1):
                writer.writerow([i, *values])
        write_plan(report, out)
        out.rename(directory)
    return report


def single_effects(report):
    """Bind the reference deltas to the actual single-domain plans, controls and orders."""

    def read_table(name):
        with (Path(__file__).parent / "report" / "data" / name).open() as f:
            return {r["run"]: r for r in csv.DictReader(f)}

    runs, endpoints, spacing = map(read_table, ("runs.csv", "endpoints.csv", "spacing.csv"))
    references = {}
    for domain, info in report["domains"].items():
        effects = {}
        control = f"{domain}_1_A2"
        for arm in ("B", "C-rep", HALF):
            run = f"{domain}_1_2x_{arm}"
            r = endpoints[run]
            if (
                r["control"] != control
                or runs[control]["plan_id"] != info["plan_id"]
                or runs[run]["plan_id"] != info["plan_id"]
                or (
                    arm != "B"
                    and spacing[run]["order_sha256"] != info["source_spacing"][arm]["order_sha256"]
                )
            ):
                raise ValueError(f"single-domain reference differs for {run}")
            effects[arm] = dict(
                run=run, target_large=float(r["delta_target_large"]), all=float(r["delta_all"])
            )
        references[domain] = effects
    return references


def write_comparison(prefix, references, end):
    """Compare each A2-adjusted endpoint to the corresponding single-domain effect."""
    with (prefix / "anneal.tsv").open() as f:
        final = {
            (r["arm"], r["validation_set"]): float(r["minus_A2"])
            for r in csv.DictReader(f, delimiter="\t")
            if int(r["iteration"]) == end and r["minus_A2"]
        }
    tmp = prefix / "joint.tsv.tmp"
    with tmp.open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ("arm", "validation_set", "joint_minus_A2", "single_reference", "joint_minus_reference")
        )
        for arm in ("B", "C-rep", HALF):
            baseline = {"target_large_" + k: d[arm]["target_large"] for k, d in references.items()}
            baseline["all"] = sum(d[arm]["all"] for d in references.values())
            for key, ref in baseline.items():
                delta = final[arm, key]
                writer.writerow((arm, key, f"{delta:+.6f}", f"{ref:+.6f}", f"{delta - ref:+.6f}"))
    tmp.replace(prefix / "joint.tsv")
