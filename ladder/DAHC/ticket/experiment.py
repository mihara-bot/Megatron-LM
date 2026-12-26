"""Shared experiment design, independent of the cluster and model implementation."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from ladder.DAHC.dense.hres_report import site_metrics

SEEDS = (1234, 5678)
LR = {"llama3": "2e-3", "qwen3": "2.8e-3"}
DEPTH = {"llama3": 20, "qwen3": 28}
ARMS = {
    "p2": ("original", "matched", "cross", "random", "identity", "shuffle", "mean"),
    "p3": ("static", "dynamic", "learnable_static"),
}
CONTROLS = ("mean", "matched", "identity", "random", "shuffle", "uniform")


def key(family, width, seed):
    return f"{family}_n{width}_is{seed}"


def export_dir(family, width, seed):
    suffix = "" if seed == 1234 else f"_is{seed}"
    return Path(f"{family}_r2_muon_lr{LR[family]}_mhc{width}{suffix}/hf/main_iter55000")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def calibrate(data, control_seed=2402):
    """Use only training blocks. Keep the mode when valid, else the closest assignment."""
    mean = np.asarray(data["mean"])
    sites, n, _ = mean.shape
    eye = np.eye(n)
    rng = random.Random(control_seed)
    stats, perms, random_perms = [], [], []
    for i, h in enumerate(mean):
        counts = data["counts"][i]
        if sum(counts) != data["tokens"]:
            raise ValueError(f"Incomplete calibration at s{i}")
        r = site_metrics(h, counts, data["sharp_counts"][i])
        r["site"] = i
        r["role"] = ("attn", "mlp")[i % 2]
        r["selected"] = r["nearest"] if r["permutation"] == "-" else r["permutation"]
        stats.append(r)
        perms.append(eye[:, list(map(int, r["selected"]))])
        random_perms.append(eye[:, rng.sample(range(n), n)])
    # Shuffle within attention / MLP separately. No site receives its own index.
    order = list(range(sites))
    for role in (0, 1):
        indices = list(range(role, sites, 2))
        rng.shuffle(indices)
        for a, b in zip(indices, indices[1:] + indices[:1]):
            order[a] = b
    maps = dict(
        mean=mean,
        matched=np.array(perms),
        identity=np.tile(eye, (sites, 1, 1)),
        random=np.array(random_perms),
        shuffle=np.array(perms)[order],
        uniform=np.full_like(mean, 1 / n),
    )
    return dict(stats=stats, shuffled_from=order, matrices={k: v.tolist() for k, v in maps.items()})


def cases(stage, stats):
    """All P0 interventions use a group defined before any edit, with a single control draw."""
    ids = list(range(len(stats)))
    result = {"original": (None, [])}
    if stage == "p1":
        result.update({f"s{i:02d}": ("matched", [i]) for i in ids})
    elif stage == "p0":
        groups = dict(
            all=ids,
            permutation=[i for i in ids if stats[i]["permutation"] != "-"],
            shared=[i for i in ids if stats[i]["shared"]],
            near=[i for i in ids if stats[i]["near"]],
            front=ids[: len(ids) // 2],
            back=ids[len(ids) // 2 :],
        )
        for group, selected in groups.items():
            for arm in CONTROLS:
                result[f"{group}.{arm}"] = (arm, selected)
    else:
        raise ValueError(stage)
    return result


def training_spec(root, family, width, seed, arm):
    """Build one training specification, resolving any teacher before allocation."""
    if (
        arm not in ARMS["p2"] + ARMS["p3"]
        or seed not in SEEDS
        or family not in DEPTH
        or width not in (3, 4)
    ):
        raise ValueError((arm, seed))
    spec = dict(
        format="hres-ticket-v1",
        mode=(
            arm if arm in ("original", "static", "dynamic", "learnable_static", "mean") else "fixed"
        ),
        family=family,
        depth=DEPTH[family],
        width=width,
        seed=seed,
        arm=arm,
        teacher=None,
        calibration=None,
        matrices=None,
    )
    if arm == "learnable_static":
        return spec

    source = (sum(SEEDS) - seed) if arm == "cross" else seed
    tag = key(family, width, source)
    path = root / "probe" / tag
    doc = json.loads((path / "manifest.json").read_text())
    if (
        doc["tag"] != tag
        or doc["family"] != family
        or doc["width"] != width
        or doc["seed"] != source
        or doc["stage_size"] != "full"
        or doc["iteration"] != 55000
    ):
        raise ValueError(f"Wrong source for {tag}")
    done = json.loads((path / "p0/results.json").read_text())
    if done["manifest"] != digest(path / "manifest.json") or done["calibration"] != digest(
        path / "calibration.json"
    ):
        raise ValueError(f"Modified source: {path}")
    calibration = json.loads((path / "calibration.json").read_text())
    stats = calibration["stats"]
    if len(stats) != 2 * DEPTH[family] or done["results"].keys() != cases("p0", stats).keys():
        raise ValueError(f"Incomplete P0 for {tag}")
    spec.update(teacher=tag, calibration=done["calibration"])
    if arm == "original":
        return spec
    matrix_key = "matched" if arm in ("static", "dynamic", "cross") else arm
    spec["matrices"] = calibration["matrices"][matrix_key]
    h = np.asarray(spec["matrices"], dtype=np.float32)
    if (
        h.shape != (len(stats), width, width)
        or not np.isfinite(h).all()
        or (h < 0).any()
        or np.max(np.abs(h.sum(-2) - 1)) > 0.005
        or (arm != "mean" and (not np.array_equal(h, h.round()) or not (h.sum(-1) == 1).all()))
    ):
        raise ValueError(f"Invalid {matrix_key} matrices for {tag}")
    return spec
