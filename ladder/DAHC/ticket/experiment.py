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
    "p3": ("static", "dynamic"),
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
    """Materialize a fixed, immutable training specification from a completed P0."""
    if arm not in ARMS["p2"] + ARMS["p3"] or seed not in SEEDS:
        raise ValueError((arm, seed))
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
    mode = arm if arm in ("original", "static", "dynamic", "mean") else "fixed"
    matrix_key = "matched" if arm in ("static", "dynamic", "cross") else arm
    return dict(
        format="hres-ticket-v1",
        mode=mode,
        family=family,
        depth=DEPTH[family],
        width=width,
        seed=seed,
        arm=arm,
        teacher=tag,
        calibration=done["calibration"],
        matrices=None if mode == "original" else calibration["matrices"][matrix_key],
    )
