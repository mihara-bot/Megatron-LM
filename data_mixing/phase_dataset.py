"""Training data whose mixture changes during the run: one mixture up to an iteration, another after it.

data_mixing/mix_sweep.sh writes the plan (pool_weights.py --phase-plan) for a run with "decay_groups", and
ladder/train.sh then trains with data_mixing/pretrain_phase.py, which wraps Megatron's blended training dataset:

    {"version": 1, "switch_iteration": S, "phases": [{prefix: weight, ...}, {prefix: weight, ...}]}

Megatron builds the blend over every prefix that either phase reads (TRAIN_DATA: the token-weighted union of the
two phases), one GPT dataset per prefix with its own shuffled sample order. This class replaces only the blend's
choice of which prefix serves each global sample:
  - samples [0, S * GBS) come from phase 0, the rest from phase 1, in proportion to the phase's weights; within a
    phase every prefix of the sequence holds each dataset's share to within one sample (interleave())
  - each dataset's samples are read in its own order, and phase 1 continues where phase 0 stopped: nothing is read
    twice, nothing is skipped
Phase 0 depends only on its own weights, so runs that share it read the same samples up to S, and a run forked at S
from another run's checkpoint (mix_sweep.sh "fork") continues it exactly. That needs the same GPT sample order per
dataset in both runs, which holds when no dataset is read for more than one epoch (checked here): Megatron shuffles
one epoch the same way whatever the number of samples asked for.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

if not __package__:  # Also imported directly by tests/test_phase.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ladder.polaris_archive import map_path  # noqa: E402

VERSION = 1


def interleave(weights: Sequence[float], n: int, start: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """(dataset index, sample index) of n samples drawn from the datasets in proportion to weights.

    Dataset d's k-th sample sits at "time" (k + 0.5) / w_d and the n earliest are taken (ties: the lower d first), so
    every prefix of length m holds round(w_d * m) samples of d, give or take one. Sample indices continue from
    start[d].
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) != len(start) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative, one per dataset, with a positive sum")
    w = w / w.sum()
    times, owner, rank = [], [], []
    for d in np.flatnonzero(w > 0):   # enough candidates: the n-th time is below n + len(w) / 2
        k = np.arange(int(np.ceil(w[d] * (n + len(w)))) + 2)
        times.append((k + 0.5) / w[d])
        owner.append(np.full(len(k), d, dtype=np.int64))
        rank.append(k)
    t, o, r = np.concatenate(times), np.concatenate(owner), np.concatenate(rank)
    pick = np.lexsort((o, t))[:n]
    return o[pick].astype(np.int16), r[pick] + np.asarray(start, dtype=np.int64)[o[pick]]


def build_index(phases: List[np.ndarray], sizes: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dataset index, sample index, samples read per dataset) for consecutive phases of sizes[i] samples."""
    n_data = len(phases[0])
    read = np.zeros(n_data, dtype=np.int64)
    ds, ss = [], []
    for w, n in zip(phases, sizes):
        if n <= 0:
            continue
        d, s = interleave(w, n, read)
        read += np.bincount(d, minlength=n_data)
        ds.append(d)
        ss.append(s)
    return np.concatenate(ds), np.concatenate(ss), read


def phase_weights(plan: Dict[str, Any], prefixes: Sequence[str]) -> List[np.ndarray]:
    """The plan's weights per phase, in the order of the blend's datasets (a prefix missing from a phase: 0)."""
    if plan.get("version") != VERSION or len(plan.get("phases", ())) != 2:
        raise ValueError(f"not a version {VERSION} phase plan with two phases")
    known = set(prefixes)
    out = []
    for i, ph in enumerate(plan["phases"]):
        ph = {map_path(path): weight for path, weight in ph.items()}
        extra = set(ph) - known
        if extra:
            raise ValueError(f"phase {i} reads {sorted(extra)[:3]}, which TRAIN_DATA does not have")
        out.append(np.array([float(ph.get(p, 0.0)) for p in prefixes]))
    return out


class PhaseDataset:
    """Megatron's blended training dataset (base) with the prefix of every sample chosen by a phase plan."""

    def __init__(self, base: Any, plan: Dict[str, Any], gbs: int, seq_length: int = 0):
        if not hasattr(base, "datasets"):
            raise ValueError("the training data is not a blend of several prefixes")
        self.base = base
        self.datasets = base.datasets
        self.split = getattr(base, "split", None)
        prefixes = [d.dataset_path for d in self.datasets]
        weights = phase_weights(plan, prefixes)
        n = len(base)
        switch = int(plan["switch_iteration"]) * gbs
        if not 0 < switch < n:
            raise ValueError(f"switch at sample {switch} is outside the {n} training samples")
        self.dataset_index, self.sample_index, read = build_index(weights, [switch, n - switch])
        for d, (ds, k) in enumerate(zip(self.datasets, read)):
            if k > len(ds):
                raise ValueError(f"{prefixes[d]}: {k} samples needed, {len(ds)} available")
            epoch = one_epoch(ds, seq_length)
            if epoch is not None and k > epoch:
                raise ValueError(f"{prefixes[d]}: {k} samples is more than one epoch ({epoch}); a fork would read "
                                 "another order than its parent")
        self.switch, self.read = switch, read

    def __len__(self) -> int:
        return len(self.dataset_index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        d = int(self.dataset_index[idx])
        return {"dataset_id": d, **self.datasets[d][int(self.sample_index[idx])]}


def one_epoch(ds: Any, seq_length: int):
    """Samples in one epoch of a Megatron GPT dataset (None when it cannot tell); the dataset must also be built as
    one epoch, or its order differs from a build of the same prefix with fewer samples."""
    if not seq_length or not hasattr(ds, "_get_num_tokens_per_epoch"):
        return None
    tokens = ds._get_num_tokens_per_epoch()
    if hasattr(ds, "_get_num_epochs") and ds._get_num_epochs(tokens) != 1:
        raise ValueError(f"{ds.dataset_path}: built for more than one epoch; a fork would read another order")
    return (tokens - int(getattr(ds.config, "add_extra_token_to_sequence", 1))) // seq_length


def read_plan(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
