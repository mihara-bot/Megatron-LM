"""CPU tests for data_mixing/phase_dataset.py (numpy; no torch or Megatron): fake blends stand in for Megatron's.

    python -m pytest data_mixing/tests/test_phase.py -p no:cacheprovider -o addopts=""
    python data_mixing/tests/test_phase.py          # without pytest
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import phase_dataset as pd  # noqa: E402


class FakeGPT:
    """a GPT dataset of n samples: sample i is (its prefix, i)"""

    def __init__(self, path, n):
        self.dataset_path, self.n = path, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        return {"tokens": (self.dataset_path, i)}


class FakeBlend:
    def __init__(self, sizes, n):
        self.datasets = [FakeGPT(f"/p/{k}", s) for k, s in enumerate(sizes)]
        self.split, self.n = "train", n

    def __len__(self):
        return self.n


def plan(switch, a, b):
    return {"version": 1, "switch_iteration": switch,
            "phases": [{f"/p/{k}": w for k, w in enumerate(a) if w}, {f"/p/{k}": w for k, w in enumerate(b) if w}]}


def test_interleave_holds_the_shares_in_every_prefix():
    w = np.array([0.5, 0.3, 0.2, 0.0])
    d, s = pd.interleave(w * 7, 1000, [0, 10, 0, 5])          # weights need not sum to 1
    assert len(d) == 1000 and not (d == 3).any()
    counts = np.zeros(4)
    for m, k in enumerate(d, 1):
        counts[k] += 1
        assert (np.abs(counts - w * m) <= 1).all(), (m, counts)
    for k, start in ((0, 0), (1, 10), (2, 0)):                   # each dataset in its own order, from its start
        assert (s[d == k] == np.arange(start, start + (d == k).sum())).all()
    many = np.random.default_rng(0).dirichlet(np.ones(40))   # many datasets, uneven weights
    d, _ = pd.interleave(many, 5000, np.zeros(40, dtype=int))
    assert len(d) == 5000 and (np.abs(np.bincount(d, minlength=40) - many * 5000) <= 1).all()


def test_phases_continue_without_repeats():
    d, s, read = pd.build_index([np.array([0.7, 0.3, 0.0]), np.array([0.1, 0.2, 0.7])], [600, 400])
    assert len(d) == 1000 and read.sum() == 1000
    for k in range(3):                                           # every sample of a dataset once, in its order
        assert (s[d == k] == np.arange(read[k])).all()
    assert abs((d[600:] == 2).sum() - 280) <= 1 and not (d[:600] == 2).any()


def test_a_fork_reads_what_its_parent_read_up_to_the_switch():
    gbs, n = 8, 800
    sizes = [400, 400, 400]
    parent = pd.PhaseDataset(FakeBlend(sizes, n), plan(60, [0.5, 0.3, 0.2], [0.5, 0.3, 0.2]), gbs)
    fork = pd.PhaseDataset(FakeBlend(sizes, n), plan(60, [0.5, 0.3, 0.2], [0.0, 0.1, 0.9]), gbs)
    assert len(fork) == n and fork.split == "train"
    first = [parent[i]["tokens"] for i in range(480)]
    assert first == [fork[i]["tokens"] for i in range(480)]
    later = [fork[i]["tokens"] for i in range(480, n)]
    assert not set(later) & set(first)                          # nothing read twice
    assert all(p != "/p/0" for p, _ in later)
    assert fork[0]["dataset_id"] == 0
    assert np.abs(fork.read - [240, 144 + 32, 96 + 288]).max() <= 1   # 480 samples of phase 0, 320 of phase 1


def test_phase_dataset_refuses():
    gbs = 8
    for blend, p, msg in [
        (FakeBlend([400, 100, 400], 800), plan(60, [0.5, 0.3, 0.2], [0, 0.1, 0.9]), "samples needed"),   # /p/1 too short
        (FakeBlend([400, 400], 800), plan(60, [0.5, 0.3, 0.2], [0.5, 0.3, 0.2]), "TRAIN_DATA does not have"),
        (FakeBlend([400, 400, 400], 800), plan(100, [0.5, 0.3, 0.2], [0.5, 0.3, 0.2]), "outside"),
        (FakeBlend([400, 400, 400], 800), {**plan(60, [1, 1, 1], [1, 1, 1]), "version": 2}, "phase plan"),
    ]:
        try:
            pd.PhaseDataset(blend, p, gbs)
            raise AssertionError(msg)
        except ValueError as e:
            assert msg in str(e), (msg, e)


def test_one_epoch_check():
    class Config:
        add_extra_token_to_sequence = True

    class GPT(FakeGPT):
        config = Config()

        def __init__(self, path, n, epochs):
            super().__init__(path, n)
            self.epochs = epochs

        def _get_num_tokens_per_epoch(self):
            return 4096 * 100 + 1

        def _get_num_epochs(self, tokens):
            return self.epochs

    assert pd.one_epoch(GPT("/p/0", 100, 1), 4096) == 100
    assert pd.one_epoch(GPT("/p/0", 100, 1), 0) is None
    try:
        pd.one_epoch(GPT("/p/0", 200, 2), 4096)
        raise AssertionError("two epochs accepted")
    except ValueError as e:
        assert "more than one epoch" in str(e)
    blend = FakeBlend([100, 400, 400], 800)
    blend.datasets[0] = GPT("/p/0", 1000, 1)                     # long enough as a dataset, but 100 samples an epoch
    try:
        pd.PhaseDataset(blend, plan(60, [0.5, 0.3, 0.2], [0.5, 0.3, 0.2]), 8, 4096)
        raise AssertionError("past one epoch accepted")
    except ValueError as e:
        assert "more than one epoch" in str(e)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
