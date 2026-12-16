"""Apply a frozen pilot plan to absolute Megatron sampler positions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from data_mixing import repeat_spacing
from ladder.polaris_archive import LEGACY_M1, PUBLIC_M1

WEIGHTED_ARMS = ("B", "D")


def arm_spec(plan, arm):
    """Order file, extra-token buffer and loss weighting of one arm, or None if the plan lacks it.

    Version 2 plans list their arms; version 1 plans name them implicitly (short A/E/B/C/D or
    duration A/C-short/C-long).
    """
    if "arms" in plan:
        if repeat_spacing.supported(plan, arm):
            return plan["arms"].get("C-rep")
        return plan["arms"].get(arm)
    allowed = ("A", "C-short", "C-long") if plan.get("short_steps", 0) else ("A", "B", "C", "D", "E")
    if arm not in allowed:
        return None
    order = {"B": "A", "D": "E", "C-short": "C", "C-long": "C"}.get(arm, arm)
    return dict(order=order, extra="extra" if order == "C" else None, weighted=arm in WEIGHTED_ARMS)


def weighted_arm(directory, arm):
    plan = json.loads((Path(directory) / "plan.json").read_text())
    return bool((arm_spec(plan, arm) or {}).get("weighted"))


def matches_cache(base, expected):
    """A frozen M1 plan may name the same sampler by its pre-publication path."""
    if expected == base.unique_description_hash:
        return True
    if getattr(base, "dataset_path", None) != str(PUBLIC_M1 / "train_merged"):
        return False
    # Keep the original JSON formatting and every other sampler parameter in the digest.
    description = base.unique_description
    key = f'"dataset_path": "{PUBLIC_M1}/train_merged"'
    if description.count(key) != 1:
        return False
    legacy = description.replace(key, f'"dataset_path": "{LEGACY_M1}/train_merged"')
    return hashlib.md5(legacy.encode(), usedforsecurity=False).hexdigest() == expected


class PilotDataset:
    def __init__(self, base, directory, arm):
        self.base = base
        self.index_split = base.index_split
        directory = Path(directory)
        self.plan = json.loads((directory / "plan.json").read_text())
        if self.plan["version"] not in (1, 2) or not matches_cache(base, self.plan["cache_hash"]):
            raise ValueError("pilot plan and training dataset cache differ")
        self.arm = arm
        self.start = self.plan["start"] * self.plan["gbs"]
        self.active = self.plan["steps"] * self.plan["gbs"]
        self.length = self.plan["length"]

        def load(name):
            return np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)

        spec = arm_spec(self.plan, arm)
        if spec is None:
            raise ValueError(f"arm {arm} is incompatible with plan {directory}")
        short_steps = self.plan.get("short_steps", 0)
        self.short_offset = self.active - short_steps * self.plan["gbs"] if arm == "C-short" else 0
        self.order = load(spec["order"])
        if repeat_spacing.supported(self.plan, arm):
            self.order = repeat_spacing.rotate(self.order, self.plan, arm)
        self.weighted = bool(spec.get("weighted"))
        if self.weighted:
            self.pointers = load("pointers")
            self.spans = load("spans")
        if arm == repeat_spacing.DOSE:
            self.extra = np.load(directory.parent / repeat_spacing.DOSE_PLAN / "extra_rep.npy", mmap_mode="r")
            if self.extra.shape != (int(-self.order.min()) * self.length + 1,):
                raise ValueError("dose order and common repeat buffer differ")
        elif spec.get("extra"):
            self.extra = load(spec["extra"])

    def __len__(self):
        return self.start + len(self.order)

    def __getitem__(self, index):
        local = index - self.start
        if local < 0 or local >= len(self.order):
            raise IndexError(f"sample {index} lies outside the checkpoint continuation")
        source = index if local < self.short_offset else int(self.order[local])
        if source < 0:
            block = -source - 1
            if self.extra.ndim == 2:
                # Joint plans keep each domain's own lookahead at buffer boundaries.
                text = self.extra[block]
            else:
                offset = block * self.length
                text = self.extra[offset:offset + self.length + 1]
            text = torch.from_numpy(text.astype(np.int64))
            # R1 uses no position/attention resets, no EOD loss masking and no padding.
            return dict(tokens=text[:-1], labels=text[1:], position_ids=torch.arange(self.length),
                        loss_mask=torch.ones(self.length))
        sample = self.base[source]
        if not torch.all(sample["loss_mask"] == 1):
            raise ValueError("merged training block has masked labels outside the R1 replay convention")
        if self.weighted:
            weights = torch.ones(self.length)
            if local < self.active:
                weights.fill_(self.plan["background_weight"])
                # The frozen label spans are indexed in A's original order, even for moved blocks.
                original = source - self.start
                begin, end = self.pointers[original:original + 2]
                for a, b in self.spans[begin:end]:
                    weights[a:b] = self.plan["factor"]
            sample = {**sample, "pilot_weights": weights}
        return sample


class FullValidationDataset:
    """Complete the last DP batch with zero-loss examples so every real sample counts once."""
    def __init__(self, base, dp_size):
        self.base = base
        self.index_split = base.index_split
        self.size = ((len(base) + dp_size - 1) // dp_size) * dp_size
        if not self.size:
            raise ValueError("empty pilot validation set")

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if index < len(self.base):
            return self.base[index]
        sample = self.base[0]
        return {**sample, "loss_mask": torch.zeros_like(sample["loss_mask"])}


def pilot_forward(data_iterator, model, standard_forward):
    """The stock loss closure still uses the binary mask and the original valid-token count."""
    # RerunDataIterator may return this same dictionary on replay. Do not mutate it.
    batch = dict(next(data_iterator))
    weights = batch.pop("pilot_weights", None)
    output, closure = standard_forward(iter((batch,)), model)
    if weights is not None:
        if output.shape != weights.shape:
            raise ValueError(f"expected per-token CE {weights.shape}, got {output.shape}")
        output = output.float() * weights.to(device=output.device, non_blocking=True)
    return output, closure
