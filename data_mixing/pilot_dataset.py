"""Apply a frozen pilot plan to absolute Megatron sampler positions."""
import json
from pathlib import Path

import numpy as np
import torch


WEIGHTED_ARMS = ("B", "D")


class PilotDataset:
    def __init__(self, base, directory, arm):
        self.base = base
        self.index_split = base.index_split
        directory = Path(directory)
        self.plan = json.loads((directory / "plan.json").read_text())
        if self.plan["version"] != 1 or self.plan["cache_hash"] != base.unique_description_hash:
            raise ValueError("pilot plan and training dataset cache differ")
        self.arm = arm
        self.start = self.plan["start"] * self.plan["gbs"]
        self.active = self.plan["steps"] * self.plan["gbs"]
        self.length = self.plan["length"]

        def load(name):
            return np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)

        short_steps = self.plan.get("short_steps", 0)
        allowed = ("A", "C-short", "C-long") if short_steps else ("A", "B", "C", "D", "E")
        if arm not in allowed:
            raise ValueError(f"arm {arm} is incompatible with plan {directory}")
        self.short_offset = self.active - short_steps * self.plan["gbs"] if arm == "C-short" else 0
        order_name = {"B": "A", "D": "E", "C-short": "C", "C-long": "C"}.get(arm, arm)
        self.order = load(order_name)
        if arm in WEIGHTED_ARMS:
            self.pointers = load("pointers")
            self.spans = load("spans")
        if order_name == "C":
            self.extra = load("extra")

    def __len__(self):
        return self.start + len(self.order)

    def __getitem__(self, index):
        local = index - self.start
        if local < 0 or local >= len(self.order):
            raise IndexError(f"sample {index} lies outside the checkpoint continuation")
        source = index if local < self.short_offset else int(self.order[local])
        if source < 0:
            offset = (-source - 1) * self.length
            text = torch.from_numpy(self.extra[offset:offset + self.length + 1].astype(np.int64))
            # R1 uses no position/attention resets, no EOD loss masking and no padding.
            return dict(tokens=text[:-1], labels=text[1:], position_ids=torch.arange(self.length),
                        loss_mask=torch.ones(self.length))
        sample = self.base[source]
        if not torch.all(sample["loss_mask"] == 1):
            raise ValueError("merged training block has masked labels outside the R1 replay convention")
        if self.arm in WEIGHTED_ARMS:
            weights = torch.ones(self.length)
            if local < self.active:
                weights.fill_(self.plan["background_weight"])
                # The frozen label spans are indexed in A's original order, even for D.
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
