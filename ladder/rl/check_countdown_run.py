"""Verify a GRPO run's final distributed checkpoint and online validation before releasing Slurm dependents."""
import argparse
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.distributed.checkpoint import FileSystemReader


def check(run, steps, eval_interval, env_id="ladder_countdown", rollouts_per_step=128):
    ckpt = run / "ckpt"
    saved = int((ckpt / "latest_checkpointed_iteration.txt").read_text())
    if saved != steps:
        raise ValueError(f"{ckpt}: expected step {steps}, found {saved}")
    saved_dir = ckpt / f"iter_{steps:07d}"
    metadata = FileSystemReader(saved_dir).read_metadata()
    sizes = {}
    for extent in metadata.storage_data.values():
        if extent.relative_path not in sizes:
            sizes[extent.relative_path] = (saved_dir / extent.relative_path).stat().st_size
        if sizes[extent.relative_path] < extent.offset + extent.length:
            raise ValueError(f"Truncated checkpoint shard {extent.relative_path}")
    state = torch.load(saved_dir / "train_state.pt", map_location="cpu", weights_only=True)
    if not sizes or state["consumed_train_samples"] != steps * rollouts_per_step:
        raise ValueError(f"{saved_dir}: incomplete checkpoint or unexpected number of responses")
    tb = EventAccumulator(str(run / "tb"), size_guidance={"scalars": 0})
    tb.Reload()
    for tag in ("pass_at_1", "length_limit_rate", "missing_box_rate"):
        actual = {e.step for e in tb.Scalars(f"{env_id}_eval_mean_{tag}")}
        if not set(range(eval_interval, steps + 1, eval_interval)).issubset(actual):
            raise ValueError(f"{run}: missing online validation points for {tag}")
    if not any(e.value > 0 for e in tb.Scalars("grad-norm")):
        raise ValueError(f"{run}: no nonzero gradient logged")
    print(f"Verified {run}, {steps} updates and {steps * rollouts_per_step} responses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("steps", type=int)
    parser.add_argument("eval_interval", type=int)
    parser.add_argument("--env-id", default="ladder_countdown", help="agent env_id: the validation tag prefix")
    parser.add_argument("--rollouts-per-step", type=int, default=128)
    args = parser.parse_args()
    check(args.run, args.steps, args.eval_interval, args.env_id, args.rollouts_per_step)
