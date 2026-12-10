"""Paired Llama pilot entry point using the GPT training loop, optimizer and validation loss."""
import json
import os
from pathlib import Path

from data_mixing.pilot_dataset import FullValidationDataset, PilotDataset, pilot_forward, weighted_arm
from megatron.training import get_args
from megatron.training.global_vars import get_train_state
from pretrain_gpt import forward_step, main, train_valid_test_datasets_provider


def datasets(sizes, vp_stage=None):
    args = get_args()
    arm = os.environ["PILOT_ARM"]
    directory = Path(os.environ["PILOT_PLAN"])
    plan = json.loads((directory / "plan.json").read_text())
    if (args.dataloader_type != "single"
            or args.tensor_model_parallel_size != 1 or args.pipeline_model_parallel_size != 1
            or args.context_parallel_size != 1 or args.reset_attention_mask or args.reset_position_ids
            or args.eod_mask_loss or args.create_attention_mask_in_dataloader
            or args.dataloader_inter_document_masking or args.sft or args.rampup_batch_size
            or args.global_batch_size != plan["gbs"] or args.seq_length != plan["length"]):
        raise ValueError("pilot requires the parent's fixed-length, full-loss DP configuration")
    state = get_train_state()
    first = max(plan["start"], int(os.environ.get("PILOT_START", plan["start"])))
    if not (first <= state.iteration <= plan["start"] + plan["steps"] + plan["tail"]
            and state.consumed_train_samples == state.iteration * plan["gbs"]):
        raise ValueError("checkpoint iteration or consumed sample cursor does not match plan")
    train, valid, test = train_valid_test_datasets_provider(sizes, vp_stage)
    if train is not None:
        if not train.config.add_extra_token_to_sequence:
            raise ValueError("pilot expects one GPT lookahead token")
        train = PilotDataset(train, directory, arm)
    valid = [FullValidationDataset(ds, args.data_parallel_size) if ds is not None else None for ds in valid]
    return train, valid, test


def step(data_iterator, model):
    return pilot_forward(data_iterator, model, forward_step)


if __name__ == "__main__":
    main(datasets, step if weighted_arm(os.environ["PILOT_PLAN"], os.environ["PILOT_ARM"]) else forward_step)
