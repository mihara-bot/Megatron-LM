"""GPT pretraining whose data mixture changes at an iteration (data_mixing/phase_dataset.py).

ladder/train.sh runs it instead of pretrain_gpt.py when PHASE_PLAN is set (a stable run of
data_mixing/mix_sweep.sh with "decay_groups"). Only the training dataset differs; validation is Megatron's own.
"""
import os

from data_mixing.phase_dataset import PhaseDataset, read_plan
from megatron.training import get_args
from pretrain_gpt import forward_step, main, train_valid_test_datasets_provider


def datasets(sizes, vp_stage=None):
    args = get_args()
    if args.rampup_batch_size or args.dataloader_type != "single":
        raise ValueError("a phase plan needs a fixed global batch size and the single (sequential) data loader")
    plan = read_plan(os.environ["PHASE_PLAN"])
    train, valid, test = train_valid_test_datasets_provider(sizes, vp_stage)
    if train is not None:
        train = PhaseDataset(train, plan, args.global_batch_size, args.seq_length)
    return train, valid, test


if __name__ == "__main__":
    main(datasets, forward_step)
