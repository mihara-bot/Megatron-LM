"""Static RegMix v2.1 training. Megatron owns packing, masking, validation and resume."""

import os

from data_mixing.regmix_v21_index import install
from megatron.training import get_args
from pretrain_gpt import forward_step, main, train_valid_test_datasets_provider


def datasets(sizes, vp_stage=None):
    args = get_args()
    if args.rampup_batch_size or args.dataloader_type != "single":
        raise ValueError("RegMix v2.1 requires fixed batches and a sequential loader")
    train, valid, test = train_valid_test_datasets_provider(sizes, vp_stage)
    if train is not None:
        tokens = args.train_iters * args.global_batch_size * args.seq_length
        install(train, os.environ["REGMIX_V21_PLAN"], tokens, args.seq_length, args.seed)
    return train, valid, test


if __name__ == "__main__":
    main(datasets, forward_step)
