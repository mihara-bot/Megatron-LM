"""Training-only views of the original Qwen3 R2 ClimbMix sample stream."""

import os
from copy import copy

SEED = 1234
STEPS = 27500
BATCH = 256
SAMPLES = STEPS * BATCH
CACHE_ID = "dea83fecb09f11e14815a576f9c6c339"
# Same frozen description with only dataset_path and tokenizer_path moved to /fast/public.
PUBLIC_CACHE_ID = "8c3af26c3f1030f46d372c3ec073aa57"
REPEATS = {"rep2": 2, "rep5": 5, "rep10": 10, "rep20": 20}
NOISE = {"noise10": 10, "noise30": 30, "noise50": 50}
RANDOM_DOCS = {f"randdoc{rate}": rate for rate in (5, 10, 20, 30)}
COMBINED = ("rep10-fixed30", "rep10-refresh30")
WINDOW = 128
BLOCK = 4
FIRST_SPECIAL = 151643  # Qwen3 tokenizer's added tokens, including EOD.


def repeat_order(original, samples, epochs, seed):
    """Keep epoch one intact. Later epochs permute that same packed prefix."""
    import numpy as np

    size, remainder = divmod(samples, epochs)
    if remainder or not size or samples > len(original):
        raise ValueError("Invalid repetition budget")
    # Preserve the native index length for Megatron's sampler and worker prefetch.
    result = original.copy()
    for epoch in range(1, epochs):
        rng = np.random.default_rng([seed, epoch])
        result[epoch * size : (epoch + 1) * size] = rng.permutation(original[:size])
    return result


class NoisyDocuments:
    """Transform document-local windows before GPTDataset creates shifted labels."""

    def __init__(self, source, percent, seed, *, epoch=0):
        self.source = source
        self.percent = percent
        self.seed = seed
        self.epoch = epoch

    def get(self, idx, offset=0, length=None):
        import numpy as np

        # Adjacent packed samples share a lookahead token. Regenerate complete
        # windows even for partial reads, then return just the requested slice.
        size = int(self.source.sequence_lengths[idx])
        offset = int(offset)
        stop = size if length is None else offset + int(length)
        first = offset // WINDOW
        start = first * WINDOW
        end = min(size, ((stop + WINDOW - 1) // WINDOW) * WINDOW)
        data = self.source.get(idx, offset=start, length=end - start)
        count = len(data) // WINDOW
        if count:
            # PCG64 consumes exactly one word per float64. Seeking by window
            # makes masks and permutations independent of worker/read order.
            stream = np.random.PCG64([self.seed, int(idx)])
            stream.advance(first)
            selected = np.flatnonzero(
                np.random.Generator(stream).random(count) < self.percent / 100
            )
            if len(selected):
                data = data.copy()
                for i in selected:
                    window = data[i * WINDOW : (i + 1) * WINDOW]
                    if window.max() >= FIRST_SPECIAL:
                        continue
                    # Keep selection fixed. Pass zero exactly matches the original Noise A.
                    key = [self.seed, int(idx), first + int(i), 1]
                    if self.epoch:
                        key.append(self.epoch)
                    rng = np.random.default_rng(key)
                    blocks = window.reshape(-1, BLOCK)
                    blocks[:] = blocks[rng.permutation(len(blocks))]
        return data[offset - start : stop - start]


class RandomDocuments:
    """Replace whole training documents before GPTDataset shifts next-token targets."""

    def __init__(self, source, percent, seed) -> None:
        self.source = source
        self.percent = percent
        self.seed = seed

    def get(self, idx, offset=0, length=None):
        import numpy as np

        data = self.source.get(idx, offset=offset, length=length)
        # One decision per source document. Using the same draw across rates
        # nests the masks and keeps shared documents identical across all arms.
        rng = np.random.Generator(np.random.PCG64([self.seed, int(idx), 2]))
        if rng.random() >= self.percent / 100:
            return data

        # One PCG64 word per float64, including special-token positions. Seeking
        # from the decision draw reproduces overlapping slices and lookahead
        # without materializing long documents or relying on worker-local state.
        rng.bit_generator.advance(int(offset))
        tokens = (rng.random(len(data)) * FIRST_SPECIAL).astype(data.dtype)
        special = data >= FIRST_SPECIAL
        tokens[special] = data[special]
        return tokens


class RefreshedPasses:
    """Choose the document view by absolute sampler index, before GPTDataset shuffles it."""

    def __init__(self, train, epochs, percent):
        self.size = SAMPLES // epochs
        self.views = []
        for epoch in range(epochs):
            # Share immutable indices and corpus. No counters or worker-local RNG state.
            view = copy(train)
            view.dataset = NoisyDocuments(train.dataset, percent, SEED, epoch=epoch)
            self.views.append(view)

    def __len__(self):
        return len(self.views[0])

    def __getitem__(self, idx):
        # Megatron can prefetch beyond the stop step. Only the first SAMPLES
        # are consumed, but preserve the native dataset length and padding.
        epoch = idx // self.size if idx is not None and 0 <= idx < SAMPLES else 0
        return self.views[epoch][idx]


def install(train, condition):
    """Only replace arrays or readers on the train instance, never write the mmap."""
    if (
        train.unique_description_hash not in (CACHE_ID, PUBLIC_CACHE_ID)
        or train.shuffle_index is None
        or not train.config.add_extra_token_to_sequence
        or len(train.shuffle_index) < SAMPLES
    ):
        raise ValueError("Expected the original Qwen3 R2 seed 1234 GPTDataset index")
    if condition in REPEATS:
        train.shuffle_index = repeat_order(train.shuffle_index, SAMPLES, REPEATS[condition], SEED)
    elif condition in COMBINED:
        epochs = REPEATS["rep10"]
        train.shuffle_index = repeat_order(train.shuffle_index, SAMPLES, epochs, SEED)
        if condition == "rep10-refresh30":
            return RefreshedPasses(train, epochs, NOISE["noise30"])
        train.dataset = NoisyDocuments(train.dataset, NOISE["noise30"], SEED)
    elif condition in NOISE:
        train.dataset = NoisyDocuments(train.dataset, NOISE[condition], SEED)
    elif condition in RANDOM_DOCS:
        train.dataset = RandomDocuments(train.dataset, RANDOM_DOCS[condition], SEED)
    else:
        raise ValueError(f"Unknown pretraining data condition: {condition}")
    return train


def datasets(sizes, vp_stage=None):
    from megatron.training import get_args
    from megatron.training.utils import print_rank_0
    from pretrain_gpt import train_valid_test_datasets_provider

    args = get_args()
    if (
        args.rampup_batch_size
        or args.dataloader_type != "single"
        or (args.seed, args.train_iters, args.global_batch_size, args.seq_length)
        != (SEED, 55000, BATCH, 4096)
    ):
        raise ValueError("Expected the fixed Qwen3 R2 schedule and sequential sampler")
    train, valid, test = train_valid_test_datasets_provider(sizes, vp_stage)
    condition = os.environ["MARGIN_DATA"]
    if train is not None:
        cache = train.unique_description_hash
        train = install(train, condition)
        print_rank_0(f"ClimbMix {condition}: seed={SEED} samples={SAMPLES} cache={cache}")
    return train, valid, test


if __name__ == "__main__":
    from pretrain_gpt import main

    main(datasets)
