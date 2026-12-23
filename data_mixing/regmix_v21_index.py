"""Build a compact GPT document schedule for a static, inventory-constrained RegMix run."""

import json
from pathlib import Path

import numpy as np


def schedule(lengths, clusters, quotas, tokens, seed):
    """Whole-document selection, then weighted interleaving by relative token progress.

    Keep every sampled v1 document on pass one. The same seeded permutation on subsequent
    passes separates copies by one full cluster pass. Use a fresh suffix for rounding and
    the GPT lookahead; the final partial document is always new.
    """
    docs, times, stats = [], [], {}
    offset = used = 0
    remaining = None
    total = sum(quotas.values())
    if (
        set(quotas) != set(clusters)
        or total <= 0
        or len(lengths) != sum(c["docs"] for c in clusters.values())
    ):
        raise ValueError("incompatible clusters, lengths or quotas")
    order = sorted(clusters, key=int)
    # Allocate the largest unused reserve last to absorb rounding on the v1 boundary.
    reserve = max(order, key=lambda i: clusters[i]["tokens"] - tokens * quotas[i] / total)
    starts = {}
    for i in order:
        starts[i] = offset
        offset += clusters[i]["docs"]
    for i in [k for k in order if k != reserve] + [reserve]:
        c = clusters[i]
        start = starts[i]
        ids = np.arange(start, start + c["docs"], dtype=np.int32)
        old, fresh = np.split(ids, [c["old_docs"]])
        if (
            not len(old)
            or not len(fresh)
            or lengths[old].sum() != c["old_tokens"]
            or lengths[ids].sum() != c["tokens"]
        ):
            raise ValueError(f"invalid c{i} boundaries")
        # Membership is independent of initialization and training shuffle seed.
        np.random.default_rng([210, int(i)]).shuffle(fresh)
        goal = round(tokens * quotas[i] / total)
        if i == reserve:
            goal = tokens - used
            if goal < c["old_tokens"] or goal >= c["tokens"]:
                raise ValueError("no unused cluster large enough for rounding and GPT lookahead")
        # At an exact inventory cap avoid replay caused solely by staging whole documents.
        pass_limit = (quotas[i] + c["source_tokens"] - 1) // c["source_tokens"]
        request = min(pass_limit * c["tokens"], goal)
        k = np.searchsorted(
            np.cumsum(lengths[fresh], dtype=np.int64), request - c["old_tokens"], side="right"
        )
        first = np.concatenate([old, fresh[:k]])
        np.random.default_rng([seed, int(i)]).shuffle(first)
        unique = int(lengths[first].sum())
        if i == reserve:
            remaining = fresh[k:]
        passes, extra = divmod(request, unique) if k == len(fresh) else (1, 0)
        last = np.searchsorted(np.cumsum(lengths[first], dtype=np.int64), extra, side="right")
        selected = np.concatenate([np.tile(first, passes), first[:last]])
        sizes = lengths[selected]
        ends = np.cumsum(sizes, dtype=np.int64)
        count = int(ends[-1])
        used += count
        docs.append(selected)
        times.append((ends - 0.5 * sizes) / count)
        stats[i] = dict(
            tokens=count,
            old_tokens=c["old_tokens"],
            repeat_tokens=count - unique,
            unique_docs=len(first),
            docs=len(selected),
            available=c["tokens"],
        )
    merged = np.concatenate(docs)[np.argsort(np.concatenate(times), kind="stable")]
    if (
        used > tokens
        or remaining is None
        or not len(remaining)
        or lengths[remaining[0]] <= tokens - used
    ):
        raise ValueError("invalid rounding remainder")
    stats[reserve]["tokens"] += tokens - used
    if used < tokens:
        stats[reserve]["unique_docs"] += 1
        stats[reserve]["docs"] += 1
    return np.append(merged, remaining[0]), stats


def sample_index(lengths, documents, tokens, seq_length):
    """Offsets for GPTDataset with one lookahead token and sequential sample indices."""
    ends = np.cumsum(lengths[documents], dtype=np.int64)
    if tokens % seq_length or ends[-1] <= tokens or (len(ends) > 1 and ends[-2] > tokens):
        raise ValueError("schedule must end with the document containing the GPT lookahead")
    cuts = np.arange(0, tokens + 1, seq_length, dtype=np.int64)
    rows = np.searchsorted(ends, cuts, side="right")
    return np.column_stack([rows, cuts - np.r_[0, ends][rows]])


def install(dataset, directory, tokens, seq_length, seed):
    """Replace only this GPTDataset instance's training order, never its shared cache."""
    directory = Path(directory)
    info = json.loads((directory / "plan.json").read_text())
    if (
        Path(dataset.dataset_path).resolve() != Path(info["prefix"]).resolve()
        or tokens != info["tokens"]
        or seed != info["seed"]
        or seq_length != info["seq_length"]
        or not dataset.config.add_extra_token_to_sequence
        or dataset.config.defer_npy_index_mmap
    ):
        raise ValueError("training configuration differs from RegMix v2.1 plan")
    documents = np.load(directory / "documents.npy", mmap_mode="r", allow_pickle=False)
    dataset.document_index = documents
    dataset.sample_index = sample_index(
        dataset.dataset.sequence_lengths, documents, tokens, seq_length
    )
    dataset.shuffle_index = np.arange(tokens // seq_length, dtype=np.int64)
