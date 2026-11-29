"""Validation sets per topic group for the v1 data (ClimbMix v1 m1, 50B), from its tokenized validation files.

The v1 build tokenized every cluster's validation documents (val/cluster_XX/val) and, all 20 clusters shuffled
together, val_all/val: the validation set of R1/R2. This merges the cluster prefixes of each group of
configs/climbmix_groups_v1.json into one prefix per group. Nothing is re-tokenized, so the groups split val_all
exactly: the same documents with the same tokens. The token-weighted mean of the group losses is close to the
val_all loss but not equal to it, because Megatron packs the documents of each set into its own samples.

    python data_mixing/v1_val_groups.py --v1-root /fast/users/zhuangxinlin/megatron_data/llama3/climbmix_v1_m1

Writes, under --out (default <v1-root>/val_groups):
  <slug>/val.{bin,idx,json}   one Megatron prefix per group; the .json lists its clusters, docs, tokens, bytes
  valid_sets.tsv              "<name>\\t<prefix>" per line: all (= val_all) first, then all_<slug> per group.
                              ladder/train.sh reads it as VALID_SETS; the launchers set that with VAL_GROUPS=1.
The all_ prefix marks the groups as parts of val_all: the m1_200b mix names its own, disjoint group sets
(the tail of every cluster) by the bare slug.

Checked before anything is written:
  - the groups cover every reference cluster exactly once;
  - every cluster prefix has the reference number of validation documents (climbmix_v1_m1_reference.json);
  - val_all has the reference number of documents, and document by document (hashes of their tokens) the
    same documents as the 20 cluster prefixes together.
Then every written group is re-read and compared with its clusters. Seconds on a CPU (10M tokens per family);
running it again rewrites the outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from megatron.core.datasets.indexed_dataset import IndexedDataset, IndexedDatasetBuilder  # noqa: E402

DEFAULT_REFERENCE = HERE / "configs" / "climbmix_v1_m1_reference.json"
DEFAULT_GROUPS = HERE / "configs" / "climbmix_groups_v1.json"


def read_prefix(prefix: str) -> Dict:
    """Documents of a Megatron prefix as token hashes, plus its dtype and token count."""
    for ext in (".bin", ".idx"):
        if not os.path.isfile(prefix + ext):
            raise SystemExit(f"missing {prefix}{ext}")
    ds = IndexedDataset(prefix, mmap=True)
    bounds = ds.index.document_indices
    hashes = []
    for d in range(len(bounds) - 1):
        h = hashlib.blake2b(digest_size=16)
        for i in range(bounds[d], bounds[d + 1]):
            h.update(np.ascontiguousarray(ds[i]).tobytes())
        hashes.append(h.digest())
    stats_path = prefix + ".json"
    nbytes = None
    if os.path.isfile(stats_path):
        with open(stats_path) as f:
            nbytes = json.load(f).get("bytes")
    # dtype stays the numpy type (numpy.int32), as IndexedDatasetBuilder needs it (DType uses __name__)
    return {"prefix": prefix, "dtype": ds.index.dtype, "hashes": hashes, "docs": len(hashes),
            "tokens": int(ds.index.sequence_lengths.sum(dtype=np.int64)), "bytes": nbytes}


def check_groups(groups: List[Dict], clusters: List[int]) -> None:
    slugs = [g["slug"] for g in groups]
    if len(set(slugs)) != len(slugs):
        raise SystemExit(f"duplicate group slugs: {slugs}")
    covered = sorted(c for g in groups for c in g["clusters"])
    if covered != clusters:
        raise SystemExit(f"the groups must cover clusters {clusters} exactly once, they cover {covered}")


def write_group(prefix: Path, parts: List[Dict], dtype: type) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    bin_tmp, idx_tmp = f"{prefix}.bin.tmp", f"{prefix}.idx.tmp"
    builder = IndexedDatasetBuilder(bin_tmp, dtype=dtype)
    for part in parts:
        builder.add_index(part["prefix"])
    builder.finalize(idx_tmp)
    os.replace(bin_tmp, f"{prefix}.bin")
    os.replace(idx_tmp, f"{prefix}.idx")


def main(argv: Optional[List[str]] = None) -> Dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--v1-root", required=True, help="tokenized v1 data of one family (val/, val_all/ inside)")
    p.add_argument("--out", default="", help="output directory (default <v1-root>/val_groups)")
    p.add_argument("--reference", default=str(DEFAULT_REFERENCE))
    p.add_argument("--groups", default=str(DEFAULT_GROUPS))
    args = p.parse_args(argv)

    root = Path(args.v1_root).resolve()
    out = Path(args.out).resolve() if args.out else root / "val_groups"
    with open(args.reference) as f:
        ref = json.load(f)
    with open(args.groups) as f:
        groups = json.load(f)["groups"]
    clusters = sorted(int(c) for c in ref["clusters"])
    check_groups(groups, clusters)

    # ---- checks ---------------------------------------------------------------------------------
    problems = []
    parts = {}
    for c in clusters:
        parts[c] = read_prefix(str(root / "val" / f"cluster_{c:02d}" / "val"))
        want = ref["clusters"][str(c)]["val_docs"]
        if parts[c]["docs"] != want:
            problems.append(f"cluster {c}: {parts[c]['docs']} documents in {parts[c]['prefix']}, reference {want}")
    val_all = read_prefix(str(root / "val_all" / "val"))
    if val_all["docs"] != ref["val_all"]["docs"]:
        problems.append(f"val_all: {val_all['docs']} documents, reference {ref['val_all']['docs']}")
    dtypes = {np.dtype(x["dtype"]).name for x in [val_all, *parts.values()]}
    if len(dtypes) != 1:
        problems.append(f"the prefixes have different dtypes {sorted(dtypes)}: tokenized with different tokenizers?")
    in_all = Counter(val_all["hashes"])
    in_clusters = Counter(h for c in clusters for h in parts[c]["hashes"])
    if in_all != in_clusters:
        problems.append(f"val_all and the cluster prefixes hold different documents: "
                        f"{sum((in_all - in_clusters).values())} of val_all are in no cluster, "
                        f"{sum((in_clusters - in_all).values())} of the clusters are not in val_all")
    if problems:
        for msg in problems:
            print(f"[v1-val-groups] problem: {msg}", file=sys.stderr)
        raise SystemExit(f"{len(problems)} problem(s) in {root}; nothing written")
    dtype = val_all["dtype"]
    print(f"[v1-val-groups] {root}: val_all {val_all['docs']:,} docs, {val_all['tokens']:,} tokens = the "
          f"{len(clusters)} cluster prefixes, document by document", flush=True)

    # ---- write ----------------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in groups:
        prefix = out / g["slug"] / "val"
        members = [parts[c] for c in sorted(g["clusters"])]
        write_group(prefix, members, dtype)
        written = read_prefix(str(prefix))
        want = Counter(h for m in members for h in m["hashes"])
        if Counter(written["hashes"]) != want or written["tokens"] != sum(m["tokens"] for m in members):
            raise SystemExit(f"{prefix}: the written group differs from its clusters")
        nbytes = [m["bytes"] for m in members]
        stats = {"prefix": str(prefix), "group": g["slug"], "name": g.get("name", g["slug"]),
                 "clusters": sorted(g["clusters"]), "docs": written["docs"], "tokens": written["tokens"],
                 "bytes": sum(nbytes) if None not in nbytes else None,
                 "merged_from": [m["prefix"] for m in members], "part_of": val_all["prefix"]}
        with open(f"{prefix}.json", "w") as f:
            json.dump(stats, f, indent=1)
        rows.append(stats)

    sets = [("all", val_all["prefix"])] + [(f"all_{r['group']}", r["prefix"]) for r in rows]
    tsv = out / "valid_sets.tsv"
    with open(f"{tsv}.tmp", "w") as f:
        f.writelines(f"{name}\t{prefix}\n" for name, prefix in sets)
    os.replace(f"{tsv}.tmp", tsv)

    print(f" {'set':<22} {'clusters':<14} {'docs':>7} {'tokens':>11} {'share%':>7}")
    for r in rows:
        print(f" all_{r['group']:<18} {','.join(map(str, r['clusters'])):<14} {r['docs']:>7,} {r['tokens']:>11,} "
              f"{100 * r['tokens'] / val_all['tokens']:>7.2f}")
    print(f"[v1-val-groups] wrote {len(rows)} groups and {tsv}")
    print("Train with VAL_GROUPS=1 (ladder/launch/slurm.sbatch, cloud.sh), or VALID_SETS=" + str(tsv))
    return {"out": str(out), "tsv": str(tsv), "groups": rows, "val_all": {k: val_all[k] for k in ("docs", "tokens")}}


if __name__ == "__main__":
    main()
