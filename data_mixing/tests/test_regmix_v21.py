"""CPU checks of v2.1 staging, exposure, schedule replay and grouped regression."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import regmix_v21 as v
import regmix_v21_fit as fit
import regmix_v21_index as index
import regmix_v21_pool as pool


def fixture(root, budget):
    """Small synthetic rows in the same inventory proportions as the real pool."""
    records, sizes = {}, []
    for i in v.IDS:
        c = v.SPEC["clusters"][i]
        n = round(budget * c["tokens"] / v.BUDGET)
        old = round(budget * c["v1_tokens"] / v.BUDGET)
        lens = np.array([1] * old + [1] * (n - old), dtype=np.int32)
        records[i] = dict(
            docs=len(lens), old_docs=old, tokens=n, old_tokens=old, source_tokens=c["tokens"]
        )
        sizes.append(lens)
    lengths = np.concatenate(sizes)
    valid = "all local\n"
    (root / "valid_sets.tsv").write_text(valid)
    meta = dict(
        identity=dict(
            budget=budget,
            version=1,
            spec=v.digest(v.SPEC),
            reference=v.digest(v.REF),
            validation=v.digest(valid),
        ),
        clusters=records,
    )
    (root / "pool.json").write_text(json.dumps(meta))
    (root / "train.bin").write_bytes(np.arange(len(lengths), dtype=np.int32).tobytes())
    (root / "train.idx").write_bytes(b"".join(pool.pt.idx_parts(lengths, "int32")))
    return meta, lengths


class TestV21(unittest.TestCase):
    def test_stage_resume_and_collect(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d).resolve()
            src, dest = base / "source", base / "pool"
            src.mkdir()
            domains = dict(
                plan_fingerprint=v.SPEC["pool_plan_fingerprint"],
                tokenizer=dict(eos=["eos", 128001], vocab_size=128256, dtype="int32"),
                clusters={},
                val={"all": {"prefix": "val_all/val"}},
            )
            source_lengths = np.full(160, 2, dtype=np.int32)
            (src / "data.idx").write_bytes(b"".join(pool.pt.idx_parts(source_lengths, "int32")))
            (src / "data.bin").write_bytes(np.arange(320, dtype=np.int32).tobytes())
            for i in v.IDS:
                domains["clusters"][i] = dict(
                    docs=160, tokens=320, shards=[dict(prefix="data", docs=160, tokens=320)]
                )
            (src / "domains.json").write_text(json.dumps(domains))
            names = ["all", *v.TOPICS, *[f"c{int(i):02}" for i in v.IDS]]
            for rel in [
                "val_all/val",
                *["val_fast/" + g for g in v.TOPICS],
                *[f"val/cluster_{int(i):02}/val" for i in v.IDS],
            ]:
                (src / rel).parent.mkdir(parents=True, exist_ok=True)
                for ext in (".bin", ".idx"):
                    (src / (rel + ext)).write_bytes(b"val")
            spec = {
                **v.SPEC,
                "clusters": {i: dict(tokens=320, docs=160, v1_tokens=16) for i in v.IDS},
            }
            ref = {i: {**v.REF[i], "train_docs_50B": 8} for i in v.IDS}
            run = next(v.experiments(v.DESIGN, ["A"], "proxy"))
            with (
                patch.dict(v.REF, ref),
                patch.dict(v.SPEC, spec),
                patch.object(pool, "BUDGET", 4096),
                patch.object(pool.storage, "free_bytes", return_value=200_000_000_000),
                patch.dict(v.SCALES, proxy=(4096, 1, "6e-3")),
            ):
                meta, _ = pool.stage(str(src), dest, src, src, 2, 4096)
                self.assertEqual(meta, pool.stage(str(src), dest, src, src, 2, 4096)[0])
                self.assertEqual(
                    (dest / "train.bin").read_bytes(), (src / "data.bin").read_bytes() * 20
                )
                v.prepare(dest, [run], 4096, base / "test.jsonl")
                directory = base / "runs" / ("mix_" + run["name"])
                directory.mkdir(parents=True)
                (directory / "DONE").touch()
                (directory / "v21_id").write_text(v.plan_identity(run, dest, meta))
                (base / (directory.name + ".out")).write_text(
                    f"== run {directory}, mode stable (main)\n"
                    + "".join(
                        f"validation-{k} loss at iteration 1 | lm loss value: {j}.0\n"
                        for j, k in enumerate(names)
                    )
                )
                result = v.collect(dest, [run], "proxy", base / "new", base, ab_logs=base)[0]
                self.assertEqual(result["all"], 0.0)
                self.assertAlmostEqual(result["group"], 4.5)
                self.assertAlmostEqual(
                    result["m1"], sum((8 + int(i)) * v.REF[i]["weight"] for i in v.IDS)
                )

    def test_shard_cut(self):
        with tempfile.TemporaryDirectory() as d:
            shards = []
            for name in ("a", "b"):
                sizes = np.array([3, 5, 7, 11, 13], dtype=np.int32)
                (Path(d) / (name + ".idx")).write_bytes(b"".join(pool.pt.idx_parts(sizes, "int32")))
                (Path(d) / (name + ".bin")).write_bytes(bytes(4 * sum(sizes)))
                shards.append(dict(prefix=name, docs=5, tokens=39))
            cluster = dict(shards=shards, docs=10)
            sizes, old, spans, ranges = pool.sample_cluster(d, cluster, 7, 47, 1.0, 42)
            self.assertEqual(old, 7)
            self.assertEqual(ranges, [["a", 0, 5], ["b", 0, 2], ["b", 2, 5]])
            self.assertEqual(sum(s[2] for s in spans), 4 * sizes.sum())
            with self.assertRaises(ValueError):
                pool.sample_cluster(d, cluster, 7, 46, 1.0, 42)

    def test_replay_and_gpt_boundaries(self):
        lengths = np.array([3, 6, 5, 2, 4, 8, 9, 5, 6, 3, 4], dtype=np.int32)
        clusters = {
            "1": dict(docs=4, old_docs=2, old_tokens=9, tokens=16, source_tokens=16),
            "2": dict(docs=7, old_docs=1, old_tokens=4, tokens=39, source_tokens=39),
        }
        quota = {"1": 32, "2": 16}
        docs, stats = index.schedule(lengths, clusters, quota, 48, 7)
        np.testing.assert_array_equal(docs, index.schedule(lengths, clusters, quota, 48, 7)[0])
        repeated = docs[docs < 4]
        self.assertEqual(sorted(repeated[:4]), list(range(4)))
        np.testing.assert_array_equal(repeated[:4], repeated[4:])
        self.assertEqual(stats["1"]["repeat_tokens"], 16)
        self.assertIn(4, docs)
        self.assertEqual(sum(c["tokens"] for c in stats.values()), 48)
        cuts = index.sample_index(lengths, docs, 48, 4)
        positions = np.r_[0, np.cumsum(lengths[docs])]
        np.testing.assert_array_equal(positions[cuts[:, 0]] + cuts[:, 1], np.arange(0, 49, 4))
        self.assertTrue((cuts[:, 1] < lengths[docs[cuts[:, 0]]]).all())

    def test_prepared_plans(self):
        runs = list(v.experiments(v.DESIGN, ["A", "B"], "proxy"))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            budget = 32768
            meta, lengths = fixture(root, budget)
            v.prepare(root, runs, budget, root / "runs.jsonl")
            for run in runs:
                ident = v.plan_identity(run, root, meta)
                info = v.check(root, run["name"], ident, budget, run["seed"])
                folder = root / "plans" / run["name"]
                ds = SimpleNamespace(
                    dataset_path=root / "train",
                    dataset=SimpleNamespace(sequence_lengths=lengths),
                    config=SimpleNamespace(
                        add_extra_token_to_sequence=True, defer_npy_index_mmap=False
                    ),
                )
                index.install(ds, folder, budget, v.LENGTH, run["seed"])
                self.assertEqual(len(ds.shuffle_index), 8)
                ids = ds.document_index[:-1]
                self.assertEqual(len(ids), budget)
                expected = sum(c["repeat_tokens"] for c in info["clusters"].values())
                self.assertEqual(len(ids) - len(np.unique(ids)), expected)
                start = 0
                for i, c in meta["clusters"].items():
                    subset = ids[(ids >= start) & (ids < start + c["docs"])]
                    self.assertEqual(len(subset), info["clusters"][i]["tokens"])
                    self.assertEqual(
                        np.unique(subset[subset < start + c["old_docs"]]).size, c["old_docs"]
                    )
                    start += c["docs"]
            with self.assertRaises(ValueError):
                v.check(root, run["name"], ident, budget, run["seed"] + 1)
            with (folder / "documents.npy").open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"\xff")
            with self.assertRaises(ValueError):
                v.check(root, run["name"], ident, budget, run["seed"])

    def regression_rows(self):
        rows = list(v.experiments(v.DESIGN, ["A", "B"], "proxy"))
        for r in rows:
            r["actual"] = {i: n / v.BUDGET for i, n in r["quotas"].items()}
            r["repeat"] = v.replay(r["quotas"]) / v.BUDGET
            r["bench_items"] = "test"
            for metric in fit.TARGETS:
                r[metric] = 3.0 + r["actual"]["6"] + r["repeat"]
        return rows

    def test_grouped_fit(self):
        rows = self.regression_rows()
        folds = fit.folds(rows)
        np.testing.assert_array_equal(folds[:8], folds[-8:])
        np.testing.assert_array_equal(folds[32:56:2], folds[33:56:2])
        result = fit.propose(rows, 512, 8)
        self.assertLess(result["cv"]["all"]["selected"]["rmse"], 0.02)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "next.csv"
            with path.open("w") as f:
                writer = csv.DictWriter(f, ["stage", "recipe", "seed"] + v.IDS)
                writer.writeheader()
                for item in result["candidates"]:
                    writer.writerow(
                        dict(stage="C", recipe=item["recipe"], seed=1234, **item["quotas"])
                    )
            self.assertEqual(len(list(v.experiments(path, ["C"], "proxy"))), 8)

    def test_stage_c_requires_matched_ab(self):
        rows = self.regression_rows()
        with self.assertRaisesRegex(ValueError, "full A/B"):
            fit.propose(rows[:-1], 20000, 32, stage_c=True)
        rows[0]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "unexpected A/B"):
            fit.propose(rows, 20000, 32, stage_c=True)

    def test_stage_c_selection(self):
        rows = self.regression_rows()
        result = fit.propose(rows, 20000, 32, stage_c=True)
        self.assertEqual(result["searched"], 20000)
        picks = result["candidates"]
        self.assertEqual(len(picks), 32)
        self.assertEqual(sum(r["tv_m1"] <= 0.08 for r in picks), 16)
        self.assertGreaterEqual(sum(r["repeat"] <= 0.10 for r in picks[:16]), 4)
        prior = [r["quotas"] for r in rows]
        for r in picks:
            delta = r["predicted_delta"]
            self.assertIn("choice9", delta)
            self.assertLessEqual(delta["all"], result["cv"]["all"]["selected"]["rmse"])
            q = r["quotas"]
            self.assertEqual(sum(q.values()), v.BUDGET)
            for other in prior:
                tv = sum(abs(q[i] - other[i]) for i in v.IDS) / (2 * v.BUDGET)
                self.assertGreaterEqual(tv, 0.025)
            prior.append(q)


if __name__ == "__main__":
    unittest.main()
