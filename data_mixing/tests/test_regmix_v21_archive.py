"""Verify publication, interruption and safe local cleanup with a local object-store fixture."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import regmix_v21_archive as a


class TestArchive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.run_dir = base / "mix_v21_trial"
        self.plan = base / "plan"
        self.root = str(base / "objects")
        self.log = base / "log"
        self.log.write_text("loss")
        self.plan.mkdir()
        (self.plan / "plan.json").write_text(
            json.dumps(dict(identity="test", run=dict(name="v21_trial")))
        )
        (self.plan / "documents.npy").write_bytes(b"index")
        for name in ["hf", "tb", "data_cache", "ckpt"]:
            (self.run_dir / name).mkdir(parents=True)
        self.model = self.run_dir / "hf/model.safetensors"
        self.model.write_bytes(b"test-model")
        (self.run_dir / "tb/events").write_bytes(b"event")
        (self.run_dir / "v21_id").write_text("test")
        (self.run_dir / "bench.json").write_text("{}")

    def publish(self):
        a.archive(self.run_dir, self.plan, self.log, self.root)

    def test_release_verified_only(self):
        self.publish()
        self.publish()
        prefix = Path(json.loads((self.run_dir / "oss.json").read_text())["prefix"])
        self.assertEqual((prefix / "hf/model.safetensors").read_bytes(), b"test-model")
        with self.assertRaises(ValueError):
            a.release(self.run_dir)
        (self.run_dir / "DONE").touch()
        self.model.write_bytes(b"changed")
        with self.assertRaises(IOError):
            a.release(self.run_dir)
        self.assertTrue(self.model.exists())
        self.model.write_bytes(b"test-model")
        a.release(self.run_dir)
        self.assertFalse(self.model.exists())
        self.assertFalse((self.run_dir / "data_cache").exists())
        self.assertTrue((self.run_dir / "bench.json").exists())
        self.assertTrue((self.run_dir / "ckpt").exists())

    def test_failed_readback_preserves_local(self):
        with patch.object(a, "matches", return_value=False), self.assertRaises(IOError):
            self.publish()
        self.assertTrue(self.model.exists())
        self.assertFalse((self.run_dir / "oss.json").exists())
        self.assertFalse(list(Path(self.root).rglob("_VERIFIED.json")))
