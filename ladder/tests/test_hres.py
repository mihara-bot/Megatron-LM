"""CPU checks for column orientation, winner collisions and exact token agreement."""

import unittest

import torch

from ladder.DAHC.dense.hres import HRes
from ladder.DAHC.dense.hres_report import site_metrics


def observe(h):
    probe = HRes(1, h.size(-1), "cpu")
    for batch in h.split(3):
        probe.read(0, None, None, batch)
    out = probe.finish(len(h))
    return out, site_metrics(out["mean"][0], out["counts"][0], out["sharp_counts"][0])


class TestHRes(unittest.TestCase):
    def test_cycle(self):
        # Each destination j takes source (j+1) mod 3.
        h = torch.eye(3)[:, [1, 2, 0]]
        out, r = observe(h.repeat(5, 1, 1))
        self.assertEqual(r["permutation"], "120")
        self.assertTrue(r["near"])
        self.assertEqual(r["res_diag_mass"], 0)
        self.assertEqual(out["res_effective_streams"], [1])

    def test_valid_does_not_imply_shared(self):
        h = torch.eye(4).repeat(10, 1, 1)
        h[-1] = torch.eye(4).roll(1, 0)
        out, r = observe(h)
        self.assertEqual(r["res_perm_valid"], 1)
        self.assertEqual(r["token_sharp90"], 1)
        self.assertEqual(r["token_fixed90"], 0.9)
        self.assertAlmostEqual(r["agreement_low"], 0.6)
        self.assertAlmostEqual(r["agreement_exact"], 0.9)
        self.assertFalse(r["shared"])
        self.assertGreater(r["mean_effective"], out["res_effective_streams"][0])

    def test_uniform_and_soft(self):
        u = torch.full((1, 4, 4), 0.25)
        out, r = observe(u)
        self.assertEqual(r["permutation"], "-")
        self.assertEqual(r["res_perm_valid"], 0)
        self.assertEqual(out["tie_fraction"], [1])
        self.assertFalse(r["shared"])
        self.assertEqual(r["sharpness"], 0.25)
        self.assertEqual(r["q"], 0.25)
        _, soft = observe((u + torch.eye(4)) / 2)
        self.assertEqual(soft["token_sharp90"], 0)
        self.assertTrue(soft["shared"])
        self.assertFalse(soft["near"])

    def test_incomplete_observer(self):
        obs = HRes(2, 3, "cpu")
        obs.read(0, None, None, torch.eye(3))
        with self.assertRaises(ValueError):
            obs.finish(1)
