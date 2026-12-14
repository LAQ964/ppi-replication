"""Unit tests for identities used by the paired estimators."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import common
from examples import diag
from gains import gain


class RegressionTests(unittest.TestCase):
    def test_included_pools(self):
        for name in [
            "bank",
            "pulsar",
            "galaxy",
            "web-hgb",
            "bike",
            "material",
            "power",
            "wine",
            "insurance",
        ]:
            d = common.arrays(name)
            self.assertEqual(len(d["y"]), common.MANIFEST[name]["rows"])
            self.assertTrue(all(np.isfinite(x).all() for x in d.values()))

    def test_bank(self):
        y, f = common.load("bank")
        i = np.random.default_rng(20261214).integers(y.size, size=400)
        v, lo, hi, valid = gain(y[i], f[i])
        self.assertTrue(valid)
        np.testing.assert_allclose(
            [v, lo, hi],
            [0.09404160603570921, 0.042378375111622346, 0.1429176302383245],
            atol=1e-10,
        )
        for eta in [0.0, 0.1]:
            d, l, h, _ = diag(y[i], f[i], 6400, eta)
            rhs = (
                (1 - eta) ** 2 * y[i].var(ddof=1)
                - (y[i] - f[i]).var(ddof=1)
                - f[i].var(ddof=1) / 16
            )
            self.assertAlmostEqual(d, rhs)
            self.assertTrue(l < d < h)

    def test_scale_and_degenerate_gain(self):
        y = np.arange(6, dtype=float)
        f = np.array([1, 0, 2, 3, 1, 4.0])
        np.testing.assert_allclose(
            gain(y, f)[:3], gain(y * 3 + 2, f * 3 - 5)[:3], atol=1e-12
        )
        self.assertFalse(gain(y * 0, f)[-1])

    def test_selection_decomposition(self):
        rng = np.random.default_rng(19)
        a, c, d = rng.integers(0, 2, (3, 200))
        sel = np.where(a, c, d).mean()
        lottery = a.mean() * c.mean() + (1 - a.mean()) * d.mean()
        self.assertAlmostEqual(sel - lottery, np.mean((a - a.mean()) * (c - d)))

    def test_diagnostic_variance(self):
        y, f = common.load("pulsar")
        y, f = y[:800].reshape(10, 80), f[:800].reshape(10, 80)
        ci, ok = common.diagnostic(y, f, 80, 1280)
        d, l, h, se = diag(y, f, 1280)
        np.testing.assert_allclose(ci, np.column_stack((d, l, h)), atol=1e-14)
        np.testing.assert_array_equal(ok, se > 0)


if __name__ == "__main__":
    unittest.main()
