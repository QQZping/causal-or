import unittest

import numpy as np

from causal_or.causal import (
    IPWEstimator,
    balance_summary,
    overlap_histogram,
    smd_table,
    standardized_mean_difference,
    weighted_smd_table,
)
from tests._utils import confounded_linear


class TestSMD(unittest.TestCase):
    def test_known_value(self):
        a = np.array([2.0, 4.0, 6.0])
        b = np.array([1.0, 2.0, 3.0])
        # means 4 vs 2; vars 4 vs 1 -> pooled 2.5 -> sqrt 1.5811
        self.assertAlmostEqual(standardized_mean_difference(a, b), 2.0 / np.sqrt(2.5), places=10)
        self.assertEqual(standardized_mean_difference([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]), 0.0)
        with self.assertRaises(ValueError):
            standardized_mean_difference([1.0], [1.0, 2.0])

    def test_table_and_summary(self):
        X, T, _, _, _ = confounded_linear(n=3000, seed=100)
        rows = smd_table(X, T, names=["x0", "x1", "x2", "x3"])
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["covariate"], "x0")
        # x0 is strongly imbalanced by design (drives treatment assignment)
        self.assertGreater(abs(rows[0]["smd"]), 0.5)
        self.assertFalse(rows[0]["balanced"])
        self.assertTrue(rows[2]["balanced"])  # x2 not a confounder
        summary = balance_summary(X, T)
        self.assertGreater(summary["max_abs_smd"], 0.5)
        self.assertGreaterEqual(summary["n_imbalanced"], 1)
        self.assertFalse(summary["balanced"])
        self.assertEqual(summary["n_covariates"], 4)
        self.assertAlmostEqual(summary["max_abs_smd"], max(r["abs_smd"] for r in rows))
        # default names and 1-D input
        rows_default = smd_table(X[:, 0], T)
        self.assertEqual(rows_default[0]["covariate"], "x0")

    def test_weighted_table_reduces_imbalance(self):
        X, T, y, _, _ = confounded_linear(n=4000, seed=101)
        raw = smd_table(X, T, names=["x0", "x1", "x2", "x3"])
        ipw = IPWEstimator(trim=0.01, normalize=True).fit(X, T, y)
        w = np.where(T == 1, ipw.weights_treated_, ipw.weights_control_)
        weighted = weighted_smd_table(X, T, w, names=["x0", "x1", "x2", "x3"])
        self.assertLess(abs(weighted[0]["smd"]), abs(raw[0]["smd"]))
        self.assertLess(abs(weighted[0]["smd"]), 0.15)
        self.assertTrue(weighted[0]["balanced"])
        self.assertLessEqual(abs(weighted[1]["smd"]), abs(raw[1]["smd"]) + 0.05)

    def test_validation(self):
        X = np.random.default_rng(1).normal(size=(50, 2))
        T = np.r_[np.ones(25), np.zeros(25)]
        with self.assertRaises(ValueError):
            smd_table(X, T[:-1])
        with self.assertRaises(ValueError):
            smd_table(X, T, names=["a"])
        with self.assertRaises(ValueError):
            standardized_mean_difference([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            weighted_smd_table(X, T, -np.ones(50))
        with self.assertRaises(ValueError):
            weighted_smd_table(X, T, np.ones(49))
        with self.assertRaises(ValueError):
            weighted_smd_table(X[:3], T[:3], np.ones(3))  # arms too small
        # an arm with a single observation cannot have a variance
        with self.assertRaises(ValueError):
            smd_table(X, np.r_[np.ones(49), np.zeros(1)])


class TestOverlap(unittest.TestCase):
    def test_histogram(self):
        X, T, _, _, e_true = confounded_linear(n=2000, seed=102)
        hist = overlap_histogram(e_true, T, bins=10)
        self.assertEqual(len(hist["count_treated"]), 10)
        self.assertEqual(sum(hist["count_treated"]), int(T.sum()))
        self.assertEqual(sum(hist["count_control"]), int((1 - T).sum()))
        self.assertEqual(len(hist["bin_edges"]), 11)
        self.assertAlmostEqual(hist["bin_edges"][0], 0.0)
        self.assertAlmostEqual(hist["bin_edges"][-1], 1.0)
        self.assertEqual(len(hist["centers"]), 10)
        with self.assertRaises(ValueError):
            overlap_histogram(e_true[:-1], T)
        with self.assertRaises(ValueError):
            overlap_histogram(e_true, T, bins=0)


if __name__ == "__main__":
    unittest.main()
