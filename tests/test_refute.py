import unittest

import numpy as np

from causal_or.causal import (
    AIPWEstimator,
    RefutationResult,
    refute_placebo_outcome,
    refute_placebo_treatment,
    refute_random_confounder,
    refute_subset,
    run_refutations,
    summarize_refutations,
)
from tests._utils import confounded_linear


def _factory():
    return AIPWEstimator(estimand="ATE")


class TestRefutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.T, cls.y, cls.tau, _ = confounded_linear(n=2500, seed=90)

    def test_placebo_treatment_passes_for_real_effect(self):
        res = refute_placebo_treatment(_factory, self.X, self.T, self.y, n_perm=15, seed=1)
        self.assertIsInstance(res, RefutationResult)
        self.assertAlmostEqual(res.estimate_original, self.tau, delta=0.2)
        self.assertLess(abs(res.estimate_refuted), 0.15)
        self.assertTrue(res.passed)
        self.assertGreater(res.p_value, 0.05)
        self.assertAlmostEqual(res.p_value, 1.0 / 16.0)
        self.assertEqual(res.name, "placebo_treatment")
        self.assertIn("PASS", res.summary())

    def test_placebo_outcome(self):
        res = refute_placebo_outcome(_factory, self.X, self.T, self.y, n_perm=15, seed=2)
        self.assertTrue(res.passed)
        self.assertLess(abs(res.estimate_refuted), 0.15)
        self.assertGreater(res.p_value, 0.05)

    def test_random_confounder_pass_and_fail(self):
        relaxed = refute_random_confounder(_factory, self.X, self.T, self.y, n_sim=5, seed=3, tolerance=0.6)
        self.assertTrue(relaxed.passed)
        self.assertLess(relaxed.detail["mean_rel_change"], 0.6)
        strict = refute_random_confounder(_factory, self.X, self.T, self.y, n_sim=5, seed=3, tolerance=1e-5)
        self.assertFalse(strict.passed)
        self.assertIn("FAIL", strict.summary())

    def test_subset_stability(self):
        res = refute_subset(_factory, self.X, self.T, self.y, fraction=0.8, n_rep=5, seed=4, tolerance=0.5)
        self.assertTrue(res.passed)
        self.assertEqual(res.detail["n_rep"], 5)
        self.assertLess(res.detail["min"], res.detail["max"])
        strict = refute_subset(_factory, self.X, self.T, self.y, fraction=0.8, n_rep=3, seed=4, tolerance=0.001)
        self.assertFalse(strict.passed)

    def test_battery_and_summary(self):
        results = run_refutations(_factory, self.X, self.T, self.y, n_perm=9, n_rep=4, seed=5)
        self.assertEqual([r.name for r in results],
                         ["placebo_treatment", "placebo_outcome", "random_confounder", "subset_stability"])
        self.assertTrue(all(r.passed for r in results))
        text = summarize_refutations(results)
        self.assertIn("Refutation report", text)
        self.assertIn("4/4 checks passed", text)
        self.assertEqual(text.count("PASS"), 4)

    def test_validation(self):
        with self.assertRaises(ValueError):
            refute_placebo_treatment(_factory, self.X, self.T, self.y, n_perm=0)
        with self.assertRaises(ValueError):
            refute_placebo_outcome(_factory, self.X, self.T, self.y, n_perm=0)
        with self.assertRaises(ValueError):
            refute_random_confounder(_factory, self.X, self.T, self.y, n_sim=0)
        with self.assertRaises(ValueError):
            refute_subset(_factory, self.X, self.T, self.y, fraction=0.1)
        with self.assertRaises(ValueError):
            refute_subset(_factory, self.X, self.T, self.y[:-1], n_rep=2)


if __name__ == "__main__":
    unittest.main()
