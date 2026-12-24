import unittest

import numpy as np
from scipy import stats

from causal_or.causal import (
    RosenbaumResult,
    e_value_rr,
    e_value_standardized,
    minimum_detectable_bias,
    rosenbaum_bounds,
)


class TestEValue(unittest.TestCase):
    def test_e_value_rr(self):
        self.assertEqual(e_value_rr(1.0), 1.0)
        self.assertAlmostEqual(e_value_rr(2.0), 2.0 + np.sqrt(2.0), places=10)
        # symmetric for protective effects
        self.assertAlmostEqual(e_value_rr(0.5), e_value_rr(2.0), places=10)
        self.assertAlmostEqual(e_value_rr(1.5), 1.5 + np.sqrt(1.5 * 0.5), places=10)
        with self.assertRaises(ValueError):
            e_value_rr(0.0)
        with self.assertRaises(ValueError):
            e_value_rr(-1.2)

    def test_standardized(self):
        d = 0.3
        rr = float(np.exp(0.91 * d))
        expected = rr + np.sqrt(rr * (rr - 1.0))
        out = e_value_standardized(d)
        self.assertAlmostEqual(out["e_point"], expected, places=10)
        self.assertNotIn("e_ci", out)
        # negative d gives the same E-value as |d|
        self.assertAlmostEqual(e_value_standardized(-0.3)["e_point"], out["e_point"], places=10)
        # confidence limit closer to the null has a smaller E-value
        out_ci = e_value_standardized(0.3, se=0.05)
        self.assertLess(out_ci["e_ci"], out_ci["e_point"])
        self.assertGreater(out_ci["e_ci"], 1.0)
        # CI crossing zero -> E-value for the limit is 1
        crossing = e_value_standardized(0.1, se=0.2)
        self.assertEqual(crossing["e_ci"], 1.0)
        self.assertAlmostEqual(e_value_standardized(0.0)["e_point"], 1.0)
        with self.assertRaises(ValueError):
            e_value_standardized(float("nan"))
        with self.assertRaises(ValueError):
            e_value_standardized(0.2, se=-0.1)


class TestRosenbaum(unittest.TestCase):
    def test_strong_effect_is_robust(self):
        rng = np.random.default_rng(0)
        diffs = rng.normal(loc=1.0, scale=0.8, size=60)
        diffs = np.where(np.abs(diffs) < 0.05, 0.05, diffs)  # avoid ties
        res = rosenbaum_bounds(diffs)
        self.assertIsInstance(res, RosenbaumResult)
        self.assertEqual(res.n_pairs, 60)
        self.assertEqual(res.n_positive, int(np.sum(diffs > 0)))
        self.assertEqual(len(res.gammas), len(res.p_upper))
        # p-values are non-decreasing in Gamma
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(res.p_upper, res.p_upper[1:])))
        self.assertLess(res.p_upper[0], 1e-4)
        self.assertIsNotNone(res.gamma_critical)
        self.assertGreater(res.gamma_critical, 1.3)
        self.assertIn("Rosenbaum bounds", res.summary())
        # analytic check at Gamma=1 equals the sign-test p-value
        self.assertAlmostEqual(res.p_upper[0], float(stats.binom.sf(res.n_positive - 1, res.n_pairs, 0.5)))

    def test_weak_effect_not_robust(self):
        diffs = np.array([1.0] * 26 + [-1.0] * 24)
        res = rosenbaum_bounds(diffs, gammas=[1.0, 1.2, 1.5])
        self.assertGreater(res.p_upper[0], 0.05)
        self.assertIsNone(res.gamma_critical)
        self.assertIn("not significant", res.summary())
        # ties are dropped from the sign test
        res2 = rosenbaum_bounds(np.r_[diffs, np.zeros(10)], gammas=[1.0])
        self.assertEqual(res2.n_pairs, 50)

    def test_validation(self):
        with self.assertRaises(ValueError):
            rosenbaum_bounds([1.0])
        with self.assertRaises(ValueError):
            rosenbaum_bounds(np.zeros(10))
        with self.assertRaises(ValueError):
            rosenbaum_bounds([1.0, 2.0, 3.0], gammas=[0.5])
        with self.assertRaises(ValueError):
            rosenbaum_bounds([1.0, 2.0, 3.0], alpha=1.5)


class TestDetectableBias(unittest.TestCase):
    def test_values(self):
        z = float(stats.norm.ppf(0.975))
        self.assertAlmostEqual(minimum_detectable_bias(0.5, 0.1), 0.5 - z * 0.1, places=10)
        self.assertEqual(minimum_detectable_bias(0.1, 0.1), 0.0)
        self.assertEqual(minimum_detectable_bias(-0.5, 0.1), 0.5 - z * 0.1)
        with self.assertRaises(ValueError):
            minimum_detectable_bias(0.5, -0.1)


if __name__ == "__main__":
    unittest.main()
