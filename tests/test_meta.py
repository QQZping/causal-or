import unittest

import numpy as np

from causal_or.causal import (
    cohens_d_from_means,
    egger_test,
    leave_one_out,
    odds_ratio_2x2,
    pool_effects,
    risk_ratio_2x2,
)


class TestPooling(unittest.TestCase):
    def test_fixed_effect_exact(self):
        res = pool_effects([0.1, 0.2], ses=[0.1, 0.2], method="fixed")
        # weights 100 and 25
        self.assertAlmostEqual(res.estimate, (100 * 0.1 + 25 * 0.2) / 125.0)
        self.assertAlmostEqual(res.se, 1.0 / np.sqrt(125.0))
        self.assertEqual(res.tau2, 0.0)
        self.assertEqual(res.k, 2)
        self.assertAlmostEqual(float(res.weights.sum()), 1.0)
        self.assertLess(res.ci_low, res.estimate)
        self.assertGreater(res.ci_high, res.estimate)
        self.assertIn("Meta-analysis", res.summary())

    def test_heterogeneity_random_effects(self):
        effects = np.array([0.1, 0.5, 0.9, 0.2, 0.7])
        ses = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
        fixed = pool_effects(effects, ses=ses, method="fixed")
        rand = pool_effects(effects, ses=ses, method="random")
        self.assertGreater(rand.tau2, 0.0)
        self.assertGreater(rand.i2, 0.5)
        self.assertLess(rand.q_p_value, 0.05)
        self.assertGreater(rand.se, fixed.se)
        self.assertGreater(rand.ci_high - rand.ci_low, fixed.ci_high - fixed.ci_low)
        self.assertAlmostEqual(rand.i2, (rand.q - 4) / rand.q, places=10)
        self.assertAlmostEqual(fixed.q, rand.q, places=12)

    def test_homogeneous_equals_fixed(self):
        effects = np.array([0.50, 0.52, 0.48, 0.51])
        ses = np.array([0.05, 0.05, 0.05, 0.05])
        fixed = pool_effects(effects, ses=ses, method="fixed")
        rand = pool_effects(effects, ses=ses, method="random")
        self.assertEqual(rand.tau2, 0.0)
        self.assertAlmostEqual(rand.estimate, fixed.estimate, places=12)
        self.assertAlmostEqual(rand.se, fixed.se, places=12)
        self.assertGreater(fixed.q_p_value, 0.5)

    def test_variances_argument_and_validation(self):
        a = pool_effects([0.1, 0.2], variances=[0.01, 0.04], method="fixed")
        b = pool_effects([0.1, 0.2], ses=[0.1, 0.2], method="fixed")
        self.assertAlmostEqual(a.estimate, b.estimate)
        with self.assertRaises(ValueError):
            pool_effects([0.1], ses=[0.1])
        with self.assertRaises(ValueError):
            pool_effects([0.1, 0.2])
        with self.assertRaises(ValueError):
            pool_effects([0.1, 0.2], ses=[0.1, 0.0])
        with self.assertRaises(ValueError):
            pool_effects([0.1, 0.2], ses=[0.1, 0.1], method="magic")
        with self.assertRaises(ValueError):
            pool_effects([0.1, 0.2], ses=[0.1, 0.1], alpha=1.0)
        with self.assertRaises(ValueError):
            pool_effects([np.nan, 0.2], ses=[0.1, 0.1])


class TestEggerAndInfluence(unittest.TestCase):
    def test_symmetric_funnel_not_significant(self):
        rng = np.random.default_rng(0)
        k = 24
        ses = np.linspace(0.05, 0.4, k)
        effects = rng.normal(0.3, 1.0, size=k) * ses + 0.3
        res = egger_test(effects, ses=ses)
        self.assertEqual(res.k, k)
        self.assertGreater(res.p_value, 0.01)
        self.assertIn("Egger", res.summary())

    def test_small_study_asymmetry_detected(self):
        rng = np.random.default_rng(1)
        k_small, k_big = 12, 12
        ses = np.r_[np.full(k_small, 0.05), np.full(k_big, 0.4)]
        effects = np.r_[rng.normal(0.05, 0.05, size=k_small), 0.9 + rng.normal(0.0, 0.35, size=k_big)]
        res = egger_test(effects, ses=ses)
        self.assertGreater(res.intercept, 0.0)
        self.assertLess(res.p_value, 0.05)
        self.assertNotEqual(res.t_value, 0.0)

    def test_leave_one_out(self):
        effects = np.array([0.5, 0.52, 0.48, 0.51, 1.8])
        ses = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
        full = pool_effects(effects, ses=ses, method="fixed")
        rows = leave_one_out(effects, ses=ses, method="fixed")
        self.assertEqual(len(rows), 5)
        self.assertEqual([r["dropped"] for r in rows], [0, 1, 2, 3, 4])
        # dropping the outlier moves the pooled estimate toward the remaining studies
        self.assertAlmostEqual(rows[4]["estimate"], 0.5025, delta=0.02)
        self.assertLess(abs(rows[4]["estimate"] - full.estimate), abs(rows[0]["estimate"] - full.estimate) + 0.2)
        self.assertLess(abs(rows[4]["estimate"] - 0.5), abs(full.estimate - 0.5))
        with self.assertRaises(ValueError):
            leave_one_out([0.1, 0.2], ses=[0.1, 0.1])


class TestEffectSizes(unittest.TestCase):
    def test_risk_and_odds_ratio(self):
        out = risk_ratio_2x2(15, 85, 5, 95)
        self.assertAlmostEqual(out["risk_ratio"], (15 / 100) / (5 / 100))
        self.assertAlmostEqual(out["odds_ratio"], (15 * 95) / (85 * 5))
        se_or = np.sqrt(1 / 15 + 1 / 85 + 1 / 5 + 1 / 95)
        self.assertAlmostEqual(out["se_log_or"], se_or)
        se_rr = np.sqrt(1 / 15 - 1 / 100 + 1 / 5 - 1 / 100)
        self.assertAlmostEqual(out["se_log_rr"], se_rr)
        self.assertEqual(out["corrected"], 0.0)
        self.assertLess(out["or_ci_low"], out["odds_ratio"])
        self.assertGreater(out["or_ci_high"], out["odds_ratio"])
        self.assertGreater(out["risk_ratio"], 1.0)

    def test_zero_cell_correction(self):
        out = risk_ratio_2x2(0, 20, 4, 16)
        self.assertEqual(out["corrected"], 1.0)
        self.assertTrue(np.isfinite(out["risk_ratio"]))
        self.assertTrue(np.isfinite(out["se_log_or"]))
        sub = odds_ratio_2x2(0, 20, 4, 16)
        self.assertEqual(set(sub), {"odds_ratio", "log_odds_ratio", "se_log_or", "or_ci_low", "or_ci_high", "corrected"})
        with self.assertRaises(ValueError):
            risk_ratio_2x2(-1, 5, 3, 4)
        with self.assertRaises(ValueError):
            risk_ratio_2x2(0, 0, 3, 4)

    def test_cohens_d(self):
        out = cohens_d_from_means(5.5, 2.0, 50, 4.5, 2.0, 50)
        # pooled sd = 2.0, d = 0.5 exactly; J correction slightly below 1
        self.assertAlmostEqual(out["cohens_d"], 0.5)
        df = 98
        self.assertAlmostEqual(out["j"], 1 - 3 / (4 * df - 1))
        self.assertAlmostEqual(out["hedges_g"], 0.5 * out["j"])
        self.assertGreater(out["se_g"], 0.0)
        with self.assertRaises(ValueError):
            cohens_d_from_means(1, 0, 10, 0, 1, 10)
        with self.assertRaises(ValueError):
            cohens_d_from_means(1, 1, 1, 0, 1, 10)


if __name__ == "__main__":
    unittest.main()
