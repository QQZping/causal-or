import unittest

import numpy as np

from causal_or.eval import (
    absolute_error,
    ate_error,
    coverage,
    interval_width,
    pehe,
    policy_regret,
    policy_value_from_cate,
    summarize_estimates,
)


class TestBasicMetrics(unittest.TestCase):
    def test_errors(self):
        self.assertAlmostEqual(ate_error(2.5, 2.0), 0.5)
        self.assertAlmostEqual(ate_error(1.5, 2.0), -0.5)
        self.assertAlmostEqual(absolute_error(1.5, 2.0), 0.5)

    def test_pehe(self):
        true = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(pehe(true, true), 0.0)
        self.assertAlmostEqual(pehe(true + 1.0, true), 1.0)
        hat = np.array([1.0, 4.0, 3.0, 4.0])
        self.assertAlmostEqual(pehe(hat, true), np.sqrt(4.0 / 4.0))
        with self.assertRaises(ValueError):
            pehe([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            pehe([], [])


class TestPolicyMetrics(unittest.TestCase):
    def setUp(self):
        self.true = np.array([5.0, 4.0, 3.0, -1.0, -2.0, -3.0, 2.0, 0.5])

    def test_perfect_ranking_has_no_regret(self):
        res = policy_regret(self.true, self.true)
        self.assertAlmostEqual(res["regret"], 0.0)
        self.assertAlmostEqual(res["relative_regret"], 0.0)
        optimal = float(np.sum(self.true[self.true > 0]) / len(self.true))
        self.assertAlmostEqual(res["optimal_value"], optimal)
        self.assertAlmostEqual(res["policy_value"], optimal)

    def test_anticorrelated_ranking_is_worse(self):
        good = policy_regret(self.true, self.true)
        bad = policy_regret(-self.true, self.true)
        self.assertGreater(bad["regret"], 0.5)
        self.assertGreater(bad["relative_regret"], good["relative_regret"])
        self.assertLess(bad["policy_value"], 0.0)

    def test_budget_fraction(self):
        # treat top 4 by score: oracle picks 5,4,3,2 -> value (14)/8
        res = policy_regret(self.true, self.true, fraction=0.5)
        self.assertAlmostEqual(res["policy_value"], 14.0 / 8.0)
        self.assertAlmostEqual(res["optimal_value"], 14.0 / 8.0)
        self.assertAlmostEqual(res["regret"], 0.0)
        # top-2 true effects are 5 and 4, population value = 9 / 8
        self.assertAlmostEqual(policy_value_from_cate(self.true, self.true, fraction=0.25), 9.0 / 8.0)

    def test_threshold_and_validation(self):
        self.assertAlmostEqual(policy_value_from_cate(self.true, self.true, threshold=2.5), (5.0 + 4.0 + 3.0) / 8.0)
        # reversed score selects the truly negative effects: value = (-1-2-3-0.5?) check sum
        self.assertAlmostEqual(policy_value_from_cate(-self.true, self.true, threshold=0.0),
                               float(np.sum(self.true[self.true < 0]) / len(self.true)))
        self.assertLess(policy_value_from_cate(-self.true, self.true, threshold=0.0), 0.0)
        with self.assertRaises(ValueError):
            policy_value_from_cate(self.true, self.true, fraction=0.0)
        with self.assertRaises(ValueError):
            policy_regret(self.true, self.true, fraction=1.5)
        with self.assertRaises(ValueError):
            policy_regret([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            policy_value_from_cate([], [])


class TestIntervalMetrics(unittest.TestCase):
    def test_coverage(self):
        lows = [0.5, 1.0, 1.8, 2.5]
        highs = [1.5, 2.0, 2.2, 3.0]
        self.assertAlmostEqual(coverage(lows, highs, 2.0), 0.5)
        self.assertAlmostEqual(coverage(lows, highs, 2.1), 0.25)
        self.assertAlmostEqual(coverage(lows, highs, 0.0), 0.0)
        self.assertAlmostEqual(coverage(lows, highs, 3.0), 0.25)
        with self.assertRaises(ValueError):
            coverage([], [], 1.0)
        with self.assertRaises(ValueError):
            coverage([1.0], [2.0, 3.0], 1.0)
        with self.assertRaises(ValueError):
            coverage([3.0], [2.0], 2.5)

    def test_interval_width(self):
        self.assertAlmostEqual(interval_width([0.0, 1.0], [2.0, 3.0]), 2.0)
        with self.assertRaises(ValueError):
            interval_width([], [])

    def test_summarize_estimates(self):
        rng = np.random.default_rng(0)
        est = rng.normal(loc=1.9, scale=0.1, size=200)
        s = summarize_estimates(est, truth=2.0)
        self.assertAlmostEqual(s["bias"], -0.1, delta=0.03)
        self.assertGreater(s["rmse"], 0.05)
        self.assertLess(s["rmse"], 0.2)
        self.assertGreater(s["sd"], 0.05)
        self.assertGreater(s["coverage_proxy"], 0.7)
        single = summarize_estimates([2.0], truth=2.0)
        self.assertEqual(single["sd"], 0.0)
        self.assertTrue(np.isnan(single["coverage_proxy"]))
        with self.assertRaises(ValueError):
            summarize_estimates([], 1.0)


if __name__ == "__main__":
    unittest.main()
