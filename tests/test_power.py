import unittest

import numpy as np

from causal_or.causal import (
    cluster_design_effect,
    cuped_ate,
    cuped_variance_reduction,
    mde_means,
    power_means,
    power_proportions,
    sample_size_cluster,
    sample_size_means,
    sample_size_proportions,
)


class TestMeansPower(unittest.TestCase):
    def test_sample_size_known_value(self):
        out = sample_size_means(delta=0.5, sigma=1.0, alpha=0.05, power=0.8)
        # 2 * (1.959964 + 0.841621)^2 / 0.25 = 62.79 -> 63 per arm
        self.assertEqual(out["n_control"], 63)
        self.assertEqual(out["n_treated"], 63)
        self.assertEqual(out["total"], 126)
        self.assertAlmostEqual(out["delta"], 0.5)
        self.assertTrue(out["two_sided"])
        self.assertGreaterEqual(power_means(out["n_treated"], out["n_control"], 0.5, 1.0), 0.8)

    def test_power_consistency_and_inverse(self):
        for delta, sigma in [(0.2, 1.0), (1.0, 2.0), (0.5, 0.5)]:
            n = sample_size_means(delta, sigma, power=0.9)
            p = power_means(n["n_treated"], n["n_control"], delta, sigma)
            self.assertGreaterEqual(p, 0.9 - 1e-6)
            self.assertLess(p, 0.93)
            mde = mde_means(n["n_treated"], n["n_control"], sigma, power=0.9)
            self.assertAlmostEqual(mde, delta, delta=0.03 * delta)
            self.assertAlmostEqual(power_means(n["n_treated"], n["n_control"], mde, sigma), 0.9, delta=0.01)

    def test_unequal_allocation_and_one_sided(self):
        out = sample_size_means(0.5, 1.0, ratio=2.0)
        self.assertAlmostEqual(out["n_treated"], 2 * out["n_control"], delta=2)
        one = sample_size_means(0.5, 1.0, two_sided=False)
        two = sample_size_means(0.5, 1.0, two_sided=True)
        self.assertLess(one["total"], two["total"])
        self.assertLess(power_means(20, 20, 0.3, 1.0), 0.6)
        self.assertGreater(power_means(500, 500, 0.3, 1.0), 0.95)
        self.assertAlmostEqual(mde_means(100, 100, 1.0), 1.96 * np.sqrt(2 / 100) + 0.8416 * np.sqrt(2 / 100), places=3)

    def test_validation(self):
        with self.assertRaises(ValueError):
            sample_size_means(0.0, 1.0)
        with self.assertRaises(ValueError):
            sample_size_means(0.5, 0.0)
        with self.assertRaises(ValueError):
            sample_size_means(0.5, 1.0, ratio=0)
        with self.assertRaises(ValueError):
            sample_size_means(0.5, 1.0, alpha=1.2)
        with self.assertRaises(ValueError):
            sample_size_means(0.5, 1.0, power=0.0)
        with self.assertRaises(ValueError):
            power_means(0, 10, 0.5, 1.0)
        with self.assertRaises(ValueError):
            mde_means(10, 10, -1.0)


class TestProportionsPower(unittest.TestCase):
    def test_known_value(self):
        out = sample_size_proportions(0.5, 0.6, alpha=0.05, power=0.8)
        self.assertEqual(out["n_control"], 388)
        self.assertEqual(out["n_treated"], 388)
        p = power_proportions(out["n_treated"], out["n_control"], 0.5, 0.6)
        self.assertGreaterEqual(p, 0.79)
        self.assertLess(p, 0.84)

    def test_larger_effect_needs_smaller_sample(self):
        big = sample_size_proportions(0.1, 0.3)
        small = sample_size_proportions(0.10, 0.12)
        self.assertLess(big["total"], small["total"])
        self.assertGreater(power_proportions(200, 200, 0.1, 0.3), power_proportions(200, 200, 0.1, 0.12))
        with self.assertRaises(ValueError):
            sample_size_proportions(0.5, 0.5)
        with self.assertRaises(ValueError):
            sample_size_proportions(0.0, 0.2)
        with self.assertRaises(ValueError):
            sample_size_proportions(0.1, 0.2, ratio=-1)
        with self.assertRaises(ValueError):
            power_proportions(0, 10, 0.1, 0.2)
        with self.assertRaises(ValueError):
            power_proportions(10, 10, 0.1, 1.2)


class TestClustersAndCuped(unittest.TestCase):
    def test_design_effect(self):
        self.assertAlmostEqual(cluster_design_effect(10, 0.05), 1.45)
        self.assertEqual(cluster_design_effect(1, 0.3), 1.0)
        self.assertEqual(cluster_design_effect(10, 0.0), 1.0)
        with self.assertRaises(ValueError):
            cluster_design_effect(0, 0.1)
        with self.assertRaises(ValueError):
            cluster_design_effect(5, 1.5)

    def test_cluster_sample_size(self):
        indiv = sample_size_means(0.5, 1.0)
        cl = sample_size_cluster(0.5, 1.0, cluster_size=20, icc=0.05)
        self.assertAlmostEqual(cl["design_effect"], 1 + 19 * 0.05)
        self.assertGreater(cl["total_individuals"], indiv["total"])
        self.assertEqual(cl["total_individuals"], cl["total_clusters"] * 20)
        self.assertGreaterEqual(cl["clusters_control"], int(np.ceil(indiv["n_control"] * cl["design_effect"] / 20)) - 1)
        with self.assertRaises(ValueError):
            sample_size_cluster(0.5, 1.0, cluster_size=0, icc=0.05)

    def test_cuped_reduces_variance(self):
        rng = np.random.default_rng(0)
        n = 8000
        T = (rng.uniform(size=n) < 0.5).astype(float)
        pre = rng.normal(10.0, 2.0, size=n)
        post = 0.7 * pre + 2.0 * T + rng.normal(0.0, np.sqrt(1 - 0.49) * 2.0, size=n)
        res = cuped_ate(post, pre, T)
        self.assertAlmostEqual(res.effect, 2.0, delta=0.15)
        self.assertLess(res.se, res.se_unadjusted)
        # theoretical reduction for rho ~ 0.7 is approx 1 - 0.49 = 0.51
        # definitional identity and a substantial reduction from a strong pre-period correlation
        self.assertAlmostEqual(res.variance_reduction, 1.0 - (res.se / res.se_unadjusted) ** 2, places=12)
        self.assertGreater(res.correlation, 0.6)
        self.assertGreater(res.variance_reduction, 0.3)
        self.assertLess(res.variance_reduction, 0.75)
        self.assertGreater(res.theta, 0.5)
        self.assertLess(res.ci_low, res.effect)
        self.assertGreater(res.ci_high, res.effect)
        self.assertIn("CUPED", res.summary())
        self.assertAlmostEqual(cuped_variance_reduction(0.5), 0.25)
        self.assertAlmostEqual(cuped_variance_reduction(0.0), 0.0)

    def test_cuped_validation(self):
        rng = np.random.default_rng(1)
        y = rng.normal(size=100)
        x = rng.normal(size=100)
        T = np.r_[np.ones(50), np.zeros(50)]
        with self.assertRaises(ValueError):
            cuped_ate(y, x[:-1], T)
        with self.assertRaises(ValueError):
            cuped_ate(y, x, np.ones(100))
        with self.assertRaises(ValueError):
            cuped_ate(y, x, np.r_[np.ones(60), np.zeros(40)] * 2)
        with self.assertRaises(ValueError):
            cuped_ate(y, np.ones(100), T)
        with self.assertRaises(ValueError):
            cuped_variance_reduction(1.2)
        res = cuped_ate(y[:20], x[:20], np.r_[np.ones(10), np.zeros(10)])
        self.assertTrue(np.isfinite(res.se))
        with self.assertRaises(ValueError):
            cuped_ate(y[:3], x[:3], np.array([1.0, 0.0, 1.0]))


if __name__ == "__main__":
    unittest.main()
