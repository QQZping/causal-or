import unittest

import numpy as np

from causal_or.causal import LocalLinearRDD, bandwidth_loocv, density_balance_test, kernel_weights, local_linear_at


def _rd_data(n=2000, seed=0, jump=0.5, curvature=0.0, slope=0.8, noise=0.4):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    y = 1.0 + slope * x + curvature * x ** 2 + jump * (x >= 0) + rng.normal(scale=noise, size=n)
    return x, y


class TestKernels(unittest.TestCase):
    def test_kernel_values(self):
        np.testing.assert_allclose(kernel_weights(np.array([-0.5, 0.0, 0.5]), "triangular"), [0.5, 1.0, 0.5])
        np.testing.assert_allclose(kernel_weights(np.array([0.0, 2.0]), "uniform"), [1.0, 0.0])
        self.assertAlmostEqual(float(kernel_weights(np.array([0.0]), "epanechnikov")[0]), 0.75)
        self.assertGreater(float(kernel_weights(np.array([3.0]), "gaussian")[0]), 0.0)
        with self.assertRaises(ValueError):
            kernel_weights(np.array([0.0]), "quartic")

    def test_local_linear_recovers_line(self):
        x = np.linspace(-1, 1, 200)
        y = 2.0 + 3.0 * x
        val, se, coef = local_linear_at(x, y, 0.0, 0.5)
        self.assertAlmostEqual(val, 2.0, places=6)
        self.assertAlmostEqual(coef[1], 3.0, places=6)
        self.assertAlmostEqual(se, 0.0, places=6)
        with self.assertRaises(ValueError):
            local_linear_at(x, y, 0.0, 0.0)
        with self.assertRaises(ValueError):
            local_linear_at(np.zeros(5), np.ones(5), 0.0, 1.0)
        with self.assertRaises(ValueError):
            local_linear_at(x, y[:-1], 0.0, 0.5)


class TestRDD(unittest.TestCase):
    def test_linear_dgp(self):
        x, y = _rd_data(n=3000, seed=60, jump=0.5)
        rd = LocalLinearRDD(cutoff=0.0, bandwidth=0.4).fit(x, y)
        res = rd.estimate()
        self.assertAlmostEqual(res.estimate, 0.5, delta=0.12)
        self.assertGreater(res.se, 0.0)
        lo, hi = res.ci
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertEqual(res.bandwidth, 0.4)
        self.assertAlmostEqual(res.mu_right - res.mu_left, res.estimate)
        self.assertAlmostEqual(res.mu_left, 1.0, delta=0.1)
        self.assertAlmostEqual(res.mu_right, 1.5, delta=0.1)
        self.assertIn("Sharp RD", rd.summary())

    def test_curvature_bias_is_small_for_local_linear(self):
        x, y = _rd_data(n=4000, seed=61, jump=0.7, curvature=2.0)
        res = LocalLinearRDD(bandwidth=0.35).fit(x, y).estimate()
        self.assertAlmostEqual(res.estimate, 0.7, delta=0.18)

    def test_null_effect(self):
        x, y = _rd_data(n=3000, seed=62, jump=0.0)
        res = LocalLinearRDD(bandwidth=0.4).fit(x, y).estimate()
        self.assertLess(abs(res.estimate), 0.12)
        self.assertGreater(res.p_value, 0.05)

    def test_shifted_cutoff_and_auto_bandwidth(self):
        rng = np.random.default_rng(63)
        x = rng.uniform(-1, 1, 1200)
        y = 1.0 + 0.5 * x + 0.8 * (x >= 0.2) + rng.normal(scale=0.4, size=1200)
        rd = LocalLinearRDD(cutoff=0.2).fit(x, y)
        res = rd.estimate()
        self.assertGreater(res.bandwidth, 0.0)
        self.assertAlmostEqual(res.estimate, 0.8, delta=0.25)
        self.assertEqual(res.n_left + res.n_right, 1200)

    def test_bandwidth_loocv_finite(self):
        x, y = _rd_data(n=600, seed=64)
        h = bandwidth_loocv(x, y, 0.0, n_grid=6)
        self.assertGreater(h, 0.0)
        self.assertLess(h, 1.2)

    def test_validation(self):
        with self.assertRaises(ValueError):
            LocalLinearRDD(bandwidth=0.0)
        with self.assertRaises(ValueError):
            LocalLinearRDD().fit(np.r_[np.zeros(2), np.ones(50)], np.zeros(52))
        with self.assertRaises(ValueError):
            LocalLinearRDD(bandwidth=0.001).fit(np.linspace(-1, 1, 100), np.zeros(100))
        with self.assertRaises(RuntimeError):
            LocalLinearRDD().estimate()
        with self.assertRaises(ValueError):
            LocalLinearRDD().fit(np.array([0.0, 1.0, 2.0, 3.0]), np.ones(4))


class TestDensity(unittest.TestCase):
    def test_uniform_density_not_significant(self):
        rng = np.random.default_rng(65)
        x = rng.uniform(-1, 1, 3000)
        res = density_balance_test(x, 0.0, bandwidth=0.25)
        self.assertFalse(res["significant"])
        self.assertGreater(res["p_value"], 0.05)

    def test_bunching_detected(self):
        rng = np.random.default_rng(66)
        x = np.r_[rng.uniform(-1, 0, 400), rng.uniform(0, 1, 400), rng.uniform(0, 0.1, 400)]
        res = density_balance_test(x, 0.0, bandwidth=0.2)
        self.assertTrue(res["significant"])
        self.assertGreater(res["z"], 0.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            density_balance_test(np.ones(10), 0.0, bandwidth=0.0)
        with self.assertRaises(ValueError):
            density_balance_test(np.full(10, 100.0), 0.0, bandwidth=1.0)


if __name__ == "__main__":
    unittest.main()
