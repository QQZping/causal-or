import math
import unittest

import numpy as np
from scipy import stats

from causal_or.ops import (
    crow_amsaa,
    duane,
    laplace_test,
    projected_failures,
    projected_mtbf,
)


def _nhpp(beta, lam, T, seed=0):
    """Draw failure times of a power-law NHPP on [0, T]."""
    rng = np.random.default_rng(seed)
    mean_n = lam * T ** beta
    n = int(rng.poisson(mean_n))
    n = max(n, 5)
    times = np.sort(T * rng.uniform(size=n) ** (1.0 / beta))
    return times


class TestCrowAmsaa(unittest.TestCase):
    def test_closed_form_time_terminated(self):
        times = np.array([1.0, 2.5, 4.0, 7.0, 9.5])
        T = 12.0
        fit = crow_amsaa(times, test_end=T)
        beta = len(times) / np.sum(np.log(T / times))
        lam = len(times) / T ** beta
        self.assertAlmostEqual(fit.beta, beta)
        self.assertAlmostEqual(fit.lam, lam)
        self.assertEqual(fit.termination, "time")
        self.assertEqual(fit.n_failures, 5)
        self.assertAlmostEqual(fit.test_time, T)
        self.assertAlmostEqual(fit.intensity_at_end, lam * beta * T ** (beta - 1))
        self.assertAlmostEqual(fit.mtbf_at_end, 1.0 / fit.intensity_at_end)
        self.assertAlmostEqual(fit.expected_failures(24.0), lam * 24.0 ** beta)
        self.assertLess(fit.beta_ci_low, fit.beta)
        self.assertGreater(fit.beta_ci_high, fit.beta)
        self.assertIn("Crow-AMSAA", fit.summary())

    def test_closed_form_failure_terminated(self):
        times = np.array([1.0, 2.0, 4.0, 8.0])
        fit = crow_amsaa(times)
        beta = 4.0 / np.sum(np.log(8.0 / times[:-1]))
        lam = 4.0 / 8.0 ** beta
        self.assertAlmostEqual(fit.beta, beta)
        self.assertAlmostEqual(fit.lam, lam)
        self.assertEqual(fit.termination, "failure")
        self.assertIsNone(fit.beta_ci_low)
        self.assertIsNone(fit.beta_ci_high)
        # passing test_end equal to the last failure is also failure-terminated
        same = crow_amsaa(times, test_end=8.0)
        self.assertEqual(same.termination, "failure")
        self.assertAlmostEqual(same.beta, fit.beta)

    def test_simulated_recovery(self):
        T = 10.0
        lam_true, beta_true = 2.5, 1.6
        times = _nhpp(beta_true, lam_true, T, seed=3)
        self.assertGreater(times.size, 40)
        fit = crow_amsaa(times, test_end=T)
        self.assertAlmostEqual(fit.beta, beta_true, delta=0.25)
        self.assertGreater(fit.beta_ci_low, 1.0)  # improving system (beta > 1)
        self.assertLess(fit.beta_ci_high, 3.0)
        self.assertAlmostEqual(fit.lam, lam_true, delta=0.5 * lam_true)
        self.assertLess(fit.beta_ci_low, fit.beta)
        self.assertGreater(fit.beta_ci_high, fit.beta)
        projection = projected_failures(fit, 2 * T)
        self.assertAlmostEqual(projection, fit.expected_failures(2 * T) - fit.expected_failures(T))
        self.assertGreater(projection, 0.0)
        self.assertAlmostEqual(projected_mtbf(fit, 2 * T), fit.expected_mtbf(2 * T))

    def test_deteriorating_and_validation(self):
        times = _nhpp(0.7, 20.0, 10.0, seed=4)
        fit = crow_amsaa(times, test_end=10.0)
        self.assertLess(fit.beta, 0.95)
        with self.assertRaises(ValueError):
            crow_amsaa([1.0])
        with self.assertRaises(ValueError):
            crow_amsaa([1.0, -2.0, 3.0])
        with self.assertRaises(ValueError):
            crow_amsaa([1.0, 5.0, 6.0], test_end=4.0)
        with self.assertRaises(ValueError):
            crow_amsaa([1.0, 2.0, 3.0], test_end=10.0, alpha=1.5)
        with self.assertRaises(ValueError):
            projected_mtbf(crow_amsaa([1.0, 2.0, 4.0]), -1.0)
        with self.assertRaises(ValueError):
            projected_failures(crow_amsaa([1.0, 2.0, 4.0], test_end=6.0), 5.0)


class TestTrendAndDuane(unittest.TestCase):
    def test_laplace_increasing_and_decreasing(self):
        inc = _nhpp(1.8, 1.0, 10.0, seed=5)
        out = laplace_test(inc, test_end=10.0)
        self.assertGreater(out["u"], 0.0)
        self.assertEqual(out["trend"], "increasing")
        self.assertLess(out["p_positive"], 0.05)
        dec = _nhpp(0.55, 8.0, 10.0, seed=6)
        out_dec = laplace_test(dec, test_end=10.0)
        self.assertLess(out_dec["u"], 0.0)
        self.assertEqual(out_dec["trend"], "decreasing")
        # homogeneous Poisson process: no systematic trend expected
        rng = np.random.default_rng(7)
        homo = np.sort(rng.uniform(0.0, 10.0, size=300))
        out_h = laplace_test(homo, test_end=10.0)
        self.assertEqual(out_h["trend"], "no trend")
        self.assertEqual(out_h["termination"], "time")
        np.testing.assert_allclose(out_h["u"], (homo.mean() - 5.0) / (10.0 * math.sqrt(1.0 / (12.0 * 300))))

    def test_laplace_validation(self):
        with self.assertRaises(ValueError):
            laplace_test([1.0])
        with self.assertRaises(ValueError):
            laplace_test([1.0, 2.0, 5.0], test_end=3.0)
        with self.assertRaises(ValueError):
            laplace_test([1.0, 2.0, 5.0], alpha=0.0)

    def test_duane(self):
        times = _nhpp(1.7, 20.0, 10.0, seed=8)
        out = duane(times)
        self.assertAlmostEqual(out["slope"], 1.7, delta=0.2)
        self.assertGreater(out["r2"], 0.99)
        self.assertGreater(out["lambda"], 0.0)
        # deterministic check: cumulative counts 1..n regressed on log times
        t = np.array([1.0, 2.0, 4.0, 8.0])
        d = duane(t)
        x = np.log(t)
        y = np.log(np.arange(1, 5, dtype=float))
        self.assertAlmostEqual(d["slope"], np.polyfit(x, y, 1)[0], places=10)
        self.assertAlmostEqual(d["intercept"], np.polyfit(x, y, 1)[1], places=10)
        self.assertAlmostEqual(d["lambda"], math.exp(d["intercept"]), places=10)
        with self.assertRaises(ValueError):
            duane([1.0])


if __name__ == "__main__":
    unittest.main()
