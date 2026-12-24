import unittest

import numpy as np

from causal_or.causal import IV2SLS, wald_iv_estimate
from causal_or.causal.outcome import ols_fit


def _iv_data(n=5000, seed=0, beta=1.5, first_stage=0.8, confound=0.8, noise=0.7, controls=False):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=n)
    U = rng.normal(size=n)
    W = rng.normal(size=n)
    T = first_stage * Z + confound * U + (0.5 * W if controls else 0.0) + rng.normal(size=n)
    y = 1.0 + beta * T + confound * U + (0.7 * W if controls else 0.0) + rng.normal(scale=noise, size=n)
    X = W.reshape(-1, 1) if controls else np.zeros((n, 0))
    return X, T.reshape(-1, 1), y, Z.reshape(-1, 1)


class TestIV2SLS(unittest.TestCase):
    def test_no_controls_matches_wald_ratio(self):
        X, T, y, Z = _iv_data(n=6000, seed=50)
        est = IV2SLS().fit(X, T, y, Z).estimate()
        self.assertAlmostEqual(est.estimate, 1.5, delta=0.12)
        wald = wald_iv_estimate(y, T.reshape(-1), Z.reshape(-1))
        self.assertAlmostEqual(est.estimate, wald.estimate, delta=0.05)
        # OLS is biased upward because U raises both T and y
        ols = ols_fit(T, y, robust=True)
        self.assertGreater(ols.coef[1], est.estimate + 0.2)
        self.assertGreater(est.detail["first_stage_F"], 10.0)
        self.assertFalse(est.detail["weak_instrument"])
        self.assertEqual(est.detail["n_instruments"], 1)
        self.assertEqual(est.method, "2sls")
        self.assertTrue(est.significant)
        lo, hi = est.ci
        self.assertLess(lo, 1.5)
        self.assertGreater(hi, 1.5)

    def test_with_controls(self):
        X, T, y, Z = _iv_data(n=6000, seed=51, controls=True)
        est = IV2SLS().fit(X, T, y, Z).estimate()
        self.assertAlmostEqual(est.estimate, 1.5, delta=0.12)
        self.assertEqual(est.detail["n_controls"], 1)
        self.assertGreater(est.detail["first_stage_F"], 10)

    def test_overidentified_instruments(self):
        rng = np.random.default_rng(52)
        n = 8000
        Z = rng.normal(size=(n, 2))
        U = rng.normal(size=n)
        T = 1.0 * Z[:, 0] + 0.5 * Z[:, 1] + 0.6 * U + rng.normal(size=n)
        y = 2.0 * T + 0.6 * U + rng.normal(size=n)
        est = IV2SLS().fit(None, T, y, Z).estimate()
        self.assertAlmostEqual(est.estimate, 2.0, delta=0.15)
        self.assertEqual(est.detail["n_instruments"], 2)

    def test_weak_instrument_flag(self):
        X, T, y, Z = _iv_data(n=3000, seed=53, first_stage=0.01)
        est = IV2SLS().fit(X, T, y, Z).estimate()
        self.assertTrue(est.detail["weak_instrument"])
        self.assertLess(est.detail["first_stage_F"], 10.0)

    def test_validation(self):
        X, T, y, Z = _iv_data(n=200, seed=54)
        with self.assertRaises(ValueError):
            IV2SLS().fit(X, T, y, np.zeros((200, 0)))
        with self.assertRaises(ValueError):
            IV2SLS().fit(X, T, y[:-1], Z)
        with self.assertRaises(ValueError):
            IV2SLS().fit(X, T, y, Z[:-1])
        with self.assertRaises(ValueError):
            IV2SLS().fit(np.full((200, 1), np.nan), T, y, Z)
        with self.assertRaises(RuntimeError):
            IV2SLS().estimate()
        with self.assertRaises(ValueError):
            wald_iv_estimate(y, T.reshape(-1), np.ones(200))
        est = IV2SLS().fit(X, T, y, Z).estimate()
        self.assertIn("LATE", est.summary())


if __name__ == "__main__":
    unittest.main()
