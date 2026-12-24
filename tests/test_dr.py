import unittest

import numpy as np

from causal_or.causal import AIPWEstimator, IPWEstimator, naive_difference
from tests._utils import confounded_linear, heterogeneous


class TestAIPW(unittest.TestCase):
    def test_ate_recovers_truth_and_beats_naive(self):
        X, T, y, tau, _ = confounded_linear(n=4000, seed=20)
        est = AIPWEstimator(estimand="ATE").fit(X, T, y).estimate()
        self.assertAlmostEqual(est.estimate, tau, delta=0.12)
        self.assertEqual(est.method, "aipw")
        self.assertTrue(est.detail["cross_fit"] is False)
        self.assertLess(abs(est.estimate - tau), abs(naive_difference(T, y).estimate - tau))
        lo, hi = est.ci
        self.assertLess(lo, tau)
        self.assertGreater(hi, tau)

    def test_double_robustness_when_outcome_model_wrong(self):
        # outcome truly non-linear in X but a linear outcome model is used:
        # AIPW stays consistent thanks to the propensity model.
        rng = np.random.default_rng(21)
        n = 6000
        X = rng.normal(size=(n, 2))
        e = 1 / (1 + np.exp(-(X[:, 0] + 0.5 * X[:, 1])))
        T = (rng.uniform(size=n) < e).astype(float)
        y0 = np.exp(X[:, 0]) + 0.2 * X[:, 1] ** 3 + rng.normal(scale=0.5, size=n)
        y = y0 + 1.0 * T
        est = AIPWEstimator(estimand="ATE").fit(X, T, y).estimate()
        self.assertAlmostEqual(est.estimate, 1.0, delta=0.2)
        ipw = IPWEstimator().fit(X, T, y).estimate()
        self.assertAlmostEqual(est.estimate, ipw.estimate, delta=0.25)

    def test_cross_fitting(self):
        X, T, y, tau, _ = confounded_linear(n=3000, seed=22)
        est = AIPWEstimator(estimand="ATE", n_folds=5).fit(X, T, y).estimate()
        self.assertEqual(est.method, "aipw-crossfit")
        self.assertTrue(est.detail["cross_fit"])
        self.assertEqual(est.detail["n_folds"], 5)
        self.assertAlmostEqual(est.estimate, tau, delta=0.15)

    def test_att_with_heterogeneous_effects(self):
        X, T, y, tau, _ = heterogeneous(n=5000, seed=23)
        est = AIPWEstimator(estimand="ATT").fit(X, T, y).estimate()
        truth = float(tau[T == 1].mean())
        self.assertAlmostEqual(est.estimate, truth, delta=0.2)
        self.assertEqual(est.estimand, "ATT")

    def test_nonlinear_outcome_learner(self):
        from sklearn.ensemble import HistGradientBoostingRegressor

        rng = np.random.default_rng(24)
        n = 4000
        X = rng.normal(size=(n, 3))
        e = 1 / (1 + np.exp(-(0.5 * X[:, 0] - 0.5 * X[:, 1])))
        T = (rng.uniform(size=n) < e).astype(float)
        y = 1.0 + np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.5 * T + rng.normal(scale=0.3, size=n)
        model = HistGradientBoostingRegressor(max_iter=60, max_depth=3, random_state=0)
        est = AIPWEstimator(outcome_model=model, n_folds=3).fit(X, T, y).estimate()
        self.assertAlmostEqual(est.estimate, 0.5, delta=0.12)
        self.assertEqual(est.detail["outcome_model"], "HistGradientBoostingRegressor")

    def test_validation(self):
        X, T, y, _, _ = confounded_linear(n=100)
        with self.assertRaises(ValueError):
            AIPWEstimator(estimand="CATE")
        with self.assertRaises(ValueError):
            AIPWEstimator(trim=0.5)
        with self.assertRaises(ValueError):
            AIPWEstimator(n_folds=-1)
        with self.assertRaises(RuntimeError):
            AIPWEstimator().estimate()
        with self.assertRaises(ValueError):
            naive_difference(T, y[:-1])
        with self.assertRaises(ValueError):
            naive_difference(np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 2.0, 3.0, 4.0]))
        est = AIPWEstimator().fit(X, T, y).estimate()
        self.assertIn("aipw", est.summary())


class TestNaive(unittest.TestCase):
    def test_value_and_se(self):
        T = np.array([1, 1, 0, 0, 0], dtype=float)
        y = np.array([5.0, 7.0, 1.0, 2.0, 3.0])
        est = naive_difference(T, y)
        self.assertAlmostEqual(est.estimate, 6.0 - 2.0)
        expected_se = np.sqrt(np.var([5, 7], ddof=1) / 2 + np.var([1, 2, 3], ddof=1) / 3)
        self.assertAlmostEqual(est.se, expected_se)
        self.assertEqual(est.method, "difference-in-means")


if __name__ == "__main__":
    unittest.main()
