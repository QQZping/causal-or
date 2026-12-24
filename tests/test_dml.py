import unittest

import numpy as np

from causal_or.causal import DoubleMLPLR, naive_difference


def _plr_data(n=3000, seed=0, theta=1.5, nonlinear=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    if nonlinear:
        m = 1 / (1 + np.exp(-(0.8 * X[:, 0] - 0.6 * X[:, 1])))
        g = 2.0 * np.sin(X[:, 0]) + X[:, 1] ** 2 - 0.5 * X[:, 2]
    else:
        m = 0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.2
        g = X[:, 0] + 0.5 * X[:, 1] - 0.4 * X[:, 2]
    T = m + rng.normal(scale=0.8, size=n)
    y = theta * T + g + rng.normal(scale=0.7, size=n)
    return X, T, y, theta


class TestDoubleML(unittest.TestCase):
    def test_linear_plr(self):
        X, T, y, theta = _plr_data(n=4000, seed=31)
        dml = DoubleMLPLR(n_folds=5, seed=1).fit(X, T, y)
        est = dml.estimate()
        self.assertAlmostEqual(est.estimate, theta, delta=0.06)
        self.assertEqual(est.method, "dml-plr")
        self.assertEqual(est.detail["n_folds"], 5)
        self.assertGreater(est.se, 0.0)
        self.assertLess(abs(est.estimate - theta), 3.0 * est.se)
        # naive OLS on T alone is biased by the confounding path X -> T, X -> y
        naive = naive_difference((T > np.median(T)).astype(float), y)
        self.assertGreater(abs(naive.estimate - theta), 0.2)

    def test_cross_fitting_reduces_own_observation_bias(self):
        X, T, y, theta = _plr_data(n=2000, seed=32)
        a = DoubleMLPLR(n_folds=5, seed=3).fit(X, T, y).estimate()
        b = DoubleMLPLR(n_folds=10, seed=3).fit(X, T, y).estimate()
        self.assertAlmostEqual(a.estimate, b.estimate, delta=0.12)

    def test_nonlinear_nuisances_with_boosting(self):
        from sklearn.ensemble import HistGradientBoostingRegressor

        X, T, y, theta = _plr_data(n=4000, seed=33, theta=0.8, nonlinear=True)
        model = HistGradientBoostingRegressor(max_iter=80, max_depth=3, random_state=0)
        est = DoubleMLPLR(model=model, n_folds=4, seed=2).fit(X, T, y).estimate()
        self.assertAlmostEqual(est.estimate, theta, delta=0.15)
        self.assertGreater(est.detail["partial_r2_y"], 0.0)

    def test_clipping_and_reproducibility(self):
        X, T, y, theta = _plr_data(n=1500, seed=34)
        a = DoubleMLPLR(n_folds=4, seed=7, clip=5.0).fit(X, T, y).estimate()
        b = DoubleMLPLR(n_folds=4, seed=7, clip=5.0).fit(X, T, y).estimate()
        self.assertEqual(a.estimate, b.estimate)
        self.assertEqual(a.se, b.se)
        self.assertGreater(a.se, 0.0)

    def test_validation(self):
        X, T, y, _ = _plr_data(n=200, seed=35)
        with self.assertRaises(ValueError):
            DoubleMLPLR(n_folds=1)
        with self.assertRaises(ValueError):
            DoubleMLPLR(clip=-1)
        with self.assertRaises(ValueError):
            DoubleMLPLR(n_folds=500).fit(X, T, y)
        with self.assertRaises(RuntimeError):
            DoubleMLPLR().estimate()
        with self.assertRaises(ValueError):
            DoubleMLPLR().fit(X, np.ones(len(T)), y)  # degenerate treatment
        est = DoubleMLPLR().fit(X, T, y).estimate()
        self.assertIn("ATE", est.summary())
        self.assertEqual(est.n, 200)


if __name__ == "__main__":
    unittest.main()
