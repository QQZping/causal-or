import unittest

import numpy as np
from scipy import stats

from causal_or.causal import (
    RegressionAdjustment,
    RidgeRegressor,
    SLearner,
    TLearner,
    XLearner,
    ols_fit,
)
from tests._utils import confounded_linear, heterogeneous


class TestOLS(unittest.TestCase):
    def test_matches_closed_form_and_normal_se(self):
        rng = np.random.default_rng(0)
        n, p = 300, 3
        X = rng.normal(size=(n, p))
        y = 1.5 + X @ np.array([1.0, -2.0, 0.5]) + rng.normal(scale=0.5, size=n)
        res = ols_fit(X, y, robust=False)
        Xd = np.column_stack([np.ones(n), X])
        beta = np.linalg.solve(Xd.T @ Xd, Xd.T @ y)
        np.testing.assert_allclose(res.coef, beta, rtol=1e-8)
        resid = y - Xd @ beta
        s2 = resid @ resid / (n - p - 1)
        cov = np.linalg.inv(Xd.T @ Xd) * s2
        np.testing.assert_allclose(res.se, np.sqrt(np.diag(cov)), rtol=1e-8)
        self.assertGreater(res.r2, 0.9)

    def test_hc1_differs_from_iid_and_is_psd(self):
        X, T, y, _, _ = confounded_linear(n=800, seed=1)
        D = np.column_stack([X, T])
        rob = ols_fit(D, y, robust=True)
        hom = ols_fit(D, y, robust=False)
        self.assertFalse(np.allclose(rob.se, hom.se))
        self.assertTrue(np.all(np.linalg.eigvalsh(rob.cov) >= -1e-10))
        self.assertIn("OLS fit", rob.summary(names=["x0", "x1", "x2", "x3", "T"]))

    def test_rejects_underdetermined(self):
        with self.assertRaises(ValueError):
            ols_fit(np.ones((3, 3)), np.ones(3), add_const=False)


class TestRidge(unittest.TestCase):
    def test_intercept_unpenalised_and_limits(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 4))
        y = 3.0 + X @ np.array([1.0, 2.0, 0.0, -1.0]) + rng.normal(scale=0.1, size=200)
        m = RidgeRegressor(alpha=1e-6).fit(X, y)
        self.assertAlmostEqual(m.intercept_, 3.0, delta=0.05)
        np.testing.assert_allclose(m.coef_, [1.0, 2.0, 0.0, -1.0], atol=0.05)
        m2 = RidgeRegressor(alpha=50.0).fit(X, y)
        self.assertLess(np.linalg.norm(m2.coef_), np.linalg.norm(m.coef_))
        with self.assertRaises(ValueError):
            RidgeRegressor(alpha=-1)


class TestRegressionAdjustment(unittest.TestCase):
    def test_constant_effect_recovers_ate(self):
        X, T, y, tau, _ = confounded_linear(n=5000, seed=2)
        est = RegressionAdjustment().fit(X, T, y).estimate()
        self.assertAlmostEqual(est.estimate, tau, delta=0.12)
        self.assertEqual(est.method, "regression-adjustment")
        self.assertLess(abs(est.estimate - tau), abs(y[T == 1].mean() - y[T == 0].mean() - tau))

    def test_interacted_equals_interacted_ols_coefficient(self):
        rng = np.random.default_rng(3)
        n = 3000
        X = rng.normal(size=(n, 2))
        T = (rng.uniform(size=n) < 0.4).astype(float)
        y = 1 + X[:, 0] + T * (2 + X[:, 0]) + rng.normal(size=n)
        ra = RegressionAdjustment(interactions=True).fit(X, T, y)
        # brute force: coefficient on T and T*x0, ATE = b_T + mean(x0) b_Tx
        D = np.column_stack([np.ones(n), T, X, T * X[:, 0], T * X[:, 1]])
        fit = ols_fit(D, y, robust=True, add_const=False)
        expected = fit.coef[1] + X[:, 0].mean() * fit.coef[4] + X[:, 1].mean() * fit.coef[5]
        self.assertAlmostEqual(ra.estimate().estimate, expected, places=8)
        self.assertEqual(ra.estimate().method, "regression-adjustment-interacted")
        self.assertAlmostEqual(ra.estimate().estimate, 2.0, delta=0.15)

    def test_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            RegressionAdjustment().estimate()


class TestMetaLearners(unittest.TestCase):
    def test_t_learner_ate_and_cate(self):
        X, T, y, tau, _ = heterogeneous(n=6000, seed=4)
        tl = TLearner().fit(X, T, y)
        est = tl.estimate()
        self.assertAlmostEqual(est.estimate, tau.mean(), delta=0.2)
        self.assertGreater(est.detail["cate_sd"], 0.5)
        cate_hat = tl.predict_cate(X[:50])
        self.assertEqual(cate_hat.shape, (50,))
        corr = np.corrcoef(cate_hat, tau[:50])[0, 1]
        self.assertGreater(corr, 0.3)
        self.assertIn("ATE", tl.summary())

    def test_t_learner_accepts_ols_and_sklearn(self):
        from sklearn.linear_model import Ridge as SkRidge

        X, T, y, tau, _ = confounded_linear(n=3000, seed=5)
        for model in ["ols", "ridge", SkRidge(alpha=1.0)]:
            est = TLearner(model=model).fit(X, T, y).estimate()
            self.assertAlmostEqual(est.estimate, tau, delta=0.3)

    def test_s_learner_linear(self):
        X, T, y, tau, _ = confounded_linear(n=5000, seed=6)
        sl = SLearner().fit(X, T, y)
        est = sl.estimate()
        self.assertAlmostEqual(est.estimate, tau, delta=0.1)
        self.assertEqual(est.method, "s-learner-linear")
        np.testing.assert_allclose(sl.predict_cate(X[:5]), np.full(5, est.estimate))
        # analytic SE equals the HC1 SE of the T coefficient
        res = ols_fit(np.column_stack([T, X]), y)
        self.assertAlmostEqual(est.se, res.se[1], places=10)

    def test_s_learner_nonlinear(self):
        from sklearn.ensemble import HistGradientBoostingRegressor

        X, T, y, tau, _ = heterogeneous(n=5000, seed=7)
        sl = SLearner(model=HistGradientBoostingRegressor(max_iter=100, random_state=0, max_depth=3))
        sl.fit(X, T, y)
        est = sl.estimate()
        self.assertEqual(est.method, "s-learner")
        self.assertAlmostEqual(est.estimate, tau.mean(), delta=0.3)
        self.assertEqual(sl.predict_cate(X[:10]).shape, (10,))

    def test_x_learner(self):
        X, T, y, tau, _ = heterogeneous(n=8000, seed=8)
        xl = XLearner().fit(X, T, y)
        est = xl.estimate()
        self.assertAlmostEqual(est.estimate, tau.mean(), delta=0.25)
        cate = xl.predict_cate(X[:200])
        self.assertGreater(np.corrcoef(cate, tau[:200])[0, 1], 0.3)
        with self.assertRaises(RuntimeError):
            XLearner().estimate()
        with self.assertRaises(RuntimeError):
            TLearner().estimate()
        with self.assertRaises(RuntimeError):
            SLearner().estimate()

    def test_unknown_model_string(self):
        X, T, y, _, _ = confounded_linear(n=200)
        with self.assertRaises(ValueError):
            TLearner(model="magic").fit(X, T, y)


if __name__ == "__main__":
    unittest.main()
