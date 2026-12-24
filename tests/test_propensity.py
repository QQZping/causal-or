import unittest

import numpy as np

from causal_or.causal import (
    IPWEstimator,
    PropensityModel,
    clip_propensity,
    effective_sample_size,
    overlap_summary,
)
from tests._utils import confounded_linear


class TestPropensityModel(unittest.TestCase):
    def test_recovers_logistic_coefficients(self):
        rng = np.random.default_rng(3)
        n, p = 20000, 3
        X = rng.normal(size=(n, p))
        beta = np.array([1.0, -0.5, 0.25])
        e = 1 / (1 + np.exp(-(0.2 + X @ beta)))
        T = (rng.uniform(size=n) < e).astype(float)
        m = PropensityModel().fit(X, T)
        self.assertTrue(m.converged_)
        np.testing.assert_allclose(m.coef_, beta, atol=0.08)
        self.assertAlmostEqual(m.intercept_, 0.2, delta=0.08)

    def test_probabilities_bounded(self):
        X, T, _, _, _ = confounded_linear(n=500)
        m = PropensityModel().fit(X, T)
        e = m.predict_proba(X)
        self.assertTrue(np.all(e > 0) and np.all(e < 1))
        self.assertEqual(e.shape, (500,))

    def test_validation(self):
        X = np.ones((10, 2))
        with self.assertRaises(ValueError):
            PropensityModel().fit(X, np.zeros(10))
        with self.assertRaises(ValueError):
            PropensityModel().fit(np.ones((10, 2)), np.arange(10))
        with self.assertRaises(ValueError):
            PropensityModel().fit(np.ones((10, 2)) * np.nan, np.r_[np.ones(5), np.zeros(5)])

    def test_summary_string(self):
        X, T, _, _, _ = confounded_linear(n=200)
        self.assertIn("PropensityModel", PropensityModel().fit(X, T).summary())


class TestOverlapAndTrimming(unittest.TestCase):
    def test_clip_propensity(self):
        e = np.array([0.0, 0.001, 0.5, 0.999, 1.0])
        c = clip_propensity(e, 0.05, 0.95)
        np.testing.assert_allclose(c, [0.05, 0.05, 0.5, 0.95, 0.95])
        with self.assertRaises(ValueError):
            clip_propensity(e, 0.6, 0.5)

    def test_overlap_summary(self):
        rng = np.random.default_rng(0)
        e = rng.uniform(0, 1, size=1000)
        T = (rng.uniform(size=1000) < e).astype(float)
        s = overlap_summary(e, T)
        self.assertGreater(s["auc"], 0.7)
        self.assertLessEqual(s["ps_max"], 1.0)
        self.assertAlmostEqual(s["share_0.1_0.9"], float(np.mean((e > 0.1) & (e < 0.9))))

    def test_effective_sample_size(self):
        w = np.ones(50)
        self.assertAlmostEqual(effective_sample_size(w), 50.0)
        w2 = np.array([1.0, 0.0, 0.0])
        self.assertAlmostEqual(effective_sample_size(w2), 1.0)
        self.assertEqual(effective_sample_size(np.zeros(3)), 0.0)


class TestIPW(unittest.TestCase):
    def test_ate_close_to_truth(self):
        X, T, y, tau, _ = confounded_linear(n=8000, seed=1)
        naive = y[T == 1].mean() - y[T == 0].mean()
        self.assertGreater(naive, tau + 0.3)  # confounding present
        est = IPWEstimator(estimand="ATE").fit(X, T, y).estimate()
        self.assertAlmostEqual(est.estimate, tau, delta=0.15)
        self.assertGreater(est.se, 0)
        self.assertLess(est.ci[0], tau)
        self.assertGreater(est.ci[1], tau)
        self.assertTrue(est.significant)
        self.assertEqual(est.method, "ipw-hajek-ate")

    def test_ht_matches_hajek_approximately(self):
        X, T, y, tau, _ = confounded_linear(n=4000, seed=2)
        a = IPWEstimator(estimand="ATE", normalize=True).fit(X, T, y).estimate()
        b = IPWEstimator(estimand="ATE", normalize=False).fit(X, T, y).estimate()
        self.assertAlmostEqual(a.estimate, b.estimate, delta=0.2)
        self.assertNotEqual(a.method, b.method)

    def test_att_estimand(self):
        X, T, y, tau, _ = confounded_linear(n=6000, seed=4)
        est = IPWEstimator(estimand="ATT").fit(X, T, y).estimate()
        # constant treatment effect => ATT == ATE == tau
        self.assertAlmostEqual(est.estimate, tau, delta=0.2)
        self.assertEqual(est.estimand, "ATT")

    def test_trim_bounds_weights(self):
        X, T, y, _, _ = confounded_linear(n=1500, seed=5)
        full = IPWEstimator(trim=0.0, normalize=False).fit(X, T, y)
        self.assertGreater(full.weights_treated_.max(), 1.0 / 0.2)
        trimmed = IPWEstimator(trim=0.05, normalize=False).fit(X, T, y)
        self.assertLessEqual(trimmed.weights_treated_.max(), 1.0 / 0.05 + 1e-9)
        self.assertLessEqual(trimmed.weights_control_.max(), 1.0 / 0.05 + 1e-9)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            IPWEstimator(estimand="CATE")
        with self.assertRaises(ValueError):
            IPWEstimator(trim=0.5)
        with self.assertRaises(RuntimeError):
            IPWEstimator().estimate()
        with self.assertRaises(AttributeError):
            _ = IPWEstimator().estimate_

    def test_summary_and_dict(self):
        X, T, y, _, _ = confounded_linear(n=1000, seed=6)
        est = IPWEstimator().fit(X, T, y).estimate()
        text = est.summary()
        self.assertIn("ATE (ipw-hajek-ate)", text)
        d = est.to_dict()
        self.assertEqual(d["estimand"], "ATE")
        self.assertEqual(len(d["ci"]), 2)
        self.assertAlmostEqual(d["p_value"], est.p_value)


if __name__ == "__main__":
    unittest.main()
