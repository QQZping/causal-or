import unittest

import numpy as np

from causal_or.causal import (
    UpliftModel,
    auuc,
    best_threshold,
    evaluate_policy,
    qini_coefficient,
    qini_curve,
    random_auuc,
    uplift_at_k,
)
from tests._utils import heterogeneous


class TestQini(unittest.TestCase):
    def test_qini_curve_endpoint(self):
        X, T, y, tau, _ = heterogeneous(n=2000, seed=40)
        score = tau  # oracle ranking
        frac, q = qini_curve(score, T, y)
        self.assertEqual(len(frac), len(T))
        self.assertAlmostEqual(frac[-1], 1.0)
        n1 = T.sum()
        expected_end = n1 * (y[T == 1].mean() - y[T == 0].mean())
        self.assertAlmostEqual(q[-1], expected_end, places=6)

    def test_oracle_beats_random_and_anti(self):
        X, T, y, tau, _ = heterogeneous(n=4000, seed=41)
        a_oracle = auuc(tau, T, y)
        a_random = random_auuc(T, y)
        a_anti = auuc(-tau, T, y)
        self.assertGreater(a_oracle, a_random)
        self.assertGreater(a_random, a_anti)
        self.assertGreater(qini_coefficient(tau, T, y), 0.0)
        self.assertLess(qini_coefficient(-tau, T, y), 0.0)

    def test_uplift_at_k(self):
        rng = np.random.default_rng(42)
        n = 1000
        tau = rng.normal(size=n)
        T = (rng.uniform(size=n) < 0.5).astype(float)
        y = 2.0 * tau + tau * T + rng.normal(scale=0.1, size=n)
        # top 10% by true effect should show the highest uplift
        top = uplift_at_k(tau, T, y, k=0.1)
        bottom = uplift_at_k(-tau, T, y, k=0.1)
        self.assertGreater(top, bottom)
        with self.assertRaises(ValueError):
            uplift_at_k(tau, T, y, k=0.0)
        with self.assertRaises(ValueError):
            uplift_at_k(tau, T, y, k=1.1)
        # top-k that contains only one arm raises
        T_small = np.r_[np.ones(3), np.zeros(997)]
        y_small = np.arange(1000.0)
        with self.assertRaises(ValueError):
            uplift_at_k(np.arange(1000.0), T_small, y_small, k=0.002)

    def test_uplift_model_and_metrics(self):
        X, T, y, tau, _ = heterogeneous(n=6000, seed=43)
        model = UpliftModel(learner="t").fit(X, T, y)
        metrics = model.evaluate(X, T, y)
        self.assertGreater(metrics["qini_coefficient"], 0.0)
        self.assertGreater(metrics["uplift_at_0.1"], 0.0)
        self.assertIn("auuc", metrics)
        for learner in ("x", "s"):
            m = UpliftModel(learner=learner).fit(X, T, y)
            self.assertEqual(m.score(X[:5]).shape, (5,))
        with self.assertRaises(ValueError):
            UpliftModel(learner="q")
        with self.assertRaises(RuntimeError):
            UpliftModel().score(X)

    def test_validation(self):
        with self.assertRaises(ValueError):
            qini_curve([1, 2], [0, 1], [1, 2, 3])
        with self.assertRaises(ValueError):
            qini_curve([1, 2, 3, 4], [0, 2, 1, 1], [1, 2, 3, 4])


class TestPolicyValue(unittest.TestCase):
    def test_randomized_treat_all_equals_overall_mean(self):
        rng = np.random.default_rng(44)
        n = 3000
        X = rng.normal(size=(n, 2))
        T = (rng.uniform(size=n) < 0.5).astype(float)
        y0 = 1.0 + X[:, 0] + rng.normal(size=n)
        y = y0 + (2.0 + X[:, 1]) * T
        allv = evaluate_policy(np.full(n, 1.0), T, y, threshold=0.0)
        nonev = evaluate_policy(np.full(n, -1.0), T, y, threshold=0.0)
        true_all = float(np.mean(y0 + 2.0 + X[:, 1]))
        true_none = float(np.mean(y0))
        self.assertAlmostEqual(allv.value, true_all, delta=0.15)
        self.assertAlmostEqual(nonev.value, true_none, delta=0.15)
        self.assertAlmostEqual(allv.treat_fraction, 1.0)
        self.assertAlmostEqual(nonev.treat_fraction, 0.0)
        self.assertLess(nonev.value, allv.value)

    def test_targeting_with_oracle_score_beats_treat_all(self):
        X, T, y, tau, _ = heterogeneous(n=6000, seed=45)
        pol = evaluate_policy(tau, T, y, threshold=0.0)
        # oracle policy treats only when tau > 0
        self.assertGreater(pol.value, 0.0)
        self.assertAlmostEqual(pol.treat_fraction, float(np.mean(tau > 0)), delta=0.02)
        lo, hi = pol.ci
        self.assertLess(lo, hi)
        self.assertGreater(pol.se, 0.0)
        self.assertIn("policy value", pol.summary())

    def test_best_threshold_is_at_least_as_good(self):
        X, T, y, tau, _ = heterogeneous(n=4000, seed=46)
        t_star, v_star = best_threshold(tau, T, y)
        v_zero = evaluate_policy(tau, T, y, threshold=0.0)
        self.assertGreaterEqual(v_star.value, v_zero.value - 1e-9)
        self.assertIsInstance(t_star, float)


if __name__ == "__main__":
    unittest.main()
