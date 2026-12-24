import unittest

import numpy as np

from causal_or.causal import GPSDoseResponse, MediationAnalysis
from causal_or.datasets import load


def _mediation_data(n=3000, a=0.8, b=0.6, c_prime=0.4, interaction=0.0, seed=0):
    rng = np.random.default_rng(seed)
    T = (rng.uniform(size=n) < 0.5).astype(float)
    M = 1.0 + a * T + rng.normal(scale=1.0, size=n)
    y = 2.0 + c_prime * T + b * M + interaction * T * M + rng.normal(scale=1.0, size=n)
    return T, M, y


class TestMediation(unittest.TestCase):
    def test_linear_mediation_effects(self):
        T, M, y = _mediation_data(n=4000, seed=0)
        res = MediationAnalysis(n_boot=150, seed=1).fit(T, M, y).estimate()
        self.assertAlmostEqual(res.direct, 0.4, delta=0.12)
        self.assertAlmostEqual(res.indirect, 0.48, delta=0.12)
        self.assertAlmostEqual(res.total, 0.88, delta=0.12)
        self.assertAlmostEqual(res.proportion, 0.48 / 0.88, delta=0.08)
        self.assertGreater(res.se_indirect, 0.0)
        self.assertLess(res.ci_indirect[0], res.indirect)
        self.assertGreater(res.ci_indirect[1], res.indirect)
        # indirect effect is clearly distinguishable from zero
        self.assertGreater(res.ci_indirect[0], 0.0)
        self.assertLess(res.ci_direct[0], res.direct)
        self.assertGreater(res.ci_direct[1], res.direct)
        self.assertEqual(res.n, 4000)
        self.assertEqual(res.n_boot, 150)
        self.assertIn("Mediation analysis", res.summary())
        self.assertIn("indirect (NIE)", res.summary())

    def test_bootstrap_reproducible(self):
        T, M, y = _mediation_data(n=800, seed=1)
        a = MediationAnalysis(n_boot=60, seed=7).fit(T, M, y).estimate()
        b = MediationAnalysis(n_boot=60, seed=7).fit(T, M, y).estimate()
        self.assertEqual(a.se_indirect, b.se_indirect)
        self.assertEqual(a.ci_indirect, b.ci_indirect)

    def test_interaction_model(self):
        T, M, y = _mediation_data(n=5000, a=0.8, b=0.6, c_prime=0.4, interaction=0.3, seed=2)
        res = MediationAnalysis(n_boot=120, seed=2, interaction=True).fit(T, M, y).estimate()
        m0_mean = 1.0  # E[M(0)]
        truth_nde = 0.4 + 0.3 * m0_mean
        truth_nie = 0.8 * (0.6 + 0.3)
        self.assertAlmostEqual(res.direct, truth_nde, delta=0.15)
        self.assertAlmostEqual(res.indirect, truth_nie, delta=0.2)
        self.assertAlmostEqual(res.total, truth_nde + truth_nie, delta=0.2)
        self.assertTrue(res.interaction)

    def test_covariates_adjustment(self):
        rng = np.random.default_rng(3)
        n = 4000
        X = rng.normal(size=(n, 2))
        T = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.8 * X[:, 0] - 0.5 * X[:, 1])))).astype(float)
        M = 0.8 * T + 0.6 * X[:, 0] + rng.normal(size=n)
        y = 0.4 * T + 0.6 * M + 1.0 * X[:, 0] - 0.4 * X[:, 1] + rng.normal(size=n)
        with_x = MediationAnalysis(n_boot=80, seed=3).fit(T, M, y, X=X).estimate()
        without = MediationAnalysis(n_boot=80, seed=3).fit(T, M, y).estimate()
        self.assertAlmostEqual(with_x.direct, 0.4, delta=0.15)
        self.assertAlmostEqual(with_x.indirect, 0.48, delta=0.15)
        self.assertLess(abs(with_x.indirect - 0.48), abs(without.indirect - 0.48) + 0.05)

    def test_validation(self):
        T, M, y = _mediation_data(n=200, seed=4)
        with self.assertRaises(ValueError):
            MediationAnalysis(n_boot=5)
        with self.assertRaises(ValueError):
            MediationAnalysis(alpha=1.5)
        with self.assertRaises(ValueError):
            MediationAnalysis().fit(T, M, y[:-1])
        with self.assertRaises(ValueError):
            MediationAnalysis().fit(T[:5], M[:5], y[:5])
        with self.assertRaises(ValueError):
            MediationAnalysis().fit(T, M, np.where(np.arange(200) == 0, np.nan, y))
        with self.assertRaises(ValueError):
            MediationAnalysis().fit(T, M, y, X=np.ones((10, 1)))
        with self.assertRaises(RuntimeError):
            MediationAnalysis().estimate()
        an = MediationAnalysis(n_boot=20, seed=0).fit(T, M, y)
        self.assertIn("total effect", an.summary())


class TestDoseResponse(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        n = 3000
        X = rng.normal(size=(n, 2))
        T = 0.5 * X[:, 0] + 0.3 * X[:, 1] + rng.normal(scale=0.7, size=n)
        y = 2.0 + 0.8 * T + 1.5 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(scale=0.5, size=n)
        self.X, self.T, self.y = X, T, y

    def test_recovers_slope_and_curve(self):
        dr = GPSDoseResponse().fit(self.X, self.T, self.y)
        res = dr.estimate()
        self.assertAlmostEqual(res.slope, 0.8, delta=0.12)
        self.assertGreater(res.se_slope, 0.0)
        self.assertGreaterEqual(res.grid.size, 5)
        self.assertEqual(res.response.shape, res.grid.shape)
        self.assertTrue(np.all(np.diff(res.response) > 0))
        self.assertTrue(np.all(res.se > 0))
        # linear dose-response: total rise over the grid ~ slope * grid width
        width = res.grid[-1] - res.grid[0]
        self.assertAlmostEqual(res.response[-1] - res.response[0], 0.8 * width, delta=0.2 * width + 0.1)
        self.assertIn("dose-response", dr.summary())
        self.assertEqual(dr.predict([float(res.grid[0])])[0], res.response[0])
        self.assertEqual(dr.predict([float(res.grid[-1])])[0], res.response[-1])

    def test_beats_naive_regression(self):
        dr = GPSDoseResponse().fit(self.X, self.T, self.y)
        res = dr.estimate()
        naive = np.polyfit(self.T, self.y, 1)[0]
        self.assertGreater(naive, 1.2)  # confounding biases OLS upward
        self.assertLess(abs(res.slope - 0.8), abs(naive - 0.8))

    def test_null_effect_and_clip_and_grid(self):
        rng = np.random.default_rng(6)
        n = 2500
        X = rng.normal(size=(n, 2))
        T = 0.6 * X[:, 0] + rng.normal(size=n)
        y = 3.0 + 1.2 * X[:, 0] - 0.7 * X[:, 1] + rng.normal(size=n)
        res = GPSDoseResponse(clip=5.0).fit(X, T, y).estimate()
        self.assertLess(abs(res.slope), 0.15)
        self.assertEqual(res.clip, 5.0)
        r2 = GPSDoseResponse().fit(X, T, y, grid=[-1.0, 0.0, 1.0]).estimate()
        np.testing.assert_allclose(r2.grid, [-1.0, 0.0, 1.0])
        self.assertEqual(r2.response.shape, (3,))
        self.assertTrue(np.isfinite(r2.slope))
        self.assertEqual(r2.t_degree, 1)
        # t_degree = 2 fits quadratic dose-response shapes
        r_quad = GPSDoseResponse(t_degree=2).fit(X, T, y, grid=[-1.0, 0.0, 1.0]).estimate()
        self.assertEqual(r_quad.t_degree, 2)
        self.assertEqual(r_quad.response.shape, (3,))

    def test_validation(self):
        X, T, y = self.X, self.T, self.y
        with self.assertRaises(ValueError):
            GPSDoseResponse(clip=0)
        with self.assertRaises(ValueError):
            GPSDoseResponse(alpha=0.0)
        with self.assertRaises(ValueError):
            GPSDoseResponse().fit(X, T, y[:-1])
        with self.assertRaises(ValueError):
            GPSDoseResponse().fit(X[:5], T[:5], y[:5])
        with self.assertRaises(ValueError):
            GPSDoseResponse().fit(X, T, np.where(np.arange(len(T)) == 0, np.inf, y))
        with self.assertRaises(ValueError):
            GPSDoseResponse().fit(X, T, y, grid=[1.0, 1.0])
        with self.assertRaises(ValueError):
            GPSDoseResponse().fit(X, np.ones_like(T), y)
        with self.assertRaises(RuntimeError):
            GPSDoseResponse().estimate()


if __name__ == "__main__":
    unittest.main()
