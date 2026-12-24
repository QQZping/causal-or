import unittest

import numpy as np

from causal_or.ops.stochastic import (
    cvar,
    cvar_newsvendor,
    cvar_ru,
    mean_cvar_frontier,
    minimax_regret,
    risk_averse_frontier,
    value_at_risk,
    worst_case_expected_value,
)


class TestRiskMeasures(unittest.TestCase):
    def test_var_cvar_basic(self):
        losses = np.arange(1, 101, dtype=float)  # 1..100
        self.assertAlmostEqual(value_at_risk(losses, 0.95), 95.0)
        self.assertAlmostEqual(cvar(losses, 0.95), 98.0)  # mean of 96..100
        self.assertAlmostEqual(cvar(losses, 0.90), 95.5)
        self.assertAlmostEqual(cvar(losses, 0.5), 75.5)
        self.assertAlmostEqual(cvar_ru(losses, 0.95), 98.0)
        self.assertAlmostEqual(cvar_ru(losses, 0.90), 95.5)

    def test_cvar_properties(self):
        rng = np.random.default_rng(0)
        l = rng.normal(loc=10.0, scale=3.0, size=1000)
        for alpha in (0.75, 0.9, 0.95, 0.99):
            self.assertGreaterEqual(cvar(l, alpha), value_at_risk(l, alpha) - 1e-9)
            self.assertGreaterEqual(cvar_ru(l, alpha), value_at_risk(l, alpha) - 1e-9)
            # the RU (lower) CVaR never exceeds the top-k average CVaR
            self.assertLessEqual(cvar_ru(l, alpha), cvar(l, alpha) + 1e-9)
            self.assertAlmostEqual(cvar(l, alpha), cvar_ru(l, alpha), delta=0.15 * float(l.std()))
        # monotone in alpha
        self.assertLessEqual(cvar(l, 0.9), cvar(l, 0.99))
        # cvar >= mean
        self.assertGreaterEqual(cvar(l, 0.9), l.mean())

    def test_validation(self):
        with self.assertRaises(ValueError):
            value_at_risk([1, 2], 0.0)
        with self.assertRaises(ValueError):
            cvar([], 0.9)
        with self.assertRaises(ValueError):
            cvar([1, 2], 1.0)
        with self.assertRaises(ValueError):
            cvar_ru([], 0.9)

    def test_frontier(self):
        rng = np.random.default_rng(1)
        l = rng.gamma(2.0, 5.0, size=2000)
        rows = mean_cvar_frontier(l, [0.5, 0.9, 0.99])
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["cvar"] >= r["var"] for r in rows))
        self.assertLess(rows[0]["cvar"], rows[-1]["cvar"])
        self.assertAlmostEqual(rows[1]["mean"], float(l.mean()))


class TestCVaRNewsvendor(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.demand = rng.gamma(shape=4.0, scale=15.0, size=1000)
        self.cu, self.co = 8.0, 3.0

    def test_risk_neutral_limit(self):
        # alpha close to 0.5 is not risk neutral, but alpha -> 0 should approach the
        # mean-cost optimum (critical fractile order)
        neutral = cvar_newsvendor(self.demand, self.cu, self.co, alpha=0.01)
        from causal_or.ops.inventory import newsvendor_empirical, newsvendor_cost

        emp = newsvendor_empirical(self.demand, self.cu, self.co)
        self.assertAlmostEqual(neutral.quantity, emp.quantity, delta=4.0)
        self.assertGreaterEqual(neutral.quantity, emp.quantity - 1.0)

    def test_risk_aversion_increases_quantity(self):
        qs = []
        for a in (0.5, 0.8, 0.95, 0.99):
            r = cvar_newsvendor(self.demand, self.cu, self.co, alpha=a)
            qs.append(r.quantity)
            # reported CVaR equals the empirical CVaR of the cost at that quantity
            cost = self.cu * np.maximum(self.demand - r.quantity, 0) + self.co * np.maximum(r.quantity - self.demand, 0)
            self.assertAlmostEqual(r.cvar, cvar(cost, a), delta=max(0.05, 0.01 * r.cvar))
            self.assertGreaterEqual(r.var, 0.0)
            self.assertAlmostEqual(r.mean_cost, float(cost.mean()), places=6)
            self.assertIn("CVaR", r.summary())
        self.assertTrue(all(b >= a - 1e-6 for a, b in zip(qs, qs[1:])))

    def test_frontier_and_validation(self):
        rows = risk_averse_frontier(self.demand, self.cu, self.co, alphas=[0.5, 0.9, 0.99])
        self.assertEqual(len(rows), 3)
        self.assertLessEqual(rows[0]["quantity"], rows[-1]["quantity"] + 1e-9)
        with self.assertRaises(ValueError):
            cvar_newsvendor([], 1, 1)
        with self.assertRaises(ValueError):
            cvar_newsvendor(self.demand, 0, 1)
        with self.assertRaises(ValueError):
            cvar_newsvendor(self.demand, 1, 1, alpha=1.0)


class TestMinimaxRegret(unittest.TestCase):
    def test_textbook_matrix(self):
        # actions A1..A3, scenarios S1..S3
        P = np.array([
            [100.0, 80.0, 40.0],
            [70.0, 90.0, 50.0],
            [30.0, 60.0, 70.0],
        ])
        res = minimax_regret(P)
        regret = res["regret_matrix"]
        expected_regret = np.array([
            [0.0, 20.0, 60.0],
            [20.0, 0.0, 40.0],
            [40.0, 10.0, 0.0],
        ])
        np.testing.assert_allclose(regret, expected_regret)
        max_reg = expected_regret.max(axis=0)
        self.assertAlmostEqual(res["max_regret"], float(max_reg[res["action"]]))
        self.assertEqual(res["action"], int(np.argmin(max_reg)))
        self.assertEqual(res["action"], 1)
        self.assertAlmostEqual(res["max_regret"], 20.0)
        self.assertAlmostEqual(res["max_regret"], float(max_reg.min()))
        self.assertEqual(res["worst_case_payoff"], float(P[:, res["action"]].min()))
        self.assertAlmostEqual(res["mean_regret"], float(expected_regret[:, res["action"]].mean()))

    def test_tie_break_by_mean_regret(self):
        P = np.array([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
        # both actions have max regret 1; action 0 has the better average (0.5 > 0)
        res = minimax_regret(P)
        self.assertEqual(res["action"], 0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            minimax_regret(np.zeros((0, 3)))
        with self.assertRaises(ValueError):
            minimax_regret([1, 2, 3])
        with self.assertRaises(ValueError):
            minimax_regret([[1.0, np.nan]])

    def test_cvar_payoff(self):
        rng = np.random.default_rng(3)
        P = rng.normal(size=(500, 4))
        P[:, 1] += 0.3
        res = worst_case_expected_value(P, alpha=0.9)
        scores = [-cvar(-P[:, j], 0.9) for j in range(4)]
        self.assertEqual(res["action"], int(np.argmax(scores)))
        self.assertAlmostEqual(res["cvar_payoff"], float(max(scores)))
        self.assertLessEqual(res["cvar_payoff"], float(P[:, res["action"]].mean()) + 1e-9)
        with self.assertRaises(ValueError):
            worst_case_expected_value(P, alpha=1.5)


if __name__ == "__main__":
    unittest.main()
