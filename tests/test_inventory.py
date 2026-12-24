import math
import unittest

import numpy as np
from scipy import stats

from causal_or.ops.inventory import (
    SsPolicySolver,
    eoq,
    eoq_total_cost,
    eoq_with_backorders,
    epq,
    newsvendor_cost,
    newsvendor_critical_fraction,
    newsvendor_empirical,
    newsvendor_normal,
    newsvendor_optimal_empirical,
    reorder_point,
    safety_stock,
)


class TestLotSizing(unittest.TestCase):
    def test_eoq_closed_form_and_optimality(self):
        D, K, h = 10000.0, 50.0, 2.0
        q = eoq(D, K, h)
        self.assertAlmostEqual(q, math.sqrt(2 * 50 * 10000 / 2))
        # total cost is minimised at q*
        self.assertLessEqual(eoq_total_cost(D, K, h, q), eoq_total_cost(D, K, h, q * 0.9))
        self.assertLessEqual(eoq_total_cost(D, K, h, q), eoq_total_cost(D, K, h, q * 1.1))
        # derivative of total cost ~ 0 at optimum
        eps = 1e-4
        slope = (eoq_total_cost(D, K, h, q + eps) - eoq_total_cost(D, K, h, q - eps)) / (2 * eps)
        self.assertAlmostEqual(slope, 0.0, places=3)

    def test_eoq_with_backorders(self):
        D, K, h, b = 1000.0, 100.0, 4.0, 6.0
        q, B = eoq_with_backorders(D, K, h, b)
        self.assertAlmostEqual(q, math.sqrt(2 * K * D * (h + b) / (h * b)))
        self.assertAlmostEqual(B, q * h / (h + b))
        self.assertLessEqual(B, q)
        # with huge backorder cost the solution tends to the plain EOQ
        q_big, B_big = eoq_with_backorders(D, K, h, 1e9)
        self.assertAlmostEqual(q_big, eoq(D, K, h), delta=1e-2)
        self.assertLess(B_big, 1e-3)

    def test_epq(self):
        D, K, h, p = 5000.0, 80.0, 3.0, 8000.0
        q = epq(D, K, h, p)
        self.assertAlmostEqual(q, math.sqrt(2 * K * D / (h * (1 - D / p))))
        self.assertGreater(q, eoq(D, K, h))
        with self.assertRaises(ValueError):
            epq(100, 1, 1, 100)

    def test_validation(self):
        with self.assertRaises(ValueError):
            eoq(0, 1, 1)
        with self.assertRaises(ValueError):
            eoq_total_cost(1, 1, 1, 0)
        with self.assertRaises(ValueError):
            eoq_with_backorders(1, 1, 1, 0)


class TestNewsvendor(unittest.TestCase):
    def test_critical_fraction(self):
        self.assertAlmostEqual(newsvendor_critical_fraction(4.0, 1.0), 0.8)
        with self.assertRaises(ValueError):
            newsvendor_critical_fraction(0, 1)
        with self.assertRaises(ValueError):
            newsvendor_critical_fraction(1, -1)

    def test_normal_newsvendor_is_optimal(self):
        mu, sigma, cu, co = 100.0, 20.0, 8.0, 3.0
        res = newsvendor_normal(mu, sigma, cu, co)
        self.assertAlmostEqual(res.in_stock_probability, 8 / 11)
        self.assertAlmostEqual(res.quantity, mu + sigma * stats.norm.ppf(8 / 11))
        # numerical check: cost at q* is lower than nearby quantities
        from scipy.stats import norm

        def expected_cost(q):
            z = (q - mu) / sigma
            loss = sigma * (norm.pdf(z) - z * norm.sf(z))
            return cu * loss + co * (q - mu + loss)

        self.assertAlmostEqual(res.expected_cost, expected_cost(res.quantity), places=6)
        self.assertLess(res.expected_cost, expected_cost(res.quantity - 2))
        self.assertLess(res.expected_cost, expected_cost(res.quantity + 2))
        with self.assertRaises(ValueError):
            newsvendor_normal(100, 0, 1, 1)

    def test_empirical_against_exhaustive(self):
        rng = np.random.default_rng(0)
        demand = rng.gamma(shape=3.0, scale=20.0, size=400)
        cu, co = 5.0, 2.0
        emp = newsvendor_empirical(demand, cu, co)
        opt = newsvendor_optimal_empirical(demand, cu, co)
        self.assertAlmostEqual(emp.expected_cost, opt.expected_cost, places=8)
        self.assertAlmostEqual(emp.quantity, opt.quantity, places=8)
        # in-stock probability should be near the critical fractile
        self.assertAlmostEqual(emp.in_stock_probability, 5 / 7, delta=0.05)
        # ordering the mean is worse for this skewed demand
        self.assertGreater(newsvendor_cost(demand.mean(), demand, cu, co), opt.expected_cost)
        with self.assertRaises(ValueError):
            newsvendor_empirical([], 1, 1)
        with self.assertRaises(ValueError):
            newsvendor_cost(1, [], 1, 1)
        with self.assertRaises(ValueError):
            newsvendor_optimal_empirical([], 1, 1)


class TestServiceLevels(unittest.TestCase):
    def test_safety_stock_and_rop(self):
        ss = safety_stock(0.95, 4.0, 9.0)
        self.assertAlmostEqual(ss, stats.norm.ppf(0.95) * 4.0 * 3.0)
        self.assertAlmostEqual(reorder_point(10.0, 9.0, ss), 90.0 + ss)
        self.assertEqual(safety_stock(0.5, 4.0, 9.0), 0.0)
        with self.assertRaises(ValueError):
            safety_stock(1.0, 1, 1)
        with self.assertRaises(ValueError):
            reorder_point(-1, 1, 1)


class TestSsPolicy(unittest.TestCase):
    def setUp(self):
        self.kwargs = dict(
            holding_cost=1.0,
            stockout_cost=6.0,
            fixed_order_cost=12.0,
            unit_cost=2.0,
            demand_values=[0, 1, 2, 3, 4],
            demand_probs=[0.1, 0.25, 0.3, 0.2, 0.15],
            horizon=6,
            x_max=14,
        )

    def test_solution_is_at_least_as_good_as_any_fixed_policy(self):
        solver = SsPolicySolver(**self.kwargs)
        pol = solver.solve()
        self.assertLess(pol.s, pol.S)
        self.assertGreaterEqual(pol.s, -1)
        n = solver.x_max + 1
        self.assertEqual(pol.order_up_to.shape, (n,))
        # enumerate fixed (s, S) policies on a coarse grid and compare
        best_fixed = min(
            solver.evaluate(s, S)
            for s in range(-1, 9)
            for S in range(s + 1, 12)
        )
        # finite-horizon DP may use a time-varying policy, so it can only do better
        self.assertLessEqual(pol.expected_cost, best_fixed + 1e-7)

    def test_policy_table_consistent_with_s_and_S(self):
        solver = SsPolicySolver(**self.kwargs)
        pol = solver.solve()
        for x in range(0, pol.S + 1):
            if x <= pol.s:
                self.assertGreater(pol.order_up_to[x], x)
                self.assertEqual(int(pol.order_up_to[x]), pol.S)
            else:
                self.assertEqual(int(pol.order_up_to[x]), x)
        # a stationary version of the policy cannot outperform the time-varying optimum
        self.assertGreaterEqual(solver.evaluate(pol.s, pol.S), pol.expected_cost - 1e-7)

    def test_no_ordering_when_order_cost_prohibitive(self):
        kw = dict(self.kwargs)
        kw["fixed_order_cost"] = 1e6
        solver = SsPolicySolver(**kw)
        pol = solver.solve()
        self.assertEqual(pol.s, -1)
        self.assertAlmostEqual(pol.expected_cost, solver.evaluate(-1, 1), places=8)

    def test_validation(self):
        with self.assertRaises(ValueError):
            SsPolicySolver(-1, 1, 1, 1, [0, 1], [0.5, 0.5], 3)
        with self.assertRaises(ValueError):
            SsPolicySolver(1, 1, 1, 1, [0, 1], [0.5, 0.4], 3)
        with self.assertRaises(ValueError):
            SsPolicySolver(1, 1, 1, 1, [0, 1], [0.5, 0.5], 0)
        with self.assertRaises(ValueError):
            SsPolicySolver(1, 1, 1, 1, [-1, 1], [0.5, 0.5], 3)
        with self.assertRaises(ValueError):
            SsPolicySolver(1, 1, 1, 1, [0, 5], [0.5, 0.5], 3, x_max=4)
        solver = SsPolicySolver(**self.kwargs)
        with self.assertRaises(ValueError):
            solver.evaluate(5, 5)
        with self.assertRaises(ValueError):
            solver.evaluate(-2, 3)


if __name__ == "__main__":
    unittest.main()
