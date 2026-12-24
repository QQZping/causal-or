import unittest

import numpy as np

from causal_or.datasets import maintenance_uplift
from causal_or.prescriptive import (
    compare_targeting_vs_blanket,
    schedule_maintenance,
    select_maintenance_portfolio,
)


class TestPortfolio(unittest.TestCase):
    def test_select_respects_budget_and_prefers_high_ratio(self):
        benefit = np.array([10.0, 3.0, 8.0, 1.0, 5.0])
        cost = np.array([10.0, 1.0, 8.0, 1.0, 2.0])
        res = select_maintenance_portfolio(benefit, cost, 12.0)
        self.assertLessEqual(res.spend, 12.0 + 1e-9)
        by_cost1 = (1.0 + 5.0) + 1.0  # items 1,4 cost 3 benefit 15; plus item 3 -> budget 4...
        # brute force
        best = 0.0
        for mask in range(32):
            sel = [i for i in range(5) if mask >> i & 1]
            if sum(cost[i] for i in sel) <= 12.0:
                best = max(best, sum(benefit[i] for i in sel))
        self.assertAlmostEqual(res.total_benefit, best, places=6)
        self.assertTrue(set(np.flatnonzero(res.selected)) >= {1})
        with self.assertRaises(ValueError):
            select_maintenance_portfolio([1.0], [1.0, 2.0], 1.0)
        with self.assertRaises(ValueError):
            select_maintenance_portfolio([], [], 1.0)
        with self.assertRaises(ValueError):
            select_maintenance_portfolio([1.0], [1.0], -1.0)


class TestScheduling(unittest.TestCase):
    def test_schedule_constraints(self):
        rng = np.random.default_rng(0)
        n = 40
        benefit = rng.uniform(1, 15, n)
        cost = rng.integers(1, 10, n).astype(float)
        sched = schedule_maintenance(benefit, cost, n_periods=5, budget_per_period=25.0, max_per_period=4)
        # no machine scheduled twice; every scheduled or deferred machine was selected
        flat = [i for items in sched.periods for i in items]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertFalse(set(flat) & set(sched.unscheduled))
        portfolio = select_maintenance_portfolio(benefit, cost, 5 * 25.0)
        chosen = set(np.flatnonzero(portfolio.selected).tolist())
        self.assertEqual(set(flat) | set(sched.unscheduled), chosen)
        # per-period budgets respected
        for t, items in enumerate(sched.periods):
            self.assertLessEqual(cost[items].sum() if items else 0.0, 25.0 + 1e-9)
            self.assertLessEqual(len(items), 4)
            self.assertAlmostEqual(sched.per_period_spend[t], cost[items].sum() if items else 0.0, places=6)
        self.assertLessEqual(sched.spend, sched.budget + 1e-9)
        self.assertAlmostEqual(sched.total_benefit, float(benefit[flat].sum()) if flat else 0.0)
        self.assertLessEqual(sched.total_benefit, sched.detail["portfolio_benefit"] + 1e-6)
        self.assertIn("MaintenanceSchedule", sched.summary())
        self.assertEqual(len(sched.flat_assignments()), len(flat))

    def test_benefit_driven_selection_beats_uniform(self):
        rng = np.random.default_rng(1)
        n = 60
        benefit = rng.uniform(0.5, 5.0, n)
        cost = np.full(n, 5.0)
        sched = schedule_maintenance(benefit, cost, n_periods=4, budget_per_period=40.0)
        selected = set(i for items in sched.periods for i in items)
        self.assertEqual(len(selected), 32)  # 8 machines per period
        # the selected machines must be the top-benefit ones (equal costs -> pure ranking)
        top = set(np.argsort(-benefit)[:32].tolist())
        self.assertEqual(selected, top)
        self.assertEqual(sched.unscheduled, [])

    def test_packing_can_defer_items(self):
        # 3 items of cost 6 cannot all fit into two periods of capacity 10
        benefit = np.array([9.0, 8.0, 7.0])
        cost = np.array([6.0, 6.0, 6.0])
        sched = schedule_maintenance(benefit, cost, n_periods=2, budget_per_period=10.0)
        # total budget 20 can select at most 3 items? pick 3 (cost 18) but pack max 1/period
        self.assertEqual(len(sched.unscheduled), 1)
        self.assertEqual(len(sched.flat_assignments()), 2)
        self.assertAlmostEqual(sched.total_benefit, 17.0)

    def test_end_to_end_with_estimated_uplift(self):
        ds = maintenance_uplift(n=4000, seed=3)
        X, T, y = ds.as_arrays()
        from causal_or.causal import XLearner

        learner = XLearner().fit(X, T, y)
        cate_hat = learner.predict_cate(X)
        rng = np.random.default_rng(4)
        cost = rng.integers(3, 12, len(T)).astype(float)
        sched = schedule_maintenance(cate_hat, cost, n_periods=6, budget_per_period=60.0)
        self.assertGreater(sched.total_benefit, 0.0)
        for t, items in enumerate(sched.periods):
            self.assertLessEqual(cost[items].sum() if items else 0.0, 60.0 + 1e-9)
        cmp = compare_targeting_vs_blanket(cate_hat, cost, n_periods=6, budget_per_period=60.0, n_random_draws=50, seed=1)
        self.assertGreaterEqual(cmp["targeted_benefit"], cmp["random_expected_benefit"] - 1e-6)
        self.assertGreater(cmp["targeted_vs_random_lift"], 0.0)
        for key in ("blanket_benefit", "random_p05_benefit"):
            self.assertIn(key, cmp)

    def test_validation(self):
        b = np.ones(5)
        c = np.ones(5)
        with self.assertRaises(ValueError):
            schedule_maintenance(b, c, n_periods=0, budget_per_period=1.0)
        with self.assertRaises(ValueError):
            schedule_maintenance(b, c, n_periods=2, budget_per_period=-1.0)
        with self.assertRaises(ValueError):
            schedule_maintenance(b, c, n_periods=2, budget_per_period=1.0, max_per_period=-1)
        with self.assertRaises(ValueError):
            schedule_maintenance([1.0], [1.0, 2.0], n_periods=2, budget_per_period=1.0)
        with self.assertRaises(ValueError):
            schedule_maintenance(b, -c, n_periods=2, budget_per_period=1.0)
        with self.assertRaises(ValueError):
            compare_targeting_vs_blanket([1.0], [1.0, 2.0], n_periods=2, budget_per_period=1.0)


if __name__ == "__main__":
    unittest.main()
