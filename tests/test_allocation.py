import itertools
import unittest

import numpy as np

from causal_or.prescriptive import (
    allocate_divisible,
    allocate_indivisible_dp,
    allocate_indivisible_greedy,
    compare_allocation_policies,
)


def _brute_force(cate, cost, budget):
    n = len(cate)
    best = 0.0
    for mask in itertools.product([0, 1], repeat=n):
        sel = [i for i in range(n) if mask[i]]
        if sum(cost[i] for i in sel) <= budget + 1e-9:
            best = max(best, sum(cate[i] for i in sel))
    return best


class TestDivisible(unittest.TestCase):
    def test_fractional_knapsack_optimal(self):
        cate = np.array([10.0, 6.0, 4.0, -3.0])
        cost = np.array([10.0, 5.0, 5.0, 1.0])
        res = allocate_divisible(cate, cost, 7.0)
        # ratios: 1.0, 1.2, 0.8, -3.0 -> take all of item 1 (cost 5), then 0.2 of item 0
        self.assertAlmostEqual(res.total_benefit, 6.0 + 0.2 * 10.0)
        self.assertAlmostEqual(res.spend, 7.0)
        self.assertEqual(res.n_selected, 2)
        self.assertEqual(res.detail["fractional_units"], 1)
        self.assertFalse(res.selected[3])
        self.assertTrue(res.method.startswith("divisible"))
        self.assertIn("Uplift allocation", res.summary())

    def test_budget_edges(self):
        cate = np.array([5.0, 4.0])
        cost = np.array([3.0, 2.0])
        self.assertAlmostEqual(allocate_divisible(cate, cost, 0.0).total_benefit, 0.0)
        full = allocate_divisible(cate, cost, 100.0)
        self.assertAlmostEqual(full.total_benefit, 9.0)
        self.assertTrue(np.all(full.selected))
        self.assertAlmostEqual(full.fraction_spent, 5.0 / 100.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            allocate_divisible([1.0], [1.0, 2.0], 1.0)
        with self.assertRaises(ValueError):
            allocate_divisible([], [], 1.0)
        with self.assertRaises(ValueError):
            allocate_divisible([1.0], [-1.0], 1.0)
        with self.assertRaises(ValueError):
            allocate_divisible([1.0], [1.0], -1.0)
        with self.assertRaises(ValueError):
            allocate_divisible([np.nan], [1.0], 1.0)


class TestIndivisible(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(12):
            n = 9
            cate = rng.uniform(1, 20, n)
            cost = rng.integers(1, 12, n).astype(float)
            budget = float(rng.integers(10, 35))
            res = allocate_indivisible_dp(cate, cost, budget, units_per_cost=1.0)
            best = _brute_force(cate, cost, budget)
            self.assertAlmostEqual(res.total_benefit, best, places=6)
            self.assertLessEqual(res.spend, budget + 1e-9)
            self.assertTrue(np.all(cate[res.selected] > 0))
            self.assertEqual(res.n_selected, int(res.selected.sum()))

    def test_dp_ignores_nonpositive_and_overpriced(self):
        cate = np.array([10.0, -5.0, 7.0])
        cost = np.array([100.0, 1.0, 2.0])
        res = allocate_indivisible_dp(cate, cost, 5.0)
        np.testing.assert_array_equal(res.selected, [False, False, True])

    def test_greedy_never_beats_dp(self):
        rng = np.random.default_rng(1)
        for _ in range(10):
            n = 30
            cate = rng.uniform(0.1, 10, n)
            cost = rng.uniform(1, 10, n)
            budget = float(rng.uniform(5, 50))
            dp = allocate_indivisible_dp(cate, cost, budget, units_per_cost=100.0)
            gr = allocate_indivisible_greedy(cate, cost, budget)
            self.assertGreaterEqual(dp.total_benefit, gr.total_benefit - 1e-6)
            self.assertLessEqual(gr.spend, budget + 1e-9)

    def test_dp_edge_and_validation(self):
        res = allocate_indivisible_dp([5.0, 5.0], [1.0, 1.0], 0.0)
        self.assertEqual(res.total_benefit, 0.0)
        res2 = allocate_indivisible_dp([5.0, 5.0], [1.0, 1.0], 2.0)
        self.assertAlmostEqual(res2.total_benefit, 10.0)
        with self.assertRaises(ValueError):
            allocate_indivisible_dp([1.0], [1.0], 10.0, units_per_cost=0.0)
        with self.assertRaises(ValueError):
            allocate_indivisible_dp([1.0], [1.0], 10.0, units_per_cost=1e7)
        with self.assertRaises(ValueError):
            allocate_indivisible_greedy([1.0], [1.0], -0.5)

    def test_compare_policies(self):
        rng = np.random.default_rng(2)
        cate = rng.uniform(-1, 10, 40)
        cost = rng.uniform(1, 8, 40)
        rows = compare_allocation_policies(cate, cost, 40.0)
        names = [r["policy"] for r in rows]
        self.assertIn("greedy_ratio", names)
        self.assertIn("divisible_lp", names)
        by = {r["policy"]: r for r in rows}
        self.assertGreaterEqual(by["divisible_lp"]["benefit"] + 1e-9, by["greedy_ratio"]["benefit"])
        self.assertEqual(by["treat_none"]["benefit"], 0.0)
        if "knapsack_dp" in by:
            self.assertGreaterEqual(by["knapsack_dp"]["benefit"] + 1e-9, by["greedy_ratio"]["benefit"] - 1e-6)


if __name__ == "__main__":
    unittest.main()
