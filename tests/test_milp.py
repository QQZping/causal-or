import itertools
import unittest

import numpy as np

from causal_or.ops.milp import (
    branch_and_bound,
    facility_location,
    knapsack,
    knapsack_dp,
)


class TestKnapsack(unittest.TestCase):
    def test_matches_dynamic_programming(self):
        rng = np.random.default_rng(0)
        for _ in range(8):
            n = 10
            v = rng.uniform(1, 20, n)
            w = rng.integers(1, 15, n)
            cap = int(w.sum() * 0.4)
            r = knapsack(v, w, cap)
            self.assertEqual(r.status, "optimal")
            dp_val, dp_sel = knapsack_dp(v, w, cap)
            self.assertAlmostEqual(r.objective, dp_val, places=7)
            # feasibility and consistency of the selected subset
            sel = [j for j in range(n) if r.x[j] > 0.5]
            self.assertLessEqual(int(w[sel].sum()), cap)
            self.assertAlmostEqual(float(v[sel].sum()), r.objective, places=7)
            self.assertGreaterEqual(len(sel), 0)
            self.assertAlmostEqual(float(v[dp_sel].sum()), dp_val, places=7)

    def test_trivial_cases(self):
        r = knapsack([5, 10], [5, 10], 5)
        self.assertEqual(r.objective, 5.0)
        r0 = knapsack([5, 10], [10, 10], 1)
        self.assertEqual(r0.objective, 0.0)
        self.assertEqual(r.nodes >= 1, True)

    def test_minimisation_sense(self):
        r = knapsack([5, 10], [10, 10], 5, maximize=False)
        self.assertEqual(r.objective, 0.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            knapsack([], [], 1)
        with self.assertRaises(ValueError):
            knapsack([1, 2], [0, 1], 1)
        with self.assertRaises(ValueError):
            knapsack([1, 2], [1], 1)
        with self.assertRaises(ValueError):
            branch_and_bound([1], [[1]], [1], [1], bounds=[(0, None)])
        with self.assertRaises(ValueError):
            branch_and_bound([1], [[1]], [1], [1], bounds=[(1, 0)])


class TestBranchAndBound(unittest.TestCase):
    def test_small_integer_program_by_enumeration(self):
        # max 3x + 2y s.t. 2x + y <= 6, x + 2y <= 5, x,y integer >= 0
        r = branch_and_bound([3, 2], [[2, 1], [1, 2]], [6, 5], [1, 1], bounds=[(0, 10), (0, 10)])
        self.assertEqual(r.status, "optimal")
        best = max(
            3 * x + 2 * y
            for x in range(11)
            for y in range(11)
            if 2 * x + y <= 6 and x + 2 * y <= 5
        )
        self.assertAlmostEqual(r.objective, best, places=8)
        self.assertIsNotNone(r.lp_bound)
        self.assertGreaterEqual(r.lp_bound, r.objective - 1e-8)

    def test_infeasible(self):
        r = branch_and_bound([1], [[1], [-1]], [0, -2], [1], bounds=[(0, 5)])
        self.assertEqual(r.status, "infeasible")
        self.assertIsNone(r.x)

    def test_node_limit(self):
        rng = np.random.default_rng(1)
        n = 25
        r = branch_and_bound(rng.uniform(1, 30, n), rng.uniform(1, 10, (1, n)), [rng.uniform(20, 60)], [1] * n,
                             bounds=[(0, 1)] * n, max_nodes=2)
        self.assertIn(r.status, ("node_limit", "optimal"))


class TestFacilityLocation(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(4)
        m, k = 3, 4
        fc = rng.uniform(5, 15, m)
        tc = rng.uniform(1, 8, (m, k))
        demand = rng.uniform(0.5, 2.0, k)
        r = facility_location(fc, tc, demand)
        self.assertEqual(r.status, "optimal")
        best = np.inf
        for mask in itertools.product([0, 1], repeat=m):
            if not any(mask):
                continue
            cost = sum(fc[i] for i in range(m) if mask[i])
            for j in range(k):
                cost += min(tc[i, j] for i in range(m) if mask[i]) * demand[j]
            best = min(best, cost)
        self.assertAlmostEqual(r.objective, best, places=6)

    def test_capacity_restricts_assignment(self):
        fc = np.array([1.0, 1.0])
        tc = np.array([[1.0, 5.0], [5.0, 1.0]])
        demand = np.array([4.0, 4.0])
        r = facility_location(fc, tc, demand, capacity=[4.0, 4.0])
        self.assertEqual(r.status, "optimal")
        # both facilities must open; each serves the nearby customer
        self.assertAlmostEqual(r.objective, 1 + 1 + 4 + 4, places=6)

    def test_validation(self):
        with self.assertRaises(ValueError):
            facility_location([1, 2], [[1, 2], [3, 4], [5, 6]], [1])
        with self.assertRaises(ValueError):
            facility_location([1], [[1, 2]], [1], capacity=[1, 2])
        with self.assertRaises(ValueError):
            facility_location([1], [[1, -2]], [1])


if __name__ == "__main__":
    unittest.main()
