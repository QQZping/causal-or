import itertools
import random
import unittest

import numpy as np

from causal_or.ops import (
    best_fit_decreasing,
    bin_packing_exact,
    bin_packing_lower_bound,
    cut_stock,
    first_fit_decreasing,
)


def _brute_force_bins(items, capacity):
    """Minimum number of bins by recursive assignment."""
    items = sorted(items, reverse=True)
    n = len(items)
    best = n

    def dfs(k, loads):
        nonlocal best
        if len(loads) >= best:
            return
        if k == n:
            best = len(loads)
            return
        seen = set()
        for b in range(len(loads)):
            if loads[b] in seen:
                continue
            seen.add(loads[b])
            if loads[b] + items[k] <= capacity + 1e-9:
                loads[b] += items[k]
                dfs(k + 1, loads)
                loads[b] -= items[k]
        loads.append(items[k])
        dfs(k + 1, loads)
        loads.pop()

    dfs(0, [])
    return best


def _check_result(tc, res, items, capacity):
    tc.assertEqual(sorted(i for b in res.bins for i in b), list(range(len(items))))
    for load, b in zip(res.loads, res.bins):
        tc.assertAlmostEqual(load, float(sum(items[i] for i in b)))
        tc.assertLessEqual(load, capacity + 1e-9)


class TestHeuristics(unittest.TestCase):
    def test_lower_bound(self):
        self.assertEqual(bin_packing_lower_bound([44, 24, 24, 22, 21, 17, 8, 8, 6, 6], 100), 2)
        self.assertEqual(bin_packing_lower_bound([6, 6, 6, 6], 10), 4)  # big items dominate volume bound 3
        with self.assertRaises(ValueError):
            bin_packing_lower_bound([], 10)
        with self.assertRaises(ValueError):
            bin_packing_lower_bound([5.0, 11.0], 10)
        with self.assertRaises(ValueError):
            bin_packing_lower_bound([1.0], 0)
        with self.assertRaises(ValueError):
            bin_packing_lower_bound([1.0, -2.0], 5)

    def test_classic_instance_ffd_bfd(self):
        items = [44, 24, 24, 22, 21, 17, 8, 8, 6, 6]
        for fn in (first_fit_decreasing, best_fit_decreasing):
            res = fn(items, 100.0)
            _check_result(self, res, items, 100.0)
            self.assertEqual(res.n_bins, 2)
            self.assertEqual(res.lower_bound, 2)
            self.assertAlmostEqual(res.gap, 0.0)
            self.assertIn("bins", res.summary())
        self.assertEqual(first_fit_decreasing(items, 100.0).method, "first_fit_decreasing")
        self.assertEqual(best_fit_decreasing(items, 100.0).method, "best_fit_decreasing")

    def test_heuristics_never_below_lower_bound(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            items = rng.uniform(1, 10, 25)
            cap = 12.0
            for fn in (first_fit_decreasing, best_fit_decreasing):
                res = fn(items, cap)
                _check_result(self, res, items, cap)
                self.assertGreaterEqual(res.n_bins, res.lower_bound)
                self.assertGreaterEqual(res.gap, 0.0)


class TestExact(unittest.TestCase):
    def test_exact_matches_brute_force_small(self):
        rng = np.random.default_rng(1)
        for _ in range(6):
            n = 8
            items = rng.integers(2, 10, n).astype(float)
            cap = 12.0
            res = bin_packing_exact(items, cap)
            best = _brute_force_bins(list(items), cap)
            self.assertEqual(res.n_bins, best)
            self.assertTrue(res.optimal)
            _check_result(self, res, items, cap)
            self.assertEqual(res.method, "exact-dfs")
            ffd = first_fit_decreasing(items, cap)
            self.assertLessEqual(res.n_bins, ffd.n_bins)

    def test_exact_finds_improvement_over_ffd(self):
        # classic FFD-suboptimal instance: capacity 10, items [4,4,4,4,4,3,3,3,3,3]? use known
        # example where FFD uses more bins than optimal: cap 10, [6, 5, 5, 4, 4, 4, 3, 3, 3, 3]
        items = [6.0, 5.0, 5.0, 4.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0]
        cap = 10.0
        ffd = first_fit_decreasing(items, cap)
        exact = bin_packing_exact(items, cap)
        self.assertLessEqual(exact.n_bins, ffd.n_bins)
        self.assertEqual(exact.n_bins, _brute_force_bins(items, cap))
        # solution is feasible and all items are packed
        _check_result(self, exact, items, cap)

    def test_exact_trivial_and_validation(self):
        res = bin_packing_exact([1.0, 1.0, 1.0], 1.0)
        self.assertEqual(res.n_bins, 3)
        res_one = bin_packing_exact([2.0, 3.0], 10.0)
        self.assertEqual(res_one.n_bins, 1)
        with self.assertRaises(ValueError):
            bin_packing_exact([], 5.0)
        with self.assertRaises(ValueError):
            bin_packing_exact([1.0, 6.0], 5.0)


class TestCutStock(unittest.TestCase):
    def test_basic_cutting(self):
        out = cut_stock([40, 30, 20, 10], 100.0)
        self.assertEqual(out["n_stock"], 1)
        self.assertAlmostEqual(out["total_waste"], 0.0)
        self.assertAlmostEqual(out["utilization"], 1.0)
        self.assertEqual(sorted(i for p in out["patterns"] for i in p), [0, 1, 2, 3])

    def test_kerf_reduces_capacity(self):
        no_kerf = cut_stock([40, 30, 20, 10], 100.0, kerf=0.0)
        with_kerf = cut_stock([40, 30, 20, 10], 100.0, kerf=2.0)
        self.assertEqual(no_kerf["n_stock"], 1)
        self.assertEqual(with_kerf["n_stock"], 2)
        self.assertGreater(with_kerf["total_waste"], 0.0)
        self.assertLess(with_kerf["utilization"], 1.0)
        self.assertEqual(sorted(i for p in with_kerf["patterns"] for i in p), [0, 1, 2, 3])
        # every used bar respects capacity including kerf
        for load in with_kerf["bar_usage"]:
            self.assertLessEqual(load, 100.0 + 1e-9)

    def test_validation(self):
        with self.assertRaises(ValueError):
            cut_stock([120.0, 10.0], 100.0)
        with self.assertRaises(ValueError):
            cut_stock([10.0], 100.0, kerf=-1.0)
        with self.assertRaises(ValueError):
            cut_stock([10.0, 95.0], 100.0, kerf=6.0)
        with self.assertRaises(ValueError):
            cut_stock([], 100.0)


if __name__ == "__main__":
    unittest.main()
