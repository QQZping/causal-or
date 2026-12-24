import unittest

import numpy as np
from scipy.optimize import linprog

from causal_or.ops.lp import LPResult, solve_lp


class TestSimplex(unittest.TestCase):
    def test_textbook_problem(self):
        r = solve_lp([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])
        self.assertEqual(r.status, "optimal")
        np.testing.assert_allclose(r.x, [2, 6], atol=1e-8)
        self.assertAlmostEqual(r.objective, 36.0, places=8)
        self.assertGreater(r.iterations, 0)
        np.testing.assert_allclose(r.duals, [0.0, 1.5, 1.0], atol=1e-8)

    def test_dual_matches_finite_difference(self):
        rng = np.random.default_rng(1)
        for _ in range(10):
            n, m = 5, 5
            c = rng.normal(size=n)
            A = np.abs(rng.normal(size=(m, n)))
            b = np.abs(rng.normal(size=m)) + 3.0
            r = solve_lp(c, A, b)
            self.assertEqual(r.status, "optimal")
            for k in range(m):
                e = np.zeros(m)
                e[k] = 1e-4
                fd = (solve_lp(c, A, b + e).objective - solve_lp(c, A, b - e).objective) / 2e-4
                self.assertAlmostEqual(r.duals[k], fd, delta=2e-3)

    def test_random_mixed_constraints_vs_scipy(self):
        rng = np.random.default_rng(2)
        for trial in range(40):
            n = 4
            m = int(rng.integers(2, 6))
            me = int(rng.integers(0, 3))
            c = rng.normal(size=n)
            x0 = np.abs(rng.normal(size=n))
            A = rng.normal(size=(m, n))
            b = A @ x0 + rng.uniform(0.2, 2.0, size=m)
            Aeq = rng.normal(size=(me, n))
            beq = Aeq @ x0
            mx = bool(trial % 2)
            r = solve_lp(c, A, b, Aeq, beq, maximize=mx)
            ref = linprog(-c if mx else c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * n, method="highs")
            if ref.status == 3:  # unbounded
                self.assertEqual(r.status, "unbounded")
                continue
            self.assertEqual(r.status, "optimal")
            expected = -ref.fun if mx else ref.fun
            self.assertAlmostEqual(r.objective, expected, delta=1e-5)

    def test_minimisation(self):
        # min x + 2y s.t. x + y >= 4, x <= 3  =>  x=3, y=1, objective 5
        r = solve_lp([1, 2], [[-1, -1], [1, 0]], [-4, 3], maximize=False)
        self.assertEqual(r.status, "optimal")
        self.assertAlmostEqual(r.objective, 5.0, places=8)
        np.testing.assert_allclose(r.x, [3, 1], atol=1e-8)

    def test_equality_constraint(self):
        r = solve_lp([2, 3], [[1, 1]], [10], A_eq=[[1, -1]], b_eq=[0])
        self.assertEqual(r.status, "optimal")
        np.testing.assert_allclose(r.x, [5, 5], atol=1e-8)
        self.assertAlmostEqual(r.objective, 25.0, places=6)

    def test_infeasible(self):
        r = solve_lp([1, 1], [[1, 1], [-1, -1]], [-3, -1])
        self.assertEqual(r.status, "infeasible")
        self.assertIsNone(r.x)
        self.assertIsNone(r.duals)

    def test_unbounded(self):
        r = solve_lp([1, 0], [[-1, 0]], [-1], maximize=True)
        self.assertEqual(r.status, "unbounded")
        self.assertIsNone(r.objective)

    def test_unconstrained(self):
        self.assertEqual(solve_lp([-1, -2]).status, "optimal")
        self.assertEqual(solve_lp([1, -2]).status, "unbounded")

    def test_bland_flag_and_iteration_budget(self):
        r1 = solve_lp([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18], bland=True)
        r2 = solve_lp([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18], bland=False)
        self.assertEqual(r1.status, "optimal")
        self.assertAlmostEqual(r1.objective, r2.objective, places=8)
        tight = solve_lp([1, 1], [[1, 1]], [1], max_iter=0)
        self.assertEqual(tight.status, "iteration_limit")

    def test_beale_cycling_example_terminates(self):
        # Classical cycling example for Dantzig's rule; the fallback to Bland must resolve it.
        c = [0.75, -150.0, 0.02, -6.0]
        A = [[0.25, -60.0, -0.04, 9.0], [0.5, -90.0, -0.02, 3.0], [0.0, 0.0, 1.0, 0.0]]
        b = [0.0, 0.0, 1.0]
        r = solve_lp(c, A, b)
        self.assertEqual(r.status, "optimal")
        self.assertAlmostEqual(r.objective, 0.05, places=8)
        self.assertLess(r.iterations, 100)
        rb = solve_lp(c, A, b, bland=True)
        self.assertAlmostEqual(rb.objective, r.objective, places=10)

    def test_validation(self):
        with self.assertRaises(ValueError):
            solve_lp([])
        with self.assertRaises(ValueError):
            solve_lp([1, 2], [[1, 2, 3]], [1])
        with self.assertRaises(ValueError):
            solve_lp([1, 2], [[1, 2]], [1, 2])
        with self.assertRaises(ValueError):
            solve_lp([1, 2], [[1, 2]], None)
        with self.assertRaises(ValueError):
            solve_lp([np.nan, 1], [[1, 1]], [1])


if __name__ == "__main__":
    unittest.main()
