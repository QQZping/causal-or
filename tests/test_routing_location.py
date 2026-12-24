import itertools
import unittest

import numpy as np
from scipy.optimize import minimize

from causal_or.ops import (
    clarke_wright_savings,
    distance_matrix,
    geometric_median,
    held_karp_exact,
    k_median,
    mst_lower_bound,
    nearest_neighbour_tour,
    p_median_exact,
    path_length,
    singleton_routes_distance,
    solve_tsp,
    sweep_algorithm,
    two_opt,
)


def _points(n, seed=0, scale=100.0):
    return np.random.default_rng(seed).uniform(0, scale, size=(n, 2))


class TestTSP(unittest.TestCase):
    def test_distance_and_path(self):
        pts = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 4.0]])
        D = distance_matrix(pts)
        self.assertAlmostEqual(D[0, 1], 5.0)
        np.testing.assert_allclose(D, D.T)
        np.testing.assert_allclose(np.diag(D), 0.0)
        self.assertAlmostEqual(path_length([0, 1, 2], D), 5.0 + 3.0 + 4.0)
        with self.assertRaises(ValueError):
            path_length([0, 1], D)
        with self.assertRaises(ValueError):
            distance_matrix(np.array([[0.0, 0.0]]))

    def test_nearest_neighbour(self):
        D = distance_matrix(_points(15, seed=1))
        tour = nearest_neighbour_tour(D, start=0)
        self.assertEqual(tour[0], 0)
        self.assertEqual(sorted(tour), list(range(15)))
        self.assertEqual(nearest_neighbour_tour(D, start=4)[0], 4)
        with self.assertRaises(ValueError):
            nearest_neighbour_tour(np.ones((2, 3)), 0)
        with self.assertRaises(ValueError):
            nearest_neighbour_tour(D, start=99)

    def test_two_opt_improves_and_no_improving_move(self):
        D = distance_matrix(_points(25, seed=2))
        tour = nearest_neighbour_tour(D)
        improved, length = two_opt(tour, D)
        self.assertLessEqual(length, path_length(tour, D) + 1e-9)
        self.assertEqual(sorted(improved), list(range(25)))
        self.assertAlmostEqual(length, path_length(improved, D), places=9)
        n = len(improved)
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                a, b = improved[i - 1], improved[i]
                c, d = improved[k], improved[(k + 1) % n]
                delta = (D[a, c] + D[b, d]) - (D[a, b] + D[c, d])
                self.assertGreaterEqual(delta, -1e-7)

    def test_exact_matches_brute_force(self):
        pts = _points(7, seed=3)
        D = distance_matrix(pts)
        exact_tour, exact_len = held_karp_exact(D)
        best = min(path_length(list(p), D) for p in itertools.permutations(range(7)))
        self.assertAlmostEqual(exact_len, best, places=8)
        self.assertAlmostEqual(path_length(exact_tour, D), exact_len, places=8)
        self.assertEqual(exact_tour[0], 0)
        self.assertEqual(sorted(exact_tour), list(range(7)))

    def test_solve_tsp_methods_and_bounds(self):
        pts = _points(12, seed=4)
        D = distance_matrix(pts)
        exact = solve_tsp(pts, "exact")
        nn = solve_tsp(pts, "nn")
        two = solve_tsp(pts, "nn_2opt")
        self.assertTrue(exact.exact)
        self.assertEqual(exact.method, "exact")
        self.assertLessEqual(two.length, nn.length + 1e-9)
        self.assertLessEqual(exact.length, two.length + 1e-9)
        bound = mst_lower_bound(D)
        self.assertLessEqual(bound, exact.length + 1e-9)
        self.assertAlmostEqual(nn.lower_bound, bound)
        self.assertGreaterEqual(two.gap, 0.0)
        self.assertIn("TSP", two.summary())
        # matrix input behaves like point input
        same = solve_tsp(D, "nn_2opt")
        self.assertAlmostEqual(same.length, two.length)
        with self.assertRaises(ValueError):
            solve_tsp(pts, "magic")
        with self.assertRaises(ValueError):
            held_karp_exact(np.ones((16, 16)))
        tour2, len2 = held_karp_exact(np.array([[0.0, 1.0], [1.0, 0.0]]))
        self.assertEqual(sorted(tour2), [0, 1])
        self.assertAlmostEqual(len2, 2.0)

    def test_mst_bound(self):
        D = distance_matrix(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]))
        self.assertAlmostEqual(mst_lower_bound(D), 3.0)
        self.assertAlmostEqual(solve_tsp(D, "exact").length, 4.0)


class TestVRP(unittest.TestCase):
    def setUp(self):
        self.pts = _points(16, seed=5)
        self.D = distance_matrix(self.pts)
        self.dem = np.random.default_rng(5).integers(1, 8, size=16).astype(float)
        self.dem[0] = 0.0
        self.cap = 20.0

    def _check(self, res):
        self.assertEqual(sorted(c for r in res.routes for c in r), list(range(1, 16)))
        self.assertEqual(res.n_vehicles, len(res.routes))
        for r, load in zip(res.routes, res.route_loads):
            self.assertAlmostEqual(load, float(self.dem[r].sum()))
            self.assertLessEqual(load, self.cap + 1e-9)
        # total distance recomputed from routes
        total = 0.0
        for r in res.routes:
            seq = [0] + r + [0]
            total += sum(self.D[seq[k], seq[k + 1]] for k in range(len(seq) - 1))
        self.assertAlmostEqual(res.total_distance, total, places=8)
        self.assertAlmostEqual(res.total_demand, float(self.dem[1:].sum()))
        self.assertIn("VRP", res.summary())

    def test_clarke_wright(self):
        res = clarke_wright_savings(self.D, self.dem, self.cap)
        self._check(res)
        self.assertLess(res.total_distance, singleton_routes_distance(self.D, 0))
        self.assertEqual(res.method, "clarke_wright")

    def test_sweep(self):
        res = sweep_algorithm(self.pts, self.dem, self.cap)
        self._check(res)
        self.assertLess(res.total_distance, singleton_routes_distance(self.D, 0))
        self.assertEqual(res.method, "sweep")

    def test_validation(self):
        with self.assertRaises(ValueError):
            clarke_wright_savings(self.D, self.dem[:-1], self.cap)
        with self.assertRaises(ValueError):
            clarke_wright_savings(self.D, -self.dem, self.cap)
        with self.assertRaises(ValueError):
            clarke_wright_savings(self.D, self.dem, 0.0)
        bad = self.dem.copy()
        bad[1] = 50.0
        with self.assertRaises(ValueError):
            clarke_wright_savings(self.D, bad, self.cap)
        with self.assertRaises(ValueError):
            sweep_algorithm(self.pts[:, :1], self.dem, self.cap)
        with self.assertRaises(ValueError):
            sweep_algorithm(self.pts, self.dem[:-1], self.cap)
        with self.assertRaises(ValueError):
            clarke_wright_savings(self.D, self.dem, self.cap, depot=99)
        with self.assertRaises(ValueError):
            sweep_algorithm(self.pts, bad, self.cap)


class TestLocation(unittest.TestCase):
    def test_geometric_median_symmetric_and_1d(self):
        pts = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        res = geometric_median(pts)
        np.testing.assert_allclose(res.point, [0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(res.objective, 4.0, delta=1e-5)
        line = np.array([[0.0], [1.0], [2.0], [10.0]])
        res1 = geometric_median(line)
        # any point in [1, 2] minimises the sum of absolute deviations (value 11)
        self.assertGreaterEqual(float(res1.point[0]), 1.0 - 1e-6)
        self.assertLessEqual(float(res1.point[0]), 2.0 + 1e-6)
        self.assertAlmostEqual(res1.objective, 11.0, delta=1e-6)
        w = np.array([1.0, 1.0, 1.0, 5.0])
        res_w = geometric_median(line, weights=w)
        self.assertAlmostEqual(float(res_w.point[0]), 10.0, delta=1e-6)
        self.assertAlmostEqual(res_w.objective, float(np.sum(np.abs(line[:, 0] - 10.0) * w)))
        self.assertIn("facility location", res.summary())

    def test_geometric_median_matches_scipy(self):
        rng = np.random.default_rng(1)
        P = rng.normal(size=(30, 2))
        w = rng.uniform(0.5, 3.0, 30)
        ours = geometric_median(P, weights=w)
        obj = lambda x: float(np.sum(w * np.sqrt(np.sum((P - x) ** 2, axis=1))))
        ref = minimize(obj, P.mean(axis=0), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000})
        self.assertLessEqual(ours.objective, obj(ref.x) + 1e-4)
        self.assertAlmostEqual(ours.objective, ref.fun, delta=1e-3)

    def test_geometric_median_at_data_point_and_validation(self):
        pts = np.array([[0.0], [1.0], [10.0]])
        res = geometric_median(pts, weights=np.array([1.0, 10.0, 1.0]))
        self.assertAlmostEqual(float(res.point[0]), 1.0, delta=1e-7)  # weight dominates gradient
        single = geometric_median(np.array([[3.0, 4.0]]))
        self.assertAlmostEqual(single.objective, 0.0)
        with self.assertRaises(ValueError):
            geometric_median(np.ones((0, 2)))
        with self.assertRaises(ValueError):
            geometric_median(np.array([[1.0, np.nan]]))
        with self.assertRaises(ValueError):
            geometric_median(pts, weights=np.array([1.0, -1.0, 1.0]))
        with self.assertRaises(ValueError):
            geometric_median(pts, weights=np.array([1.0, 1.0]))

    def test_k_median_clusters(self):
        rng = np.random.default_rng(2)
        centers_true = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 9.0]])
        pts = np.vstack([c + rng.normal(scale=0.4, size=(30, 2)) for c in centers_true])
        res = k_median(pts, 3, n_init=5, seed=0)
        self.assertEqual(res.centers.shape, (3, 2))
        self.assertEqual(res.total_cost, res.total_cost)  # finite
        found = res.centers[np.lexsort((res.centers[:, 1], res.centers[:, 0]))]
        for c in centers_true:
            self.assertLess(np.min(np.sqrt(np.sum((found - c) ** 2, axis=1))), 0.6)
        self.assertLess(res.total_cost, 60.0)
        self.assertIn("k-median", res.summary())
        # k = n: every point is its own centre, cost 0
        small = pts[:6]
        res0 = k_median(small, 6, n_init=1, seed=0)
        self.assertAlmostEqual(res0.total_cost, 0.0, places=8)

    def test_k_median_beats_random_centers(self):
        rng = np.random.default_rng(3)
        pts = rng.normal(size=(40, 2))
        res = k_median(pts, 4, n_init=3, seed=1)
        D = distance_matrix(pts)
        # compute cost of using raw data points as centres
        idx = rng.choice(40, 4, replace=False)
        data_cost = float(np.sum(np.min(D[:, idx], axis=1)))
        self.assertLessEqual(res.total_cost, data_cost + 1e-9)
        self.assertTrue(np.all(res.assignment >= 0))

    def test_p_median_exact_reference(self):
        rng = np.random.default_rng(4)
        pts = rng.uniform(0, 10, size=(10, 2))
        w = rng.integers(1, 5, size=10).astype(float)
        exact = p_median_exact(pts, w, 3)
        # independent brute force over all 3-site subsets
        D = distance_matrix(pts)
        brute = min(float(np.sum(w * np.min(D[:, list(S)], axis=1))) for S in itertools.combinations(range(10), 3))
        self.assertAlmostEqual(exact["cost"], brute, places=8)
        self.assertEqual(len(exact["sites"]), 3)
        # continuous k-median centres are free to sit anywhere, so the heuristic cost can
        # be (and generally is) below the discrete p-median optimum
        heur = k_median(pts, 3, demands=w, n_init=8, seed=0)
        self.assertLessEqual(heur.total_cost, exact["cost"] + 1e-6)
        with self.assertRaises(ValueError):
            p_median_exact(pts[:5], w[:5], 2, candidate_indices=[0])
        with self.assertRaises(ValueError):
            p_median_exact(pts, w, 11)
        with self.assertRaises(ValueError):
            k_median(pts, 0)
        with self.assertRaises(ValueError):
            k_median(pts, 11)
        with self.assertRaises(ValueError):
            k_median(pts, 2, demands=-np.ones(10))


if __name__ == "__main__":
    unittest.main()
