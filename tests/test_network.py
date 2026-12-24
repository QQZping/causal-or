import itertools
import unittest

import numpy as np
from scipy.optimize import linprog

from causal_or.ops.network import hungarian, max_flow, min_cost_flow, transportation


class TestMaxFlow(unittest.TestCase):
    def test_clrs_example(self):
        # CLRS Figure 26.1: s=0, t=5, maximum flow 23
        cap = np.zeros((6, 6))
        edges = {
            (0, 1): 16, (0, 2): 13, (1, 2): 10, (2, 1): 4, (1, 3): 12,
            (3, 2): 9, (2, 4): 14, (4, 3): 7, (3, 5): 20, (4, 5): 4,
        }
        for (u, v), c in edges.items():
            cap[u, v] = c
        r = max_flow(cap, 0, 5)
        self.assertAlmostEqual(r.value, 23.0, places=9)
        self.assertAlmostEqual(r.min_cut_capacity, r.value, places=9)
        self.assertIn(0, r.source_side)
        self.assertIn(5, r.sink_side)
        # flow conservation at internal nodes
        for v in range(1, 5):
            self.assertAlmostEqual(r.flow[:, v].sum(), r.flow[v, :].sum(), places=9)
        # capacity constraints
        self.assertTrue(np.all(r.flow <= cap + 1e-9))
        self.assertTrue(np.all(r.flow >= -1e-9))

    def test_dict_input_and_disconnected(self):
        r = max_flow({(0, 1): 3, (1, 2): 2, (0, 3): 1}, 0, 2)
        self.assertAlmostEqual(r.value, 2.0)
        r2 = max_flow({(0, 1): 3}, 0, 2)
        self.assertAlmostEqual(r2.value, 0.0)
        self.assertEqual(r2.min_cut_capacity, 0.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            max_flow([[0, -1], [0, 0]], 0, 1)
        with self.assertRaises(ValueError):
            max_flow([[0, 1], [0, 0]], 0, 0)
        with self.assertRaises(ValueError):
            max_flow(np.zeros((2, 3)), 0, 1)


class TestMinCostFlow(unittest.TestCase):
    def test_simple_supply_chain(self):
        # 2 plants -> 2 markets: plant A=10 units, B=10; markets 1=8, 2=12
        # costs: A->1: 2, A->2: 4, B->1: 3, B->2: 1  => cheapest: A->2 4? compare
        # optimal: B->2 12 capped at 10, A->1 8, remaining 2 from A->2; check total
        edges = [
            (0, 2, 10, 2), (0, 3, 10, 4),
            (1, 2, 10, 3), (1, 3, 10, 1),
        ]
        r = min_cost_flow(4, edges, source=0, sink=3, supply=[10, 10, -8, -12])
        self.assertEqual(r.status, "optimal")
        # brute force: A->1=a, A->2=10-a, B->1=8-a, B->2=2+a  (a in [0,8])
        best = min(2 * a + 4 * (10 - a) + 3 * (8 - a) + 1 * (2 + a) for a in range(9))
        self.assertAlmostEqual(r.cost, best, places=9)

    def test_required_flow_infeasible(self):
        r = min_cost_flow(3, [(0, 1, 5, 1)], 0, 2, required_flow=1)
        self.assertEqual(r.status, "infeasible")

    def test_required_flow_uses_reverse_arcs(self):
        # two parallel paths, cheaper one through intermediate node
        edges = [(0, 1, 5, 1), (1, 3, 5, 1), (0, 2, 5, 10), (2, 3, 5, 10), (1, 2, 5, 0)]
        r = min_cost_flow(4, edges, 0, 3, required_flow=8)
        self.assertEqual(r.status, "optimal")
        self.assertAlmostEqual(r.total_flow, 8.0)
        self.assertAlmostEqual(r.cost, 5 * 2 + 3 * 20, places=6)


class TestTransportation(unittest.TestCase):
    def test_matches_linprog(self):
        rng = np.random.default_rng(3)
        for _ in range(10):
            m, k = 3, 4
            supply = rng.integers(5, 30, m).astype(float)
            demand = rng.integers(1, 15, k).astype(float)
            scale = supply.sum() / demand.sum()
            demand = np.round(demand * scale, 0)
            demand[0] += supply.sum() - demand.sum()  # balance
            if demand[0] < 0:
                continue
            C = rng.uniform(1, 20, (m, k))
            cost, ship = transportation(C, supply, demand)
            self.assertAlmostEqual(ship.sum(), supply.sum(), places=6)
            np.testing.assert_allclose(ship.sum(axis=0), demand, atol=1e-6)
            np.testing.assert_allclose(ship.sum(axis=1), supply, atol=1e-6)
            self.assertAlmostEqual((ship * C).sum(), cost, places=6)
            # reference via linprog
            cvec = C.reshape(-1)
            A_eq = []
            b_eq = []
            for i in range(m):
                row = np.zeros(m * k)
                row[i * k:(i + 1) * k] = 1
                A_eq.append(row)
                b_eq.append(supply[i])
            for j in range(k):
                row = np.zeros(m * k)
                row[j::k] = 1
                A_eq.append(row)
                b_eq.append(demand[j])
            ref = linprog(cvec, A_eq=np.array(A_eq), b_eq=np.array(b_eq), bounds=[(0, None)] * (m * k), method="highs")
            self.assertAlmostEqual(cost, ref.fun, delta=1e-6)

    def test_unbalanced_raises(self):
        with self.assertRaises(ValueError):
            transportation([[1, 2]], [1], [1, 1])
        with self.assertRaises(ValueError):
            transportation([[1, 2]], [1, 0], [1, 1])
        with self.assertRaises(ValueError):
            transportation([[1, 2]], [1, 1], [1, 1])


class TestHungarian(unittest.TestCase):
    def test_square_against_brute_force(self):
        rng = np.random.default_rng(5)
        for _ in range(8):
            n = 5
            C = rng.uniform(1, 30, (n, n))
            total, assign = hungarian(C)
            best = min(sum(C[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
            self.assertAlmostEqual(total, best, places=7)
            self.assertEqual(sorted(assign.tolist()), list(range(n)))

    def test_rectangular(self):
        rng = np.random.default_rng(6)
        C = rng.uniform(1, 10, (3, 5))
        total, assign = hungarian(C)
        self.assertEqual(len(assign), 3)
        self.assertEqual(len(set(assign.tolist())), 3)
        best = min(sum(C[i, c] for i, c in enumerate(cols)) for cols in itertools.permutations(range(5), 3))
        self.assertAlmostEqual(total, best, places=7)
        # more rows than columns
        C2 = rng.uniform(1, 10, (5, 3))
        total2, assign2 = hungarian(C2)
        self.assertEqual(len(assign2), 5)
        used = [c for c in assign2.tolist() if c >= 0]
        self.assertEqual(len(used), 3)
        self.assertAlmostEqual(total2, sum(C2[i, c] for i, c in enumerate(assign2) if c >= 0), places=7)

    def test_handles_negatives_and_validation(self):
        C = np.array([[5.0, -3.0], [2.0, 4.0]])
        total, assign = hungarian(C)
        self.assertAlmostEqual(total, -1.0)  # assign (row0->col1, row1->col0): -3 + 2
        with self.assertRaises(ValueError):
            hungarian(np.zeros((0, 3)))
        with self.assertRaises(ValueError):
            hungarian([1, 2, 3])


if __name__ == "__main__":
    unittest.main()
