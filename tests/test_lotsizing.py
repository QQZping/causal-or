import unittest

import numpy as np

from causal_or.ops import (
    brute_force_lot_sizing,
    least_unit_cost,
    lot_for_lot,
    silver_meal,
    wagner_whitin,
)


class TestWagnerWhitin(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for _ in range(12):
            T = int(rng.integers(4, 9))
            d = rng.integers(0, 15, T).astype(float)
            K = float(rng.choice([20.0, 50.0, 120.0]))
            h = float(rng.choice([0.5, 2.0, 5.0]))
            ww = wagner_whitin(d, K, h)
            bf = brute_force_lot_sizing(d, K, h)
            self.assertAlmostEqual(ww.total_cost, bf.total_cost, places=7)
            self.assertLessEqual(ww.total_cost, lot_for_lot(d, K, h).total_cost + 1e-7)
            # orders satisfy demand exactly and are placed in increasing periods
            covered = np.zeros(d.size)
            periods = [p for p, _ in ww.orders]
            self.assertEqual(periods, sorted(periods))
            for t, q in ww.orders:
                self.assertGreater(q, 0)
            self.assertAlmostEqual(float(sum(q for _, q in ww.orders)), float(d.sum()))

    def test_extreme_costs(self):
        d = np.array([10.0, 20.0, 30.0, 40.0])
        # zero setup cost: order every period (holding avoided)
        free = wagner_whitin(d, 0.0, 2.0)
        self.assertEqual(len(free.orders), 4)
        self.assertAlmostEqual(free.total_cost, 0.0)
        # zero holding cost: one order at the start covers everything
        no_hold = wagner_whitin(d, 50.0, 0.0)
        self.assertEqual(len(no_hold.orders), 1)
        self.assertEqual(no_hold.orders[0], (0, 100.0))
        self.assertAlmostEqual(no_hold.total_cost, 50.0)

    def test_unit_cost_linearity(self):
        d = np.array([5.0, 0.0, 12.0, 3.0])
        a = wagner_whitin(d, 40.0, 1.5)
        b = wagner_whitin(d, 40.0, 1.5, unit_cost=3.0)
        self.assertAlmostEqual(b.total_cost, a.total_cost + 3.0 * d.sum(), places=9)
        self.assertAlmostEqual(b.total_cost, b.setup_cost + b.holding_cost + b.unit_cost, places=9)
        # zero-demand periods do not produce empty orders
        self.assertTrue(all(q > 0 for _, q in a.orders))
        self.assertEqual(sum(q for _, q in a.orders), float(d.sum()))

    def test_validation_and_summary(self):
        with self.assertRaises(ValueError):
            wagner_whitin([], 10, 1)
        with self.assertRaises(ValueError):
            wagner_whitin([5.0, -1.0], 10, 1)
        with self.assertRaises(ValueError):
            wagner_whitin([5.0], -1.0, 1)
        with self.assertRaises(ValueError):
            wagner_whitin([5.0], 10, -1.0)
        with self.assertRaises(ValueError):
            brute_force_lot_sizing(np.ones(16), 10, 1)
        r = wagner_whitin([10.0, 20.0], 50.0, 2.0, unit_cost=1.0)
        self.assertEqual(r.n_orders, len(r.orders))
        self.assertIn("wagner_whitin", r.summary())
        self.assertEqual(len(r.period_costs), r.n_orders)


class TestHeuristics(unittest.TestCase):
    def test_heuristics_above_optimal(self):
        rng = np.random.default_rng(1)
        for _ in range(25):
            T = int(rng.integers(6, 15))
            d = rng.integers(0, 20, T).astype(float)
            K = 60.0
            h = 2.0
            ww = wagner_whitin(d, K, h)
            sm = silver_meal(d, K, h)
            luc = least_unit_cost(d, K, h)
            for res in (sm, luc):
                self.assertGreaterEqual(res.total_cost, ww.total_cost - 1e-7)
                self.assertAlmostEqual(sum(q for _, q in res.orders), float(d.sum()), places=8)
                self.assertEqual([p for p, _ in res.orders], sorted(p for p, _ in res.orders))
                self.assertTrue(all(q > 0 for _, q in res.orders))
            self.assertGreaterEqual(sm.total_cost, ww.total_cost - 1e-7)

    def test_hand_example(self):
        d = np.array([10.0, 20.0, 30.0, 40.0])
        K, h = 50.0, 2.0
        # single order covering all: 50 + 2*(1*20 + 2*30 + 3*40) = 50 + 2*200 = 450
        one_order = wagner_whitin(d, K, h, unit_cost=0.0)
        self.assertLessEqual(one_order.total_cost, 450.0 + 1e-9)
        brute = brute_force_lot_sizing(d, K, h)
        self.assertAlmostEqual(one_order.total_cost, brute.total_cost)
        sm = silver_meal(d, K, h)
        self.assertEqual(sm.method, "silver_meal")
        self.assertIn("silver_meal", sm.summary())
        luc = least_unit_cost(d, K, h)
        self.assertEqual(luc.method, "least_unit_cost")

    def test_zero_demand_handling(self):
        d = np.array([0.0, 0.0, 25.0, 0.0, 10.0, 0.0])
        for fn in (wagner_whitin, silver_meal, least_unit_cost):
            res = fn(d, 40.0, 1.0)
            self.assertAlmostEqual(sum(q for _, q in res.orders), 35.0)
            self.assertTrue(all(q > 0 for _, q in res.orders))
            self.assertGreater(res.total_cost, 0.0)
        # all-zero demand: no orders, zero cost
        res = wagner_whitin(np.zeros(5), 40.0, 1.0)
        self.assertEqual(res.orders, [])
        self.assertEqual(res.total_cost, 0.0)

    def test_lot_for_lot(self):
        d = np.array([10.0, 0.0, 5.0])
        res = lot_for_lot(d, 30.0, 2.0, unit_cost=1.0)
        self.assertEqual(res.orders, [(0, 10.0), (2, 5.0)])
        self.assertAlmostEqual(res.total_cost, 2 * 30.0 + 15.0)
        self.assertEqual(res.holding_cost, 0.0)


if __name__ == "__main__":
    unittest.main()
