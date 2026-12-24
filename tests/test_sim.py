import unittest

import numpy as np

from causal_or.ops import (
    SsPolicySolver,
    flowshop_makespan,
    mm1,
    mmc,
    simulate_flowshop,
    simulate_inventory_ss,
    simulate_queue,
)


class TestQueueSim(unittest.TestCase):
    def test_mm1_against_analytic(self):
        theory = mm1(1.6, 2.0)
        sim = simulate_queue(1.6, 2.0, c=1, n_customers=30000, seed=1)
        self.assertAlmostEqual(sim["Wq"], theory.Wq, delta=0.2 * theory.Wq + 0.05)
        self.assertAlmostEqual(sim["W"], theory.W, delta=0.1 * theory.W + 0.05)
        self.assertAlmostEqual(sim["Lq"], theory.Lq, delta=0.25 * theory.Lq + 0.05)
        self.assertAlmostEqual(sim["utilisation"], theory.rho, delta=0.03)
        self.assertAlmostEqual(sim["p_wait"], theory.rho, delta=0.03)
        self.assertAlmostEqual(sim["L"], 1.6 * sim["W"], delta=0.08)

    def test_mmc_against_analytic(self):
        theory = mmc(4.0, 1.5, 3)
        sim = simulate_queue(4.0, 1.5, c=3, n_customers=30000, seed=2)
        self.assertAlmostEqual(sim["Wq"], theory.Wq, delta=0.25 * theory.Wq + 0.1)
        self.assertAlmostEqual(sim["Lq"], theory.Lq, delta=0.3 * theory.Lq + 0.1)
        self.assertAlmostEqual(sim["utilisation"], theory.rho, delta=0.05)

    def test_deterministic_reproducibility_and_validation(self):
        a = simulate_queue(1.0, 2.0, seed=5, n_customers=500)
        b = simulate_queue(1.0, 2.0, seed=5, n_customers=500)
        self.assertEqual(a, b)
        c = simulate_queue(1.0, 2.0, seed=6, n_customers=500)
        self.assertNotEqual(a["Wq"], c["Wq"])
        with self.assertRaises(ValueError):
            simulate_queue(0, 1)
        with self.assertRaises(ValueError):
            simulate_queue(1, 1, c=0)
        with self.assertRaises(ValueError):
            simulate_queue(1, 1, n_customers=1)
        with self.assertRaises(ValueError):
            simulate_queue(1, 1, warmup=10, n_customers=10)


class TestFlowShopSim(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.T = rng.integers(1, 12, (6, 4)).astype(float)

    def test_no_failures_matches_analytic(self):
        perm = [3, 0, 5, 1, 4, 2]
        expected, _ = flowshop_makespan(perm, self.T)
        sim = simulate_flowshop(self.T, perm=perm)
        self.assertAlmostEqual(sim["makespan"], expected)
        self.assertEqual(list(sim["permutation"]), perm)
        self.assertEqual(len(sim["completion"]), 6)
        self.assertEqual(len(sim["utilisation"]), 4)

    def test_failures_increase_makespan_and_utilisation_drops(self):
        base = simulate_flowshop(self.T)
        broken = simulate_flowshop(self.T, failures=[(30.0, 5.0)] * 4, seed=1, horizon=2000.0)
        self.assertGreater(broken["makespan"], base["makespan"])
        self.assertTrue(all(0.0 <= u <= 1.0 for u in broken["utilisation"]))
        self.assertLess(np.mean(broken["utilisation"]), np.mean(base["utilisation"]))

    def test_validation(self):
        with self.assertRaises(ValueError):
            simulate_flowshop(self.T, perm=[0, 0, 1])
        with self.assertRaises(ValueError):
            simulate_flowshop(self.T, failures=[(30.0, 5.0)])
        with self.assertRaises(ValueError):
            simulate_flowshop(self.T, failures=[(0.0, 5.0)] * 4)
        with self.assertRaises(ValueError):
            simulate_flowshop(np.ones(4))


class TestInventorySim(unittest.TestCase):
    def test_simulation_matches_dp_cost(self):
        probs = [0.1, 0.25, 0.3, 0.2, 0.15]
        vals = [0, 1, 2, 3, 4]
        kwargs = dict(holding_cost=1.0, stockout_cost=6.0, fixed_order_cost=12.0, unit_cost=2.0)
        solver = SsPolicySolver(demand_values=vals, demand_probs=probs, horizon=6, x_max=14, **kwargs)
        # long-run average cost of a stationary (s, S) policy via a long-horizon DP average
        # approximate with 60-period DP starting from empty
        long_solver = SsPolicySolver(demand_values=vals, demand_probs=probs, horizon=200, x_max=14, **kwargs)
        dp_avg = long_solver.evaluate(1, 8) / 200.0

        def sampler(rng):
            return int(rng.choice(vals, p=probs))

        sim = simulate_inventory_ss(1, 8, sampler, n_periods=20000, seed=3, **kwargs)
        self.assertAlmostEqual(sim["mean_cost_per_period"], dp_avg, delta=0.12 * dp_avg)
        self.assertGreater(sim["cycle_service_level"], 0.5)
        self.assertLessEqual(sim["fill_rate"], 1.0)
        self.assertGreater(sim["n_orders"], 0)
        self.assertGreater(sim["mean_on_hand"], 0.0)
        self.assertAlmostEqual(
            sim["mean_cost_per_period"],
            sim["holding_per_period"] + sim["stockout_per_period"] + sim["ordering_per_period"],
            places=6,
        )

    def test_lead_time_and_service_tradeoff(self):
        def sampler(rng):
            return int(rng.poisson(3.0))

        base = simulate_inventory_ss(4, 12, sampler, n_periods=4000, seed=4)
        more_stock = simulate_inventory_ss(8, 16, sampler, n_periods=4000, seed=4)
        delayed = simulate_inventory_ss(4, 12, sampler, n_periods=4000, lead_time=2, seed=4)
        self.assertGreater(more_stock["fill_rate"], base["fill_rate"])
        self.assertGreater(base["fill_rate"], delayed["fill_rate"])
        # a longer lead time lowers on-hand inventory for the same policy
        self.assertLess(delayed["mean_on_hand"], base["mean_on_hand"])

    def test_validation(self):
        def sampler(rng):
            return 1

        with self.assertRaises(ValueError):
            simulate_inventory_ss(5, 5, sampler)
        with self.assertRaises(ValueError):
            simulate_inventory_ss(1, 5, sampler, n_periods=5)
        with self.assertRaises(ValueError):
            simulate_inventory_ss(1, 5, sampler, lead_time=-1)


if __name__ == "__main__":
    unittest.main()
