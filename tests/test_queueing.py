import math
import unittest

import numpy as np

from causal_or.ops.queueing import (
    erlang_c,
    machine_repairman,
    mg1,
    mm1,
    mm1k,
    mmc,
    optimal_servers,
)


class TestMM1(unittest.TestCase):
    def test_textbook_values(self):
        r = mm1(lam=2.0, mu=3.0)
        self.assertAlmostEqual(r.rho, 2 / 3)
        self.assertAlmostEqual(r.L, 2.0)
        self.assertAlmostEqual(r.Lq, 4 / 3)
        self.assertAlmostEqual(r.W, 1.0)
        self.assertAlmostEqual(r.Wq, 2 / 3)
        self.assertAlmostEqual(r.P0, 1 / 3)
        # Little's law
        self.assertAlmostEqual(r.L, 2.0 * r.W)
        self.assertAlmostEqual(r.Lq, 2.0 * r.Wq)

    def test_limits_and_validation(self):
        low = mm1(0.01, 1.0)
        self.assertLess(low.L, 0.02)
        with self.assertRaises(ValueError):
            mm1(1.0, 1.0)
        with self.assertRaises(ValueError):
            mm1(0, 1)
        with self.assertRaises(ValueError):
            mm1(-1, 1)


class TestMMc(unittest.TestCase):
    def test_erlang_c_properties(self):
        self.assertAlmostEqual(erlang_c(1.0, 1.0, 1), 1.0)
        c1 = erlang_c(2.0, 1.0, 3)
        c2 = erlang_c(2.0, 1.0, 4)
        self.assertGreater(c1, c2)
        self.assertGreater(c1, 0)
        self.assertLess(c1, 1)
        self.assertAlmostEqual(erlang_c(1.0, 1.0, 2), 1 / 3)  # M/M/2 with rho=0.5: C = (1/2)/(1+1/2)... = 1/3? check
        self.assertEqual(erlang_c(5.0, 1.0, 2), 1.0)

    def test_consistency_with_mm1_and_little_law(self):
        r1 = mm1(2.0, 3.0)
        r3 = mmc(2.0, 3.0, 1)
        for f in ("L", "Lq", "W", "Wq", "P0", "rho"):
            self.assertAlmostEqual(getattr(r1, f), getattr(r3, f), places=10)
        for c in (2, 3, 5):
            r = mmc(4.0, 3.0, c)
            self.assertAlmostEqual(r.L, 4.0 * r.W, places=9)
            self.assertAlmostEqual(r.Lq, 4.0 * r.Wq, places=9)
            self.assertAlmostEqual(r.W, r.Wq + 1 / 3.0, places=9)
            self.assertAlmostEqual(r.L, r.Lq + 4.0 / 3.0, places=9)
            self.assertAlmostEqual(r.extra["erlang_c"], r.Lq * (1 - r.rho) / r.rho, places=9)
            # P0 normalises the state distribution
            a = 4.0 / 3.0
            p0 = 1.0 / (sum(a ** n / math.factorial(n) for n in range(c)) + a ** c / math.factorial(c) / (1 - r.rho))
            self.assertAlmostEqual(r.P0, p0, places=9)

    def test_known_mm2_value(self):
        # lam=2, mu=1.5, c=2 -> a=4/3, rho=2/3, C = (a^2/2/(1-rho)) / (1 + a + a^2/2/(1-rho))
        r = mmc(2.0, 1.5, 2)
        a, rho = 4 / 3, 2 / 3
        top = a ** 2 / 2 / (1 - rho)
        C = top / (1 + a + top)
        Lq = C * rho / (1 - rho)
        self.assertAlmostEqual(r.Lq, Lq, places=9)
        self.assertAlmostEqual(r.Wq, Lq / 2.0, places=9)

    def test_validation(self):
        with self.assertRaises(ValueError):
            mmc(1, 1, 0)
        with self.assertRaises(ValueError):
            mmc(3, 1, 3)
        with self.assertRaises(ValueError):
            erlang_c(1, 1, 0)
        with self.assertRaises(ValueError):
            mmc(0, 1, 2)


class TestFiniteAndGeneral(unittest.TestCase):
    def test_mm1k(self):
        r = mm1k(2.0, 3.0, 3)
        rho = 2 / 3
        P0 = (1 - rho) / (1 - rho ** 4)
        p = np.array([P0 * rho ** n for n in range(4)])
        self.assertAlmostEqual(r.P0, P0)
        self.assertAlmostEqual(r.extra["blocking"], p[3])
        self.assertAlmostEqual(r.L, sum(n * p[n] for n in range(4)))
        self.assertAlmostEqual(r.Lq, r.L - (1 - P0))
        self.assertAlmostEqual(r.extra["lam_eff"], 2.0 * (1 - p[3]))
        self.assertAlmostEqual(r.W, r.L / r.extra["lam_eff"])
        # rho = 1 limit
        r_eq = mm1k(1.0, 1.0, 4)
        self.assertAlmostEqual(r_eq.P0, 0.2)
        self.assertAlmostEqual(r_eq.extra["blocking"], 0.2)

    def test_mg1_reduces_to_mm1(self):
        r_exp = mg1(2.0, 3.0, sigma_service=1 / 3.0)
        r_mm1 = mm1(2.0, 3.0)
        for f in ("L", "Lq", "W", "Wq"):
            self.assertAlmostEqual(getattr(r_exp, f), getattr(r_mm1, f), places=9)
        # deterministic services (sigma=0) halve Lq relative to exponential
        r_det = mg1(2.0, 3.0, sigma_service=0.0)
        self.assertLess(r_det.Lq, r_exp.Lq)
        self.assertAlmostEqual(r_det.Lq, 0.5 * (2 / 3) ** 2 / (1 / 3), places=9)
        with self.assertRaises(ValueError):
            mg1(3, 3, 1)
        with self.assertRaises(ValueError):
            mg1(1, 2, -1)

    def test_machine_repairman_single_machine(self):
        # N=1, c=1: failed state prob = rho/(1+rho)
        r = machine_repairman(1, 1.0, 4.0, 1)
        rho = 0.25
        self.assertAlmostEqual(r.P0, 1 / (1 + rho))
        self.assertAlmostEqual(r.L, rho / (1 + rho))
        self.assertAlmostEqual(r.extra["availability"], 1 - rho / (1 + rho))
        # pooling repairmen: adding machines should reduce per-machine availability
        rN = machine_repairman(10, 0.05, 1.0, 2)
        self.assertGreaterEqual(rN.extra["availability"], 0.0)
        self.assertLessEqual(rN.extra["availability"], 1.0)
        self.assertAlmostEqual(rN.extra["availability"] + rN.extra["E_failed"] / 10, 1.0)
        self.assertGreaterEqual(rN.Lq, 0.0)
        self.assertGreaterEqual(rN.extra["p_wait"], 0.0)
        # c >= N caps at N repairmen
        r_cap = machine_repairman(3, 0.1, 1.0, 10)
        self.assertEqual(r_cap.servers, 3)
        self.assertEqual(r_cap.Lq, 0.0)
        self.assertEqual(r_cap.extra["p_wait"], 0.0)
        with self.assertRaises(ValueError):
            machine_repairman(0, 1, 1, 1)
        with self.assertRaises(ValueError):
            machine_repairman(2, 1, 1, 0)
        with self.assertRaises(ValueError):
            machine_repairman(2, 1, 0, 1)

    def test_optimal_servers(self):
        res = optimal_servers(lam=4.0, mu=1.5, c_min=1, c_max=12, cost_server=1.0, cost_wait=10.0)
        self.assertGreaterEqual(res["best_c"], 3)
        costs = [row["cost"] for row in res["table"]]
        self.assertAlmostEqual(res["best_cost"], min(costs))
        self.assertEqual(res["best_c"], res["table"][int(np.argmin(costs))]["c"])
        self.assertIsInstance(res["metrics"].Wq, float)
        with self.assertRaises(ValueError):
            optimal_servers(1, 1, c_min=0)
        with self.assertRaises(ValueError):
            optimal_servers(100, 1, c_min=1, c_max=2)


if __name__ == "__main__":
    unittest.main()
