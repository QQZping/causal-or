import unittest

import numpy as np

from causal_or.ops import MDP, MRP, low_level_codes


class TestMDP(unittest.TestCase):
    def _chain(self, gamma=0.95):
        # states 0 -> 1 -> 2; action 0 advances (at state 2 it stays and earns 1),
        # action 1 stays in place and earns 0
        P = np.zeros((3, 2, 3))
        P[0, 0, 1] = 1.0
        P[1, 0, 2] = 1.0
        P[2, 0, 2] = 1.0
        for s in range(3):
            P[s, 1, s] = 1.0
        R = np.zeros((3, 2))
        R[2, 0] = 1.0
        return MDP(P, R, gamma=gamma)

    def test_chain_analytic_values(self):
        mdp = self._chain(gamma=0.95)
        v2 = 1.0 / (1.0 - 0.95)
        v1 = 0.95 * v2
        v0 = 0.95 * v1
        vi = mdp.value_iteration()
        pi = mdp.policy_iteration()
        expected = np.array([v0, v1, v2])
        np.testing.assert_allclose(vi.V, expected, atol=1e-6)
        np.testing.assert_allclose(pi.V, expected, atol=1e-8)
        self.assertEqual(vi.policy.tolist(), [0, 0, 0])
        self.assertEqual(pi.policy.tolist(), [0, 0, 0])
        self.assertLess(vi.residual, 1e-9)
        self.assertIn("value_iteration", vi.summary())
        self.assertIn("policy_iteration", pi.summary())
        np.testing.assert_allclose(mdp.evaluate_policy([0, 0, 0]), expected, atol=1e-10)
        np.testing.assert_allclose(mdp.evaluate_policy([1, 1, 1]), [0.0, 0.0, 0.0])

    def test_transition_rewards_and_random_mdp(self):
        rng = np.random.default_rng(0)
        S, A = 6, 3
        P = rng.uniform(size=(S, A, S))
        P /= P.sum(axis=2, keepdims=True)
        R = rng.normal(size=(S, A, S))
        mdp_r = MDP(P, R, gamma=0.9)
        mdp_sa = MDP(P, np.sum(P * R, axis=2), gamma=0.9)
        vi = mdp_r.value_iteration()
        pi = mdp_r.policy_iteration()
        np.testing.assert_allclose(vi.V, pi.V, atol=1e-6)
        np.testing.assert_allclose(mdp_r.evaluate_policy(vi.policy), vi.V, atol=1e-6)
        np.testing.assert_allclose(mdp_r.evaluate_policy(pi.policy), pi.V, atol=1e-6)
        self.assertTrue(np.all(mdp_r.q_values(vi.V).max(axis=1) <= vi.V + 1e-6))
        vi2 = mdp_sa.value_iteration()
        np.testing.assert_allclose(vi2.V, vi.V, atol=1e-8)
        self.assertEqual(mdp_r.solve(method="vi").policy.size, S)
        self.assertEqual(len(mdp_r.solve(method="pi").V), S)

    def test_validation(self):
        P = np.zeros((2, 1, 2))
        P[0, 0, 1] = 0.5  # does not sum to 1
        with self.assertRaises(ValueError):
            MDP(P, np.zeros((2, 1)))
        with self.assertRaises(ValueError):
            MDP(np.zeros((2, 2)), np.zeros((2, 2)))
        good = np.zeros((2, 2, 2))
        good[:, :, 0] = 1.0
        with self.assertRaises(ValueError):
            MDP(good, np.zeros((2, 2)), gamma=1.0)
        with self.assertRaises(ValueError):
            MDP(good, np.zeros((2, 2)), gamma=-0.1)
        with self.assertRaises(ValueError):
            MDP(good, np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            MDP(-good, np.zeros((2, 2)))
        mdp = MDP(good, np.zeros((2, 2)), gamma=0.5)
        with self.assertRaises(ValueError):
            mdp.evaluate_policy([0, 5])
        with self.assertRaises(ValueError):
            mdp.evaluate_policy([0])
        with self.assertRaises(ValueError):
            mdp.solve(method="magic")
        with self.assertRaises(ValueError):
            mdp.value_iteration(tol=0.0)


class TestMRP(unittest.TestCase):
    def test_low_level_codes(self):
        bom = {"A": [("B", 2), ("C", 1)], "B": [("C", 3)], "D": [("C", 1)]}
        codes = low_level_codes(bom)
        self.assertEqual(codes["A"], 0)
        self.assertEqual(codes["D"], 0)
        self.assertEqual(codes["B"], 1)
        self.assertEqual(codes["C"], 2)
        self.assertEqual(set(codes), {"A", "B", "C", "D"})
        with self.assertRaises(ValueError):
            low_level_codes({"A": [("B", 1)], "B": [("A", 1)]})
        with self.assertRaises(ValueError):
            low_level_codes({})
        with self.assertRaises(ValueError):
            low_level_codes({"A": [("B", 0)]})
        with self.assertRaises(ValueError):
            low_level_codes({"A": [("B", 1)], "B": [("C", 1)], "C": [("A", 1)]})
        with self.assertRaises(ValueError):
            low_level_codes({"A": [("B", 1, 2)]})

    def test_lead_time_shift_and_explosion(self):
        bom = {"A": [("B", 2), ("C", 1)]}
        lead = {"A": 1, "B": 2, "C": 1}
        mrp = MRP(bom, lead, lot_policy="lot_for_lot")
        res = mrp.plan({"A": [0, 10, 0, 20, 0]})
        a = res.item("A")
        np.testing.assert_allclose(a["gross"], [0, 10, 0, 20, 0])
        np.testing.assert_allclose(a["receipts"], [0, 10, 0, 20, 0])
        np.testing.assert_allclose(a["releases"], [10, 0, 20, 0, 0])
        b = res.item("B")
        np.testing.assert_allclose(b["gross"], [20, 0, 40, 0, 0])
        np.testing.assert_allclose(b["receipts"], [20, 0, 40, 0, 0])
        # lead time 2: the period-0 requirement cannot be released before period 0
        np.testing.assert_allclose(b["releases"], [60, 0, 0, 0, 0])
        c = res.item("C")
        np.testing.assert_allclose(c["gross"], [10, 0, 20, 0, 0])
        np.testing.assert_allclose(c["receipts"], [10, 0, 20, 0, 0])
        # lead time 1: period-0 receipt is past due (clamped to release at 0); period-2 receipt releases at 1
        np.testing.assert_allclose(c["releases"], [10, 20, 0, 0, 0])
        self.assertEqual(len(res.exceptions), 2)
        self.assertEqual({e["item"] for e in res.exceptions}, {"B", "C"})
        self.assertTrue(all(e["type"] == "past_due" for e in res.exceptions))
        self.assertEqual(res.exceptions[0]["quantity"], 20.0)  # B, lead time 2
        self.assertEqual(res.exceptions[1]["quantity"], 10.0)  # C, lead time 1
        self.assertEqual(res.low_level["C"], 1)
        self.assertEqual(res.lot_policy["A"], "lot_for_lot")
        self.assertIn("MRP plan", res.summary())
        # projected inventory identity holds for every item and period
        for rec in res.records.values():
            prev = 0.0
            for t in range(res.horizon):
                expected = prev + rec["scheduled"][t] + rec["receipts"][t] - rec["gross"][t]
                self.assertAlmostEqual(rec["projected"][t], expected, places=9)
                prev = rec["projected"][t]

    def test_projected_inventory_and_safety_stock(self):
        mrp = MRP({"X": []}, {"X": 1}, lot_policy="lot_for_lot")
        res = mrp.plan({"X": [0, 15, 0, 0]}, safety_stock=[0.0, 10.0, 10.0, 10.0], horizon=4)
        rec = res.item("X")
        np.testing.assert_allclose(rec["net"], [0, 25, 0, 0])
        np.testing.assert_allclose(rec["receipts"], [0, 25, 0, 0])
        np.testing.assert_allclose(rec["releases"], [25, 0, 0, 0])
        np.testing.assert_allclose(rec["projected"], [0, 10, 10, 10])
        self.assertEqual(res.exceptions, [])

    def test_scheduled_receipts_and_on_hand(self):
        mrp = MRP({"X": []}, {"X": 0})
        res = mrp.plan({"X": [8, 2, 20, 0]}, on_hand={"X": 10.0},
                       scheduled_receipts={"X": [0, 5, 0, 0]}, horizon=4)
        rec = res.item("X")
        np.testing.assert_allclose(rec["gross"], [8, 2, 20, 0])
        np.testing.assert_allclose(rec["scheduled"], [0, 5, 0, 0])
        np.testing.assert_allclose(rec["receipts"], [0, 0, 15, 0])
        np.testing.assert_allclose(rec["projected"], [2, 5, 0, 0])
        self.assertAlmostEqual(float(rec["receipts"].sum()), 15.0)

    def test_fixed_lot_policy(self):
        mrp = MRP({"X": []}, {"X": 0}, lot_policy="fixed", lot_size=50.0)
        res = mrp.plan({"X": [0, 30, 0, 80, 0]})
        rec = res.item("X")
        np.testing.assert_allclose(rec["gross"], [0, 30, 0, 80, 0])
        np.testing.assert_allclose(rec["receipts"], [0, 50, 0, 100, 0])
        np.testing.assert_allclose(rec["projected"], [0, 20, 20, 40, 40])
        np.testing.assert_allclose(rec["releases"], [0, 50, 0, 100, 0])
        self.assertEqual(mrp.item_policy["X"], "fixed")

    def test_multi_parent_component(self):
        bom = {"A": [("C", 1)], "B": [("C", 2)]}
        mrp = MRP(bom, {"A": 0, "B": 0, "C": 0})
        res = mrp.plan({"A": [10, 0], "B": [0, 5]}, horizon=2)
        c = res.item("C")
        # A releases 10 in period 0; B needs 5 units in period 1 and 2 per unit -> 10
        np.testing.assert_allclose(c["gross"], [10.0, 10.0])
        self.assertEqual(res.low_level["C"], 1)
        self.assertEqual(res.low_level["A"], 0)
        np.testing.assert_allclose(c["receipts"], [10.0, 10.0])
        np.testing.assert_allclose(c["releases"], [10.0, 10.0])

    def test_external_gross_on_component_combines(self):
        bom = {"A": [("C", 1)]}
        mrp = MRP(bom, {"A": 0, "C": 0})
        res = mrp.plan({"A": [10, 0], "C": [5, 0]})
        np.testing.assert_allclose(res.item("C")["gross"], [15.0, 0.0])

    def test_validation(self):
        with self.assertRaises(ValueError):
            MRP({"A": [("B", 1)]}, {"A": 0})  # missing B lead time
        with self.assertRaises(ValueError):
            MRP({"A": [("B", 1)]}, {"A": 0, "B": -1})
        with self.assertRaises(ValueError):
            MRP({"A": []}, {"A": 1.5})
        with self.assertRaises(ValueError):
            MRP({"A": []}, {"A": 0}, lot_policy="magic")
        with self.assertRaises(ValueError):
            MRP({"A": []}, {"A": 0}, lot_policy="fixed")
        with self.assertRaises(ValueError):
            MRP({"A": []}, {"A": 0}, lot_policy="fixed", lot_size={"B": 5.0})
        with self.assertRaises(ValueError):
            MRP({"A": []}, {"A": 0}, lot_policy="fixed", lot_size=-5.0)
        mrp = MRP({"A": []}, {"A": 0})
        with self.assertRaises(ValueError):
            mrp.plan({"Z": [1.0]})
        with self.assertRaises(ValueError):
            mrp.plan({"A": [1.0, 2.0]}, horizon=1)
        with self.assertRaises(ValueError):
            mrp.plan({"A": [-1.0]})
        with self.assertRaises(ValueError):
            mrp.plan({"A": [1.0]}, on_hand={"A": -1.0})
        with self.assertRaises(ValueError):
            mrp.plan({"A": [1.0]}, scheduled_receipts={"A": [np.nan]})
        with self.assertRaises(ValueError):
            mrp.plan({}, horizon=0)
        with self.assertRaises(ValueError):
            mrp.plan({"A": [1.0]}, safety_stock={"A": [1.0, -1.0, 1.0]}, horizon=2)
        with self.assertRaises(ValueError):
            MRP({"A": [("B", 1)]}, {"A": 0, "B": 0}, lot_policy="fixed", lot_size={"A": 5.0})


if __name__ == "__main__":
    unittest.main()
