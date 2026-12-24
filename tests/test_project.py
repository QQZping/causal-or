import unittest

import numpy as np

from causal_or.ops import cpm, crash_project, pert_estimate


class TestCPM(unittest.TestCase):
    def test_hand_computed_network(self):
        acts = {"A": (3, []), "B": (4, []), "C": (2, ["A", "B"]), "D": (3, ["C"])}
        res = cpm(acts)
        self.assertEqual(res.duration, 9.0)
        self.assertEqual(res.critical, ["B", "C", "D"])
        self.assertAlmostEqual(res.earliest_start["A"], 0.0)
        self.assertAlmostEqual(res.earliest_finish["A"], 3.0)
        self.assertAlmostEqual(res.earliest_start["C"], 4.0)  # waits for B
        self.assertAlmostEqual(res.earliest_finish["C"], 6.0)
        self.assertAlmostEqual(res.latest_finish["A"], 4.0)
        self.assertAlmostEqual(res.latest_start["A"], 1.0)
        self.assertAlmostEqual(res.total_float["A"], 1.0)
        self.assertAlmostEqual(res.free_float["A"], 1.0)
        self.assertAlmostEqual(res.total_float["B"], 0.0)
        self.assertAlmostEqual(res.free_float["C"], 0.0)
        self.assertEqual(res.order, ["A", "B", "C", "D"])
        self.assertIn("critical activities", res.summary())

    def test_mapping_spec_and_parallel_paths(self):
        acts = {
            "start": {"duration": 0, "predecessors": []},
            "x": {"duration": 5, "predecessors": ["start"]},
            "y": {"duration": 3, "predecessors": ["start"]},
            "z": {"duration": 2, "predecessors": ["x"]},
            "end": {"duration": 1, "predecessors": ["y", "z"]},
        }
        res = cpm(acts)
        # path start-x-z-end = 0+5+2+1 = 8 dominates start-y-end = 4
        self.assertAlmostEqual(res.duration, 8.0)
        self.assertIn("x", res.critical)
        self.assertIn("z", res.critical)
        self.assertNotIn("y", res.critical)
        self.assertAlmostEqual(res.total_float["y"], 4.0)
        self.assertAlmostEqual(res.free_float["y"], 4.0)

    def test_multiple_successors_free_float(self):
        acts = {"A": (2, []), "B": (1, ["A"]), "C": (4, ["A"]), "D": (1, ["B"])}
        res = cpm(acts)
        self.assertAlmostEqual(res.duration, 6.0)
        self.assertAlmostEqual(res.free_float["B"], 0.0)
        self.assertAlmostEqual(res.total_float["B"], 2.0)
        self.assertAlmostEqual(res.total_float["D"], 2.0)
        self.assertAlmostEqual(res.free_float["D"], 2.0)
        self.assertAlmostEqual(res.free_float["A"], 0.0)
        self.assertEqual(res.critical, ["A", "C"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            cpm({})
        with self.assertRaises(ValueError):
            cpm({"A": (3, ["X"])})
        with self.assertRaises(ValueError):
            cpm({"A": (3, ["B"]), "B": (2, ["A"])})
        with self.assertRaises(ValueError):
            cpm({"A": (-1, [])})
        with self.assertRaises(ValueError):
            cpm({"A": 5})


class TestCrashing(unittest.TestCase):
    def test_simple_crash_cheapest_activity(self):
        acts = {"A": (3, []), "B": (4, []), "C": (2, ["A", "B"]), "D": (3, ["C"])}
        limits = {"A": (2, 5.0), "B": (2, 2.0), "C": (1, 6.0), "D": (1, 9.0)}
        res = crash_project(acts, limits, target_duration=8.0)
        self.assertEqual(res.status, "optimal")
        self.assertAlmostEqual(res.original_duration, 9.0)
        self.assertAlmostEqual(res.achieved_duration, 8.0)
        self.assertAlmostEqual(res.total_cost, 2.0)
        self.assertAlmostEqual(res.crash["B"], 1.0)
        self.assertAlmostEqual(res.crash["A"], 0.0)
        self.assertIn("Crashing", res.summary())

    def test_parallel_paths_need_multiple_crashes(self):
        acts = {"A": (5, []), "B": (5, []), "C": (2, ["A", "B"])}
        limits = {"A": (3, 4.0), "B": (3, 1.0), "C": (1, 10.0)}
        # duration 7 -> target 5: both parallel paths must shrink by 2 -> crash A 2 and B 2
        res = crash_project(acts, limits, target_duration=5.0)
        self.assertEqual(res.status, "optimal")
        self.assertAlmostEqual(res.achieved_duration, 5.0)
        self.assertAlmostEqual(res.crash["A"], 2.0)
        self.assertAlmostEqual(res.crash["B"], 2.0)
        self.assertAlmostEqual(res.total_cost, 2 * 4.0 + 2 * 1.0)

    def test_infeasible_target(self):
        acts = {"A": (3, []), "B": (4, ["A"])}
        limits = {"A": (1, 1.0), "B": (1, 1.0)}
        res = crash_project(acts, limits, target_duration=3.0)
        self.assertEqual(res.status, "infeasible")
        self.assertTrue(np.isnan(res.achieved_duration))
        self.assertEqual(res.crash, {})
        # target above current duration costs nothing
        free = crash_project(acts, limits, target_duration=10.0)
        self.assertEqual(free.status, "optimal")
        self.assertAlmostEqual(free.total_cost, 0.0)
        self.assertAlmostEqual(free.achieved_duration, 7.0)

    def test_validation(self):
        acts = {"A": (3, [])}
        with self.assertRaises(ValueError):
            crash_project(acts, {"A": (5, 1.0)}, 1.0)
        with self.assertRaises(ValueError):
            crash_project(acts, {"A": (-1, 1.0)}, 1.0)
        with self.assertRaises(ValueError):
            crash_project(acts, {"A": (1, 1.0)}, -1.0)


class TestPERT(unittest.TestCase):
    def test_expected_duration_variance_and_probability(self):
        acts = {
            "A": {"optimistic": 2, "most_likely": 4, "pessimistic": 9, "predecessors": []},
            "B": {"optimistic": 1, "most_likely": 3, "pessimistic": 5, "predecessors": ["A"]},
        }
        out = pert_estimate(acts, deadline=10.0)
        self.assertAlmostEqual(out["activity_expected"]["A"], (2 + 16 + 9) / 6)
        self.assertAlmostEqual(out["activity_expected"]["B"], 3.0)
        self.assertAlmostEqual(out["expected_duration"], 4.5 + 3.0)
        var_a = ((9 - 2) / 6) ** 2
        var_b = ((5 - 1) / 6) ** 2
        self.assertAlmostEqual(out["variance"], var_a + var_b)
        self.assertAlmostEqual(out["std_dev"], np.sqrt(var_a + var_b))
        self.assertGreater(out["probability_on_time"], 0.9)
        low = pert_estimate(acts, deadline=5.0)
        self.assertLess(low["probability_on_time"], 0.1)
        none = pert_estimate(acts)
        self.assertNotIn("probability_on_time", none)

    def test_zero_variance_and_validation(self):
        acts = {"A": {"optimistic": 3, "most_likely": 3, "pessimistic": 3, "predecessors": []}}
        self.assertEqual(pert_estimate(acts, deadline=3.0)["probability_on_time"], 1.0)
        self.assertEqual(pert_estimate(acts, deadline=2.0)["probability_on_time"], 0.0)
        with self.assertRaises(ValueError):
            pert_estimate({})
        with self.assertRaises(ValueError):
            pert_estimate({"A": {"optimistic": 1, "most_likely": 2}})
        with self.assertRaises(ValueError):
            pert_estimate({"A": {"optimistic": 5, "most_likely": 3, "pessimistic": 1}})
        with self.assertRaises(ValueError):
            pert_estimate({"A": (3, [])})


if __name__ == "__main__":
    unittest.main()
