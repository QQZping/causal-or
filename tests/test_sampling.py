import unittest

import numpy as np
from scipy import stats

from causal_or.ops import (
    acceptance_probability,
    aoql,
    average_outgoing_quality,
    average_total_inspection,
    find_single_sampling_plan,
    oc_curve,
    single_sampling_risks,
)


class TestOCAndRisks(unittest.TestCase):
    def test_acceptance_probability(self):
        n, c, p = 10, 1, 0.1
        expected = float(stats.binom.cdf(1, 10, 0.1))
        self.assertAlmostEqual(float(acceptance_probability(n, c, p)[0]), expected)
        self.assertAlmostEqual(float(acceptance_probability(n, c, 0.0)[0]), 1.0)
        self.assertAlmostEqual(float(acceptance_probability(n, c, 1.0)[0]), 0.0)
        curve = oc_curve(50, 2, p_values=[0.0, 0.02, 0.04, 0.1, 0.2])
        self.assertTrue(np.all(np.diff(curve["pa"]) <= 1e-12))
        default = oc_curve(50, 2)
        self.assertEqual(default["p"].size, 101)
        self.assertEqual(default["pa"].shape, default["p"].shape)

    def test_risks(self):
        out = single_sampling_risks(n=100, c=2, aql=0.01, rql=0.08)
        pa_aql = float(stats.binom.cdf(2, 100, 0.01))
        pa_rql = float(stats.binom.cdf(2, 100, 0.08))
        self.assertAlmostEqual(out["pa_aql"], pa_aql)
        self.assertAlmostEqual(out["pa_rql"], pa_rql)
        self.assertAlmostEqual(out["producer_risk"], 1 - pa_aql)
        self.assertAlmostEqual(out["consumer_risk"], pa_rql)
        self.assertLess(out["producer_risk"], 0.1)
        self.assertLess(out["consumer_risk"], 0.1)
        self.assertEqual(out["n"], 100)
        self.assertEqual(out["c"], 2)

    def test_aoq_and_at(self):
        n, c = 60, 1
        p = np.array([0.0, 0.01, 0.05, 0.2, 1.0])
        aoq = average_outgoing_quality(n, c, p)
        np.testing.assert_allclose(aoq, p * stats.binom.cdf(c, n, p))
        self.assertTrue(np.all(aoq <= p + 1e-12))
        limit = aoql(n, c)
        self.assertGreaterEqual(limit["aoql"], average_outgoing_quality(n, c, 0.03)[0] - 1e-12)
        self.assertGreater(limit["aoql"], 0.0)
        self.assertEqual(limit["n"], n)
        # average total inspection
        self.assertAlmostEqual(average_total_inspection(n, c, 0.0, lot_size=500), n)
        self.assertAlmostEqual(average_total_inspection(n, c, 1.0, lot_size=500), 500.0)
        self.assertEqual(average_total_inspection(n, c, 0.02, lot_size=500),
                         float(n + (1 - stats.binom.cdf(c, n, 0.02)) * (500 - n)))

    def test_validation(self):
        with self.assertRaises(ValueError):
            acceptance_probability(0, 1, 0.1)
        with self.assertRaises(ValueError):
            acceptance_probability(10, -1, 0.1)
        with self.assertRaises(ValueError):
            acceptance_probability(10, 10, 0.1)
        with self.assertRaises(ValueError):
            acceptance_probability(10, 1, 1.2)
        with self.assertRaises(ValueError):
            oc_curve(10, 1, p_values=[])
        with self.assertRaises(ValueError):
            single_sampling_risks(10, 1, 0.05, 0.01)
        with self.assertRaises(ValueError):
            single_sampling_risks(10, 1, 0.0, 0.1)
        with self.assertRaises(ValueError):
            average_total_inspection(50, 2, 0.01, lot_size=40)
        with self.assertRaises(ValueError):
            aoql(0, 0)


class TestPlanDesign(unittest.TestCase):
    def test_find_plan(self):
        plan = find_single_sampling_plan(aql=0.01, rql=0.06, producer_risk=0.05, consumer_risk=0.10)
        self.assertLessEqual(plan["producer_risk"], 0.05 + 1e-9)
        self.assertLessEqual(plan["consumer_risk"], 0.10 + 1e-9)
        self.assertGreaterEqual(plan["pa_aql"], 0.95 - 1e-9)
        self.assertLessEqual(plan["pa_rql"], 0.10 + 1e-9)
        self.assertGreaterEqual(plan["n"], plan["c"] + 1)
        self.assertLess(plan["n"], 2000)
        # minimality: reducing n by 1 at the same c should break a constraint
        n, c = int(plan["n"]), int(plan["c"])
        self.assertFalse(
            (stats.binom.cdf(c, n - 1, 0.01) >= 0.95 - 1e-12) and (stats.binom.cdf(c, n - 1, 0.06) <= 0.10 + 1e-12)
        )

    def test_tighter_risks_need_larger_sample(self):
        loose = find_single_sampling_plan(0.01, 0.08, 0.10, 0.20)
        tight = find_single_sampling_plan(0.01, 0.08, 0.01, 0.02)
        self.assertGreater(tight["n"], loose["n"])

    def test_plan_validation(self):
        with self.assertRaises(ValueError):
            find_single_sampling_plan(0.1, 0.05)
        with self.assertRaises(ValueError):
            find_single_sampling_plan(0.01, 0.02, producer_risk=0.0)
        with self.assertRaises(ValueError):
            find_single_sampling_plan(0.01, 0.02, consumer_risk=1.5)
        with self.assertRaises(ValueError):
            find_single_sampling_plan(0.01, 0.02, c_max=0, n_max=5)


if __name__ == "__main__":
    unittest.main()
