import unittest

import numpy as np

from causal_or.datasets import pricing_iv
from causal_or.prescriptive import LinearDemandModel


class TestLinearDemand(unittest.TestCase):
    def setUp(self):
        self.ds = pricing_iv(n=6000, seed=80)
        f = self.ds.frame
        self.price = f["price"].to_numpy()
        self.qty = f["demand"].to_numpy()
        self.controls = f[["season", "income"]].to_numpy()
        self.z = f["cost_shock"].to_numpy()

    def test_ols_is_attenuated_iv_recovers_slope(self):
        ols = LinearDemandModel().fit(self.price, self.qty, controls=self.controls)
        iv = LinearDemandModel().fit(self.price, self.qty, controls=self.controls, instrument=self.z)
        e_ols, e_iv = ols.estimate(), iv.estimate()
        self.assertEqual(e_ols.method, "ols")
        self.assertEqual(e_iv.method, "iv-2sls")
        self.assertAlmostEqual(e_iv.slope, -1.8, delta=0.12)
        self.assertGreater(e_ols.slope, e_iv.slope + 0.15)
        self.assertGreater(e_iv.se_slope, 0.0)
        self.assertGreater(e_iv.se_intercept, 0.0)
        self.assertEqual(e_iv.cov.shape, (2, 2))
        self.assertGreater(e_iv.detail["first_stage_F"], 50.0)
        self.assertFalse(e_iv.detail["weak_instrument"])
        self.assertIn("LinearDemandModel(iv-2sls)", iv.summary())

    def test_elasticity_and_quantity(self):
        iv = LinearDemandModel().fit(self.price, self.qty, controls=self.controls, instrument=self.z)
        e = iv.estimate()
        q = e.quantity(20.0)
        self.assertAlmostEqual(q, e.intercept + e.slope * 20.0)
        el = e.elasticity(20.0)
        self.assertAlmostEqual(el, e.slope * 20.0 / q, places=9)
        self.assertLess(el, 0.0)
        self.assertAlmostEqual(e.elasticity(20.0, 100.0), e.slope * 20.0 / 100.0, places=9)
        self.assertTrue(np.isnan(e.elasticity(20.0, 0.0)))

    def test_optimal_price_matches_truth_and_delta_se(self):
        iv = LinearDemandModel().fit(self.price, self.qty, controls=self.controls, instrument=self.z)
        res = iv.optimal_price(marginal_cost=10.0)
        self.assertAlmostEqual(res.price, self.ds.truth["optimal_price"], delta=1.5)
        self.assertGreater(res.se_price, 0.0)
        self.assertLess(res.ci[0], res.price)
        self.assertGreater(res.ci[1], res.price)
        e = iv.estimate()
        a, b = e.intercept, e.slope
        self.assertAlmostEqual(res.price, (b * 10.0 - a) / (2 * b))
        self.assertAlmostEqual(res.profit, (res.price - 10.0) * (a + b * res.price))
        self.assertAlmostEqual(res.quantity, a + b * res.price)
        self.assertIn("Optimal price", res.summary())
        # profit at p* is at least profit at any nearby price
        for delta in (-3.0, 3.0):
            self.assertGreaterEqual(res.profit + 1e-6, e.profit(res.price + delta, 10.0))

    def test_optimum_without_controls_ols_and_validation(self):
        clean_price = np.linspace(5, 25, 500)
        rng = np.random.default_rng(1)
        qty = 200 - 3.0 * clean_price + rng.normal(scale=2.0, size=500)
        ols = LinearDemandModel().fit(clean_price, qty)
        self.assertEqual(ols.estimate().controls, 0)
        res = ols.optimal_price(20.0)
        self.assertAlmostEqual(res.price, (3.0 * 20.0 + 200.0) / 6.0, delta=0.6)
        self.assertIn("linear-demand-ols", res.method)
        with self.assertRaises(RuntimeError):
            LinearDemandModel().optimal_price(1.0)
        with self.assertRaises(RuntimeError):
            LinearDemandModel().estimate()
        with self.assertRaises(ValueError):
            LinearDemandModel().fit([1, 2, 3], [1, 2, 3])
        with self.assertRaises(ValueError):
            LinearDemandModel().fit(clean_price, qty[:-1])
        with self.assertRaises(ValueError):
            LinearDemandModel().fit(clean_price, qty, instrument=np.ones(3))
        with self.assertRaises(ValueError):
            LinearDemandModel().fit(clean_price, qty, controls=np.ones((3, 2)))
        # upward-sloping demand is rejected
        with self.assertRaises(ValueError):
            LinearDemandModel().fit(clean_price, 3.0 * clean_price + rng.normal(size=500))
        # non-finite inputs rejected
        bad = clean_price.copy()
        bad[0] = np.nan
        with self.assertRaises(ValueError):
            LinearDemandModel().fit(bad, qty)
        with self.assertRaises(ValueError):
            ols.optimal_price(-1.0)

    def test_iv_validation(self):
        with self.assertRaises(ValueError):
            LinearDemandModel().fit(self.price, self.qty, controls=self.controls,
                                    instrument=self.z[:-1])
        # endogeneity sign: OLS slope is closer to zero than IV
        ols = LinearDemandModel().fit(self.price, self.qty)
        self.assertGreater(ols.estimate().slope, -1.8)


if __name__ == "__main__":
    unittest.main()
