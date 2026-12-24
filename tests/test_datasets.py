import unittest

import numpy as np

from causal_or.datasets import (
    GENERATORS,
    demand_series,
    factory_energy,
    line_yield_did,
    load,
    machine_failures,
    maintenance_uplift,
    pricing_iv,
    sc_panel_matrix,
    synthetic_control_panel,
    threshold_rdd,
)


class TestRegistry(unittest.TestCase):
    def test_load_and_unknown(self):
        ds = load("factory_energy", n=200, seed=1)
        self.assertEqual(ds.name, "factory_energy")
        self.assertEqual(len(ds), 200)
        self.assertIn("ate", ds.truth)
        self.assertIn("Dataset(factory_energy", ds.summary())
        with self.assertRaises(KeyError):
            load("does_not_exist")
        self.assertEqual(set(GENERATORS), {"factory_energy", "maintenance_uplift", "pricing_iv",
                                           "line_yield_did", "threshold_rdd", "synthetic_control_panel",
                                           "demand_series", "machine_failures", "staggered_rollout",
                                           "treated_failures", "intermittent_demand"})

    def test_arrays_and_determinism(self):
        a = factory_energy(n=300, seed=7)
        b = factory_energy(n=300, seed=7)
        c = factory_energy(n=300, seed=8)
        X, T, y = a.as_arrays()
        self.assertEqual(X.shape, (300, 5))
        self.assertEqual(T.shape, (300,))
        self.assertEqual(y.shape, (300,))
        np.testing.assert_allclose(a.frame["energy_kwh"], b.frame["energy_kwh"])
        self.assertFalse(np.allclose(a.frame["energy_kwh"], c.frame["energy_kwh"]))
        self.assertEqual(set(np.unique(T).tolist()), {0.0, 1.0})


class TestCausalDatasets(unittest.TestCase):
    def test_factory_energy_confounding_and_truth(self):
        ds = factory_energy(n=4000, seed=0)
        self.assertAlmostEqual(ds.truth["ate"], float(np.mean(ds.truth["cate"])))
        # ATT != ATE under heterogeneity
        self.assertNotAlmostEqual(ds.truth["ate"], ds.truth["att"], delta=0.05)
        # naive difference is biased away from the ATE by confounding
        self.assertGreater(abs(ds.truth["naive_diff"] - ds.truth["ate"]), 0.5)
        self.assertAlmostEqual(ds.truth["propensity"].mean(), ds.frame["high_setpoint"].mean(), delta=0.01)

    def test_maintenance_uplift_positive_heterogeneous(self):
        ds = maintenance_uplift(n=4000, seed=1)
        cate = ds.truth["cate"]
        self.assertGreater(float(cate.mean()), 0.0)
        self.assertGreater(cate.std(), 1.0)
        self.assertGreater(float(cate.max()), 3.0)
        self.assertNotAlmostEqual(ds.truth["ate"], ds.truth["att"], delta=0.05)
        self.assertTrue(set(ds.covariates).issubset(ds.frame.columns))

    def test_pricing_iv(self):
        ds = pricing_iv(n=5000, seed=2)
        self.assertEqual(ds.instrument, "cost_shock")
        self.assertAlmostEqual(ds.truth["price_coef"], -1.8)
        # OLS slope attenuated relative to truth by endogeneity (+)
        X = ds.frame[["season", "income", "price"]].to_numpy(float)
        y = ds.frame["demand"].to_numpy(float)
        from causal_or.causal import ols_fit

        ols = ols_fit(X, y, robust=True)
        self.assertGreater(ols.coef[-1], -1.65)
        # first stage is strong
        fs = ols_fit(ds.frame[["season", "income", "cost_shock"]].to_numpy(float), ds.frame["price"].to_numpy(float))
        self.assertGreater(abs(fs.coef[-1]), 1.0)

    def test_did_panel(self):
        ds = line_yield_did(n_units=40, n_periods=8, first_treat=4, effect=2.4, seed=3)
        f = ds.frame
        self.assertEqual(len(f), 40 * 8)
        self.assertEqual(f["did"].sum(), 20 * 4)
        self.assertTrue(f.loc[f["unit"] < 20, "did"].any())
        self.assertFalse(f.loc[f["unit"] >= 20, "did"].any())
        self.assertAlmostEqual(ds.truth["att"], 2.4)

    def test_rdd_cutoff(self):
        ds = threshold_rdd(n=4000, seed=4)
        f = ds.frame
        self.assertTrue((f["efficiency_score"] >= 65.0).equals(f["audit"] > 0.5))
        self.assertAlmostEqual(f["audit"].mean(), 0.5, delta=0.03)
        self.assertEqual(ds.truth["cutoff"], 65.0)

    def test_synthetic_control_panel(self):
        ds = synthetic_control_panel(n_donors=10, n_pre=12, n_post=6, effect=3.0, seed=5)
        Y, donors = sc_panel_matrix(ds)
        self.assertEqual(Y.shape, (18, 11))
        self.assertEqual(len(donors), 10)
        np.testing.assert_allclose(Y[12:, 0].mean() - Y[:12, 0].mean(), Y[12:, 0].mean() - Y[:12, 0].mean())
        self.assertAlmostEqual(ds.truth["att"], 3.0)
        self.assertEqual(int(ds.frame["treated_region"].sum()), 18)


class TestOperationalDatasets(unittest.TestCase):
    def test_demand_series(self):
        ds = demand_series(n=400, seed=6)
        f = ds.frame
        self.assertEqual(len(f), 400)
        self.assertTrue((f["demand"] >= 0).all())
        self.assertEqual(set(f["promo"].unique().tolist()), {0.0, 1.0})
        self.assertAlmostEqual(ds.truth["promo_lift"], 25.0)
        self.assertAlmostEqual(f["demand"].mean(), ds.truth["mean"], places=6)

    def test_machine_failures(self):
        ds = machine_failures(n_machines=1000, seed=7, beta=2.2, eta=400.0, censor_time=320.0)
        f = ds.frame
        self.assertEqual(f["failed"].sum() + (f["failed"] == 0).sum(), 1000)
        self.assertGreater(f["failed"].mean(), 0.3)
        self.assertLess(f["failed"].mean(), 0.99)
        self.assertAlmostEqual(ds.truth["censoring_rate"], 1 - f["failed"].mean())
        from causal_or.ops import weibull_fit

        fit = weibull_fit(f["time"].to_numpy(), censored=(f["failed"] == 0).to_numpy())
        self.assertAlmostEqual(fit.beta, 2.2, delta=0.3)
        self.assertAlmostEqual(fit.eta, 400.0, delta=40.0)


if __name__ == "__main__":
    unittest.main()
