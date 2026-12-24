import unittest

import numpy as np
from scipy import stats

try:  # statsmodels is an optional test dependency used only as an independent reference
    from statsmodels.duration.hazard_regression import PHReg  # noqa: F401
    from statsmodels.duration.survfunc import SurvfuncRight, survdiff  # noqa: F401

    HAS_STATSMODELS = True
except Exception:  # pragma: no cover - exercised only on minimal installs
    HAS_STATSMODELS = False


from causal_or.causal import (
    CoxPH,
    cox_ph,
    kaplan_meier,
    logrank_test,
    nelson_aalen,
    rmst,
    rmst_difference,
)
from causal_or.datasets import load


def _surv_data(n=800, seed=0, hr=0.55, beta_age=0.4, censor_rate=0.002):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    treat = (rng.uniform(size=n) < 0.5).astype(float)
    rate = 0.004 * np.exp(np.log(hr) * treat + beta_age * x)
    latent = rng.exponential(1.0, size=n) / rate
    censor = rng.exponential(1.0 / censor_rate, size=n)
    time = np.minimum(latent, censor)
    event = (latent <= censor).astype(int)
    return time, event, treat, x


class TestKaplanMeier(unittest.TestCase):
    @unittest.skipUnless(HAS_STATSMODELS, "statsmodels is an optional test dependency")
    def test_matches_statsmodels(self):
        from statsmodels.duration.survfunc import SurvfuncRight

        time, event, _, _ = _surv_data(seed=1)
        km = kaplan_meier(time, event)
        ref = SurvfuncRight(time, event)
        self.assertEqual(len(km.times), len(ref.surv_times))
        np.testing.assert_allclose(km.times, ref.surv_times, rtol=1e-12)
        np.testing.assert_allclose(km.survival, ref.surv_prob, rtol=1e-10, atol=1e-12)
        pos = np.isfinite(ref.surv_prob_se)
        np.testing.assert_allclose(km.var[pos], ref.surv_prob_se[pos] ** 2, rtol=1e-8, atol=1e-14)
        self.assertTrue(np.all(km.var[~pos] == 0.0))
        # median: first time the curve reaches <= 0.5
        med = float(km.times[np.flatnonzero(km.survival <= 0.5)[0]])
        self.assertEqual(km.median, med)

    def test_structure_and_ci(self):
        time, event, _, _ = _surv_data(seed=2)
        km = kaplan_meier(time, event, alpha=0.1)
        self.assertTrue(np.all(np.diff(km.survival) <= 1e-15))
        self.assertTrue(np.all(km.ci_low <= km.survival + 1e-12))
        self.assertTrue(np.all(km.survival <= km.ci_high + 1e-12))
        self.assertTrue(np.all(km.ci_low >= 0) and np.all(km.ci_high <= 1))
        self.assertTrue(np.all(np.diff(km.at_risk) <= 0))
        self.assertEqual(km.n, time.size)
        self.assertEqual(km.n_events, int(event.sum()))
        self.assertEqual(km.evaluate(-1.0), 1.0)
        self.assertEqual(km.evaluate(float(km.times[0])), float(km.survival[0]))
        self.assertAlmostEqual(km.evaluate(float(km.times[-1])), float(km.survival[-1]))
        self.assertIn("Kaplan-Meier", km.summary())

    def test_no_censoring_and_censoring(self):
        rng = np.random.default_rng(3)
        t = rng.exponential(5.0, size=3000)
        km = kaplan_meier(t)
        self.assertEqual(km.n_events, 3000)
        self.assertAlmostEqual(km.evaluate(5.0), np.exp(-1.0), delta=0.05)
        # heavy early censoring reduces at-risk counts and event count
        c = np.minimum(rng.exponential(2.0, size=3000), t)
        ev = (t <= 2.0).astype(int)
        km2 = kaplan_meier(c, ev)
        self.assertLess(km2.n_events, 3000)
        self.assertTrue(np.all(km2.at_risk <= 3000))

    def test_validation(self):
        with self.assertRaises(ValueError):
            kaplan_meier([1.0])
        with self.assertRaises(ValueError):
            kaplan_meier([1.0, -2.0, 3.0])
        with self.assertRaises(ValueError):
            kaplan_meier([1.0, 2.0, 3.0], [0, 0, 0])
        with self.assertRaises(ValueError):
            kaplan_meier([1.0, 2.0], [1, 0, 1])
        with self.assertRaises(ValueError):
            kaplan_meier([1.0, 2.0, 3.0], [1, 1, 1], alpha=1.5)

    def test_nelson_aalen(self):
        time, event, _, _ = _surv_data(seed=4)
        t, H, V = nelson_aalen(time, event)
        self.assertTrue(np.all(np.diff(H) >= 0))
        self.assertTrue(np.all(np.diff(V) >= 0))
        km = kaplan_meier(time, event)
        positive = km.survival > 1e-9
        self.assertGreater(int(positive.sum()), 100)
        # -log(S_KM) >= H_NA always (log(1-x) <= -x), and they agree closely while S is not tiny
        self.assertTrue(np.all(H[positive] <= -np.log(km.survival[positive]) + 1e-12))
        not_tiny = km.survival > 0.1
        np.testing.assert_allclose(H[not_tiny], -np.log(km.survival[not_tiny]), rtol=0.01)
        # Nelson-Aalen is the first-order expansion of -log(Kaplan-Meier): close but not equal
        self.assertLess(abs(H[-1] - (-np.log(km.survival[-1]))), 0.5)


class TestLogRank(unittest.TestCase):
    def test_detects_difference(self):
        time, event, treat, _ = _surv_data(n=1000, seed=5, hr=0.5, censor_rate=0.001)
        res = logrank_test(time, event, treat)
        self.assertEqual(res.df, 1)
        self.assertGreater(res.statistic, 10.0)
        self.assertLess(res.p_value, 1e-3)
        self.assertIn("Log-rank", res.summary())

    def test_null_no_difference(self):
        time, event, treat, _ = _surv_data(n=1000, seed=6, hr=1.0, censor_rate=0.001)
        res = logrank_test(time, event, treat)
        self.assertGreater(res.p_value, 0.01)
        self.assertAlmostEqual(float(res.observed.sum()), float(res.expected.sum()), places=8)

    @unittest.skipUnless(HAS_STATSMODELS, "statsmodels is an optional test dependency")
    def test_three_groups_matches_statsmodels(self):
        from statsmodels.duration.survfunc import survdiff

        rng = np.random.default_rng(7)
        g = rng.integers(0, 3, size=600)
        rate = np.array([0.1, 0.15, 0.2])[g]
        latent = rng.exponential(1.0, size=600) / rate
        c = rng.exponential(1.0 / 0.01, size=600)
        time = np.minimum(latent, c)
        event = (latent <= c).astype(int)
        ours = logrank_test(time, event, g)
        ref = survdiff(time, event, g)
        self.assertEqual(ours.df, 2)
        self.assertAlmostEqual(ours.statistic, float(ref[0]), delta=1e-6)
        self.assertAlmostEqual(ours.p_value, float(ref[1]), delta=1e-6)
        self.assertGreater(ours.statistic, 0.0)

    def test_validation(self):
        t = np.arange(1.0, 11.0)
        e = np.ones(10)
        with self.assertRaises(ValueError):
            logrank_test(t, e, np.zeros(10))
        with self.assertRaises(ValueError):
            logrank_test(t, e, np.arange(9))
        with self.assertRaises(ValueError):
            logrank_test(t, e * 0, np.r_[np.zeros(5), np.ones(5)])


class TestRMST(unittest.TestCase):
    def test_exponential_analytic(self):
        rng = np.random.default_rng(8)
        n = 6000
        t = rng.exponential(10.0, size=n)
        tau = 12.0
        res = rmst(t, tau=tau)
        truth = 10.0 * (1.0 - np.exp(-tau / 10.0))
        self.assertAlmostEqual(res.rmst, truth, delta=3.0 * res.se + 0.05)
        self.assertLess(res.ci_low, res.rmst)
        self.assertGreater(res.ci_high, res.rmst)
        self.assertAlmostEqual(res.tau, tau)
        self.assertIn("RMST", res.summary())

    def test_full_horizon_and_no_events(self):
        t = np.array([1.0, 2.0, 3.0, 4.0])
        r = rmst(t, tau=4.0)
        # area under the empirical survival step function
        expected = 1.0 * 1 + 0.75 * 1 + 0.5 * 1 + 0.25 * 1
        self.assertAlmostEqual(r.rmst, expected, places=10)
        r_long = rmst(t, tau=6.0)  # beyond last event: S stays at 0 after final event
        self.assertGreaterEqual(r_long.rmst, r.rmst)
        with self.assertRaises(ValueError):
            rmst(t, tau=0.0)
        with self.assertRaises(ValueError):
            rmst(t, tau=-1.0)

    def test_rmst_difference_on_trial(self):
        ds = load("treated_failures", n_units=800, seed=0, hazard_ratio=0.55)
        f = ds.frame
        out = rmst_difference(f["time"].to_numpy(), f["event"].to_numpy(), f["program"].to_numpy(), tau=300.0)
        self.assertGreater(out["difference"], 0.0)
        self.assertLess(out["p_value"], 0.05)
        self.assertLess(out["ci_low"], out["difference"])
        self.assertGreater(out["ci_high"], out["difference"])
        self.assertEqual(out["tau"], 300.0)
        # exponential RMST at tau for the control arm
        lam0 = ds.truth["lambda_control"]
        expected_rmst0 = (1.0 - np.exp(-lam0 * 300.0)) / lam0
        self.assertAlmostEqual(out["rmst_control"], expected_rmst0, delta=25.0)
        with self.assertRaises(ValueError):
            rmst_difference(f["time"], f["event"], np.where(f["program"] > 0, 2, 0))


class TestCox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.time, cls.event, cls.treat, cls.age = _surv_data(n=800, seed=9)
        cls.X = np.column_stack([cls.treat, cls.age])

    @unittest.skipUnless(HAS_STATSMODELS, "statsmodels is an optional test dependency")
    def test_matches_statsmodels_breslow(self):
        from statsmodels.duration.hazard_regression import PHReg

        ours = cox_ph(self.X, self.time, self.event, names=["program", "age"])
        ref = PHReg(self.time, self.X, status=self.event, ties="breslow").fit()
        np.testing.assert_allclose(ours.coef, ref.params, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(ours.se, ref.bse, rtol=1e-7, atol=1e-8)
        self.assertAlmostEqual(ours.loglik, float(ref.llf), delta=1e-6)
        self.assertGreater(ours.concordance, 0.55)
        self.assertEqual(ours.n, 800)
        self.assertEqual(ours.n_events, int(self.event.sum()))

    @unittest.skipUnless(HAS_STATSMODELS, "statsmodels is an optional test dependency")
    def test_handles_tied_times(self):
        from statsmodels.duration.hazard_regression import PHReg

        t_tied = np.round(self.time, 1)
        ours = cox_ph(self.X, t_tied, self.event)
        ref = PHReg(t_tied, self.X, status=self.event, ties="breslow").fit()
        np.testing.assert_allclose(ours.coef, ref.params, rtol=1e-6, atol=1e-8)
        self.assertGreater(len(np.unique(t_tied[self.event == 1])), 10)
        self.assertLess(len(np.unique(t_tied[self.event == 1])), int(self.event.sum()))

    def test_inference_fields_and_summary(self):
        cox = CoxPH(alpha=0.05).fit(self.X, self.time, self.event, names=["program", "age"])
        res = cox.estimate()
        np.testing.assert_allclose(res.hazard_ratio, np.exp(res.coef))
        self.assertTrue(np.all(res.hr_ci_low < res.hazard_ratio))
        self.assertTrue(np.all(res.hr_ci_high > res.hazard_ratio))
        self.assertTrue(np.all(res.p_value < 0.05))
        self.assertLess(res.coef[0], 0.0)  # protective programme
        self.assertAlmostEqual(res.coef[0], np.log(0.55), delta=0.15)
        self.assertAlmostEqual(res.coef[1], 0.4, delta=0.15)
        self.assertIn("Cox PH", cox.summary())
        self.assertEqual(res.loglik_null, cox.estimate().loglik_null)
        self.assertGreater(res.loglik, res.loglik_null)

    def test_trial_dataset(self):
        ds = load("treated_failures", n_units=1200, seed=0)
        f = ds.frame
        res = cox_ph(f[["program", "age"]].to_numpy(), f["time"].to_numpy(), f["event"].to_numpy(),
                     names=["program", "age"])
        self.assertAlmostEqual(res.hazard_ratio[0], ds.truth["hazard_ratio"], delta=0.12)
        self.assertAlmostEqual(res.coef[1], ds.truth["beta_age"], delta=0.15)
        self.assertTrue(res.hr_ci_low[0] < ds.truth["hazard_ratio"] < res.hr_ci_high[0])

    def test_validation(self):
        with self.assertRaises(RuntimeError):
            CoxPH().estimate()
        with self.assertRaises(ValueError):
            cox_ph(self.X[:-1], self.time, self.event)
        with self.assertRaises(ValueError):
            cox_ph(np.ones((800, 0)), self.time, self.event)
        with self.assertRaises(ValueError):
            cox_ph(np.full((800, 1), np.nan), self.time, self.event)
        with self.assertRaises(ValueError):
            cox_ph(self.X, self.time, self.event, names=["only_one"])
        with self.assertRaises(ValueError):
            cox_ph(self.X, self.time, np.zeros(800))


if __name__ == "__main__":
    unittest.main()
