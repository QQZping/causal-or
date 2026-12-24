import math
import unittest

import numpy as np
from scipy import stats

from causal_or.ops.reliability import (
    WeibullFit,
    age_replacement_interval,
    block_replacement_interval,
    expected_renewals,
    maintenance_plan_summary,
    mtbf,
    residual_life,
    weibull_fit,
)


class TestWeibullFit(unittest.TestCase):
    def test_recovers_parameters(self):
        rng = np.random.default_rng(0)
        true = WeibullFit(beta=2.0, eta=100.0, loglik=0.0, n=0, n_failures=0)
        t = true.quantile(rng.uniform(size=6000))
        fit = weibull_fit(t)
        self.assertTrue(fit.converged)
        self.assertAlmostEqual(fit.beta, 2.0, delta=0.08)
        self.assertAlmostEqual(fit.eta, 100.0, delta=2.5)
        self.assertEqual(fit.n, 6000)
        self.assertEqual(fit.n_failures, 6000)
        self.assertLessEqual(fit.loglik, 0.0)
        # log-likelihood at the truth should be lower than at the MLE
        ll_true = float(
            np.sum(np.log(2.0) - np.log(100.0) + (2.0 - 1) * (np.log(t) - np.log(100.0)))
            - np.sum((t / 100.0) ** 2.0)
        )
        self.assertGreaterEqual(fit.loglik, ll_true - 1e-6)

    def test_exponential_special_case(self):
        rng = np.random.default_rng(1)
        t = rng.exponential(scale=50.0, size=5000)
        fit = weibull_fit(t)
        self.assertAlmostEqual(fit.beta, 1.0, delta=0.06)
        self.assertAlmostEqual(fit.eta, 50.0, delta=2.5)
        self.assertAlmostEqual(fit.mean(), fit.eta, delta=1.0)

    def test_moments_quantiles_consistency(self):
        rng = np.random.default_rng(2)
        t = WeibullFit(2.5, 80.0, 0.0, 0, 0).quantile(rng.uniform(size=40000))
        fit = weibull_fit(t)
        # empirical quantile vs model quantile
        self.assertAlmostEqual(float(np.quantile(t, 0.9)), float(fit.quantile(0.9)), delta=2.0)
        self.assertAlmostEqual(float(t.mean()), fit.mean(), delta=1.0)
        self.assertAlmostEqual(float(t.std()), fit.std(), delta=1.0)
        self.assertAlmostEqual(float(fit.cdf(fit.quantile(0.5))), 0.5, places=6)
        self.assertAlmostEqual(float(fit.reliability(0.0)), 1.0)
        self.assertAlmostEqual(float(fit.hazard(fit.eta)), fit.beta / fit.eta, places=8)

    def test_right_censoring(self):
        rng = np.random.default_rng(3)
        true = WeibullFit(beta=3.0, eta=60.0, loglik=0.0, n=0, n_failures=0)
        t = true.quantile(rng.uniform(size=5000))
        censor_time = 75.0
        observed = np.minimum(t, censor_time)
        censored = t > censor_time
        self.assertGreater(censored.mean(), 0.05)
        fit = weibull_fit(observed, censored=censored)
        self.assertAlmostEqual(fit.beta, 3.0, delta=0.25)
        self.assertAlmostEqual(fit.eta, 60.0, delta=4.0)
        self.assertEqual(fit.n_failures, int((~censored).sum()))
        # ignoring censoring materially distorts the shape estimate
        naive = weibull_fit(observed)
        self.assertGreater(abs(naive.beta - fit.beta), 0.2)

    def test_validation(self):
        with self.assertRaises(ValueError):
            weibull_fit([1.0])
        with self.assertRaises(ValueError):
            weibull_fit([1.0, -2.0, 3.0])
        with self.assertRaises(ValueError):
            weibull_fit([1.0, 2.0, 3.0], censored=[1, 1, 1])
        with self.assertRaises(ValueError):
            weibull_fit([1.0, 2.0], censored=[0])
        fit = weibull_fit([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            fit.quantile(1.0)
        self.assertIn("Weibull MLE", fit.summary())


class TestMaintenance(unittest.TestCase):
    def test_mtbf(self):
        self.assertAlmostEqual(mtbf([1.0, 2.0, 3.0]), 2.0)
        self.assertAlmostEqual(mtbf([10.0, 10.0]), 10.0)
        self.assertAlmostEqual(mtbf([2.0, 4.0, 6.0], censored=[False, True, False]), 12.0 / 2)
        with self.assertRaises(ValueError):
            mtbf([1.0, 2.0], censored=[True, True])
        with self.assertRaises(ValueError):
            mtbf([1.0, 2.0], censored=[True])

    def test_age_replacement_exponential_closed_form(self):
        fit = WeibullFit(beta=1.0, eta=100.0, loglik=0.0, n=0, n_failures=0)
        cf, cp = 500.0, 100.0
        res = age_replacement_interval(cf, cp, fit)
        # constant hazard (memoryless) => preventive replacement never pays off
        self.assertEqual(res["interval"], float("inf"))
        self.assertAlmostEqual(res["cost_rate"], cf / 100.0, delta=1e-6)
        self.assertAlmostEqual(res["savings"], 0.0, places=8)

    def test_age_replacement_increasing_hazard(self):
        fit = WeibullFit(beta=3.0, eta=100.0, loglik=0.0, n=0, n_failures=0)
        import math as _m

        res = age_replacement_interval(400.0, 100.0, fit)
        self.assertGreater(res["interval"], 0.0)
        self.assertLess(res["interval"], fit.mean())
        self.assertGreater(res["savings"], 0.0)
        # check local optimality against the cost-rate function itself
        from scipy import integrate

        def rate(T):
            return (100.0 + 300.0 * float(fit.cdf(T))) / integrate.quad(lambda u: float(fit.reliability(u)), 0, T)[0]

        Tstar = res["interval"]
        self.assertLessEqual(rate(Tstar), rate(Tstar * 0.9) + 1e-6)
        self.assertLessEqual(rate(Tstar), rate(Tstar * 1.1) + 1e-6)
        self.assertAlmostEqual(rate(Tstar), res["cost_rate"], delta=1e-4)
        self.assertLess(rate(Tstar), rate(fit.mean()))

    def test_residual_life(self):
        exp_fit = WeibullFit(beta=1.0, eta=100.0, loglik=0.0, n=0, n_failures=0)
        self.assertAlmostEqual(residual_life(30.0, exp_fit), 100.0, delta=1e-3)
        wear = WeibullFit(beta=3.0, eta=100.0, loglik=0.0, n=0, n_failures=0)
        r0 = residual_life(0.0, wear)
        r50 = residual_life(50.0, wear)
        self.assertAlmostEqual(r0, wear.mean(), delta=1e-2)
        self.assertLess(r50, r0)
        self.assertGreater(r50, 0.0)
        with self.assertRaises(ValueError):
            residual_life(-1.0, wear)

    def test_expected_renewals_exponential(self):
        exp_fit = WeibullFit(beta=1.0, eta=100.0, loglik=0.0, n=0, n_failures=0)
        # Poisson process: E[N(t)] = t / eta
        for t in (50.0, 200.0, 400.0):
            self.assertAlmostEqual(expected_renewals(t, exp_fit), t / 100.0, delta=0.05)
        self.assertEqual(expected_renewals(0.0, exp_fit), 0.0)
        wear = WeibullFit(beta=3.0, eta=100.0, loglik=0.0, n=0, n_failures=0)
        # wear-out: fewer renewals than exponential with same mean
        self.assertLess(expected_renewals(200.0, wear), expected_renewals(200.0, exp_fit))

    def test_block_replacement_and_summary(self):
        wear = WeibullFit(beta=3.0, eta=100.0, loglik=0.0, n=0, n_failures=0)
        res = block_replacement_interval(400.0, 100.0, wear, n_grid=10)
        self.assertGreater(res["interval"], 0.0)
        self.assertGreater(res["cost_rate"], 0.0)
        plan = maintenance_plan_summary(wear, 400.0, 100.0)
        for key in ("beta", "eta", "mttf", "median", "age_replacement", "block_replacement"):
            self.assertIn(key, plan)

    def test_validation(self):
        fit = WeibullFit(2.0, 100.0, 0.0, 0, 0)
        with self.assertRaises(ValueError):
            age_replacement_interval(0, 1, fit)
        with self.assertRaises(ValueError):
            age_replacement_interval(50, 100, fit)
        with self.assertRaises(ValueError):
            block_replacement_interval(-1, 1, fit)


if __name__ == "__main__":
    unittest.main()
