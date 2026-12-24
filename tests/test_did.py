import unittest

import numpy as np

from causal_or.causal import DiD2x2, TwoWayFixedEffects, event_study


def _panel(n_units=80, n_periods=8, first_treat_period=4, treat_frac=0.5, effect=1.5, seed=0,
           dynamic=None, pre_violation=0.0, noise=0.4):
    rng = np.random.default_rng(seed)
    unit_fe = rng.normal(scale=2.0, size=n_units)
    time_fe = np.linspace(0, 1.2, n_periods)
    n_treated = int(n_units * treat_frac)
    first = np.full(n_units, np.inf)
    first[:n_treated] = first_treat_period
    units, times, ys, treats = [], [], [], []
    for i in range(n_units):
        for t in range(n_periods):
            D = 1.0 if (np.isfinite(first[i]) and t >= first[i]) else 0.0
            val = 1.0 + unit_fe[i] + time_fe[t] + noise * rng.normal()
            if D:
                if dynamic is not None:
                    rel = t - int(first[i])
                    val += dynamic.get(rel, effect)
                else:
                    val += effect
            if pre_violation and np.isfinite(first[i]):
                rel = t - int(first[i])
                if rel == -2:
                    val += pre_violation
            units.append(i)
            times.append(t)
            ys.append(val)
            treats.append(D)
    return (np.array(ys), np.array(units), np.array(times), np.array(treats), first)


class TestDiD2x2(unittest.TestCase):
    def test_constant_effect(self):
        rng = np.random.default_rng(1)
        n = 4000
        T = (rng.uniform(size=n) < 0.5).astype(float)
        post = (rng.uniform(size=n) < 0.5).astype(float)
        y = 1.0 + 0.5 * T + 0.3 * post + 1.2 * T * post + rng.normal(scale=0.5, size=n)
        est = DiD2x2().fit(y, T, post).estimate()
        self.assertAlmostEqual(est.estimate, 1.2, delta=0.08)
        self.assertEqual(est.estimand, "ATT")
        self.assertEqual(est.method, "did-2x2")
        self.assertAlmostEqual(est.estimate, est.detail["raw_did"], delta=0.06)
        self.assertEqual(set(est.detail) >= {"mean_treat_pre", "mean_control_post"}, True)
        self.assertTrue(est.significant)

    def test_ses_and_cells(self):
        rng = np.random.default_rng(2)
        y = rng.normal(size=200)
        T = np.r_[np.ones(100), np.zeros(100)]
        post = np.tile([1.0, 0.0], 100)
        did = DiD2x2().fit(y, T, post)
        est = did.estimate()
        self.assertGreater(est.se, 0)
        cell_diff = (y[(T == 1) & (post == 1)].mean() - y[(T == 1) & (post == 0)].mean()) - (
            y[(T == 0) & (post == 1)].mean() - y[(T == 0) & (post == 0)].mean()
        )
        self.assertAlmostEqual(est.detail["raw_did"], cell_diff, places=8)
        self.assertIn("ATT", did.summary())

    def test_validation(self):
        with self.assertRaises(ValueError):
            DiD2x2().fit(np.ones(10), np.ones(10), np.ones(10))
        with self.assertRaises(ValueError):
            DiD2x2().fit(np.ones(10), np.arange(10.0), np.r_[np.ones(5), np.zeros(5)])
        with self.assertRaises(ValueError):
            DiD2x2().fit(np.ones(10), np.r_[np.ones(5), np.zeros(5)], np.ones(5))
        with self.assertRaises(RuntimeError):
            DiD2x2().estimate()


class TestTWFE(unittest.TestCase):
    def test_recovers_att_with_two_way_fe(self):
        y, unit, time, treat, first = _panel(n_units=100, effect=1.5, seed=3)
        est = TwoWayFixedEffects().fit(y, unit, time, treat).estimate()
        self.assertAlmostEqual(est.estimate, 1.5, delta=0.12)
        self.assertEqual(est.method, "twfe-did")
        self.assertEqual(est.detail["n_units"], 100)
        self.assertEqual(est.detail["n_periods"], 8)
        self.assertTrue(est.significant)

    def test_validation(self):
        y, unit, time, treat, first = _panel(n_units=10, seed=4)
        with self.assertRaises(ValueError):
            TwoWayFixedEffects().fit(y[:-1], unit, time, treat)
        with self.assertRaises(ValueError):
            TwoWayFixedEffects().fit(y, unit, time, treat * 2.0)
        with self.assertRaises(RuntimeError):
            TwoWayFixedEffects().estimate()


class TestEventStudy(unittest.TestCase):
    def test_dynamic_effects_and_pre_trends(self):
        dyn = {-3: 0.0, -2: 0.0, -1: 0.0, 0: 0.5, 1: 1.0, 2: 1.5, 3: 1.5}
        y, unit, time, treat, first = _panel(n_units=120, n_periods=8, first_treat_period=4,
                                              dynamic=dyn, noise=0.4, seed=5)
        res = event_study(y, unit, time, first, ref=-1)
        self.assertEqual(res.rel_times, [-4, -3, -2, 0, 1, 2, 3])
        self.assertNotIn(-1, res.rel_times)
        got = dict(zip(res.rel_times, res.coef))
        self.assertAlmostEqual(got[0], 0.5, delta=0.2)
        self.assertAlmostEqual(got[1], 1.0, delta=0.2)
        self.assertAlmostEqual(got[2], 1.5, delta=0.2)
        for k in (-4, -3, -2):
            self.assertAlmostEqual(got[k], 0.0, delta=0.2)
        self.assertTrue(res.pre_trend_ok())
        self.assertGreater(res.pre_joint_p, 0.05)
        self.assertEqual(res.n_units, 120)
        self.assertEqual(len(res.ci()), len(res.rel_times))
        lo, hi = res.ci(rel_time=1)
        self.assertLess(lo, hi)
        self.assertIn("Event study", res.summary())

    def test_detects_pre_trend_violation(self):
        dyn = {-3: 0.0, -2: 0.0, -1: 0.0, 0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}
        y, unit, time, treat, first = _panel(n_units=150, n_periods=8, first_treat_period=4,
                                              dynamic=dyn, pre_violation=0.9, noise=0.35, seed=6)
        res = event_study(y, unit, time, first, ref=-1)
        self.assertFalse(res.pre_trend_ok())
        self.assertLess(res.pre_joint_p, 0.05)

    def test_never_treated_units_and_validation(self):
        y, unit, time, treat, first = _panel(n_units=60, treat_frac=0.5, seed=7)
        first_mixed = first.copy()
        first_mixed[30:] = np.inf  # half of the controls are also never treated (all are)
        res = event_study(y, unit, time, first_mixed)
        self.assertTrue(np.all(np.isfinite(res.coef)))
        with self.assertRaises(ValueError):
            event_study(y[:-1], unit, time, first)
        with self.assertRaises(ValueError):
            event_study(y, unit, time, first[:-1])
        with self.assertRaises(ValueError):
            event_study(y, unit, time[:-1], first)


if __name__ == "__main__":
    unittest.main()
