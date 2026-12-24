import unittest

import numpy as np

from causal_or.causal import SyntheticControl


def _sc_panel(n_pre=15, n_post=8, n_donors=12, effect=2.0, seed=0, noise=0.2):
    rng = np.random.default_rng(seed)
    T = n_pre + n_post
    donors = np.cumsum(rng.normal(scale=0.4, size=(T, n_donors)), axis=0) + rng.normal(size=(1, n_donors))
    treated = 0.6 * donors[:, 0] + 0.4 * donors[:, 1] + rng.normal(scale=noise, size=T)
    treated[n_pre:] += effect
    return np.column_stack([treated, donors])


class TestSyntheticControl(unittest.TestCase):
    def test_recovers_effect_and_weights(self):
        Y = _sc_panel(seed=70)
        sc = SyntheticControl(n_pre=15, placebo=False).fit(Y, donor_names=[f"d{j}" for j in range(12)])
        res = sc.estimate()
        self.assertAlmostEqual(res.att, 2.0, delta=0.6)
        self.assertEqual(res.weights.shape, (12,))
        self.assertAlmostEqual(float(res.weights.sum()), 1.0, places=6)
        self.assertTrue(np.all(res.weights >= -1e-8))
        self.assertEqual(len(res.gap), 8)
        self.assertAlmostEqual(float(res.gap.mean()), res.att)
        self.assertLess(res.pre_rmspe, 0.4)
        self.assertGreater(res.rmspe_ratio, 1.5)
        self.assertAlmostEqual(float(res.weights[0] + res.weights[1]), 1.0, delta=0.2)
        self.assertIn("Synthetic control", sc.summary())

    def test_null_effect_produces_small_gap(self):
        Y = _sc_panel(effect=0.0, seed=71)
        res = SyntheticControl(n_pre=15, placebo=False).fit(Y).estimate()
        self.assertLess(abs(res.att), 0.4)
        self.assertLess(res.rmspe_ratio, 1.8)

    def test_placebo_inference(self):
        Y = _sc_panel(n_pre=12, n_post=6, n_donors=10, effect=3.0, seed=72, noise=0.15)
        res = SyntheticControl(n_pre=12, placebo=True).fit(Y).estimate()
        self.assertIsNotNone(res.placebo_p)
        self.assertEqual(len(res.placebo_ratios), 10)
        self.assertLessEqual(res.placebo_p, 0.2)
        self.assertAlmostEqual(res.att, 3.0, delta=0.8)

    def test_placebo_donor_pool_excludes_treated_unit(self):
        # regression test: pseudo-treated donors must be fitted from the actual donor
        # columns only. Including the treated unit made every placebo ratio collapse
        # onto the treated ratio and destroyed the permutation p-value.
        Y = _sc_panel(effect=3.0, seed=74)
        res = SyntheticControl(n_pre=15, placebo=True).fit(Y).estimate()
        self.assertLessEqual(res.placebo_p, 0.05)
        self.assertGreater(res.rmspe_ratio, 2.0 * max(res.placebo_ratios))
        Y0 = _sc_panel(effect=0.0, seed=74)
        res0 = SyntheticControl(n_pre=15, placebo=True).fit(Y0).estimate()
        self.assertGreaterEqual(res0.placebo_p, 0.5)
        self.assertLess(abs(res0.att), 0.5)

    def test_validation(self):
        Y = _sc_panel(seed=73)
        with self.assertRaises(ValueError):
            SyntheticControl(n_pre=1)
        with self.assertRaises(ValueError):
            SyntheticControl(n_pre=40).fit(Y)
        with self.assertRaises(ValueError):
            SyntheticControl(n_pre=15).fit(Y[:, :2])
        with self.assertRaises(ValueError):
            SyntheticControl(n_pre=15).fit(Y.ravel())
        with self.assertRaises(ValueError):
            SyntheticControl(n_pre=15).fit(np.where(Y > np.median(Y), np.nan, Y))
        with self.assertRaises(ValueError):
            SyntheticControl(n_pre=15).fit(Y, donor_names=["a", "b"])
        with self.assertRaises(RuntimeError):
            SyntheticControl(n_pre=15).estimate()

    def test_single_donor_and_deterministic_fit(self):
        T = 10
        d = np.arange(T, dtype=float)
        Y = np.column_stack([d + 0.0, d, 2 * d])
        Y[6:, 0] += 1.0
        res = SyntheticControl(n_pre=6, placebo=False).fit(Y).estimate()
        # with a deterministic single exact donor the pre-fit can be perfect
        self.assertGreater(res.rmspe_ratio, 1.0)
        self.assertAlmostEqual(res.weights.sum(), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
