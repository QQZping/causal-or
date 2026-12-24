import unittest

import numpy as np

from causal_or.causal import CallawaySantAnna, StaggeredResult, TwoWayFixedEffects
from causal_or.datasets import load


def _panel(n_units=160, n_periods=10, cohorts=(4, 7), effect_slope=0.5, seed=0):
    ds = load("staggered_rollout", n_units=n_units, n_periods=n_periods, cohorts=cohorts,
              effect_slope=effect_slope, seed=seed)
    f = ds.frame
    return ds, f


class TestCallawaySantAnna(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds, cls.frame = _panel(n_units=240, seed=0)
        cls.res = CallawaySantAnna(n_boot=80, seed=0).fit(
            cls.frame["outcome"], cls.frame["unit"], cls.frame["period"], cls.frame["first_treat"]
        ).estimate()

    def test_overall_att_recovers_truth(self):
        truth = self.ds.truth["overall_att"]
        self.assertIsInstance(self.res, StaggeredResult)
        self.assertAlmostEqual(self.res.overall_att, truth, delta=0.22)
        self.assertGreater(self.res.overall_se, 0.0)
        self.assertLess(self.res.overall_ci[0], truth)
        self.assertGreater(self.res.overall_ci[1], truth)
        self.assertGreater(self.res.n_boot_valid, 40)
        self.assertEqual(self.res.groups, [4, 7])
        self.assertEqual(self.res.n_units, 240)

    def test_group_time_cells_match_truth(self):
        truth_cells = self.ds.truth["att_gt"]
        self.assertEqual(len(self.res.att_gt), len(truth_cells))
        errors = []
        seen = set()
        for row in self.res.att_gt:
            key = (int(row["group"]), int(row["time"]))
            seen.add(key)
            self.assertIn(key, truth_cells)
            self.assertGreater(row["se"], 0.0)
            self.assertGreaterEqual(row["time"], row["group"])
            self.assertEqual(row["n_treated"] + row["n_control"] > 0, True)
            errors.append(abs(row["att"] - truth_cells[key]))
        self.assertEqual(seen, set(truth_cells))
        self.assertLess(float(np.mean(errors)), 0.2)

    def test_event_study_recovers_dynamic_effects(self):
        truth_event = self.ds.truth["event_study"]
        got = {int(r["rel_time"]): r for r in self.res.event_study}
        self.assertEqual(set(got), set(truth_event))
        for rel, val in truth_event.items():
            self.assertAlmostEqual(got[rel]["att"], val, delta=0.3)
            self.assertGreater(got[rel]["se"], 0.0)
        for rel in sorted(got):
            self.assertEqual(got[rel]["att"] > 0, True)
        # effects increase with exposure time
        ordered = [got[r]["att"] for r in sorted(got)]
        self.assertTrue(all(b > a for a, b in zip(ordered, ordered[1:])))

    def test_null_effect(self):
        ds, f = _panel(n_units=120, effect_slope=0.0, seed=3)
        res = CallawaySantAnna(n_boot=50, seed=1).fit(f["outcome"], f["unit"], f["period"], f["first_treat"]).estimate()
        self.assertLess(abs(res.overall_att), 0.2)
        self.assertLess(res.overall_ci[0], 0.0)
        self.assertGreater(res.overall_ci[1], 0.0)
        self.assertLess(abs(ds.truth["overall_att"]), 1e-12)

    def test_unbalanced_and_validation(self):
        f = self.frame
        with self.assertRaises(ValueError):
            CallawaySantAnna().fit(f["outcome"].iloc[:-1], f["unit"].iloc[:-1], f["period"].iloc[:-1],
                                   f["first_treat"].iloc[:-1])
        bad_first = f["first_treat"].copy()
        bad_first.iloc[0] = np.nan
        with self.assertRaises(ValueError):
            CallawaySantAnna().fit(f["outcome"], f["unit"], f["period"], bad_first)
        units = np.sort(f["unit"].unique())
        ft = np.array([f.loc[f["unit"] == u, "first_treat"].iloc[0] for u in units])
        ft_early = ft.copy()
        ft_early[ft_early == 4] = 0
        with self.assertRaises(ValueError):
            CallawaySantAnna().fit(f["outcome"], f["unit"], f["period"], ft_early)
        ft_missing = ft.copy()
        ft_missing[np.isfinite(ft_missing)] = np.inf
        with self.assertRaises(ValueError):
            CallawaySantAnna().fit(f["outcome"], f["unit"], f["period"], ft_missing)
        # without never-treated units the later cohort has no controls, but the early
        # cohort is still identified from the not-yet-treated later cohort
        all_treated = np.where(units < 80, 4.0, 7.0)
        res_no_never = CallawaySantAnna(n_boot=30, seed=0).fit(
            f["outcome"], f["unit"], f["period"], all_treated
        ).estimate()
        self.assertEqual(res_no_never.groups, [4])
        self.assertTrue(all(row["time"] <= 6 for row in res_no_never.att_gt))
        self.assertGreater(res_no_never.n_units, 0)
        # a cohort smaller than min_units is rejected
        ft_small = ft.copy()
        ft_small[0] = 1.0
        with self.assertRaises(ValueError):
            CallawaySantAnna().fit(f["outcome"], f["unit"], f["period"], ft_small)
        with self.assertRaises(ValueError):
            CallawaySantAnna(n_boot=5)
        with self.assertRaises(ValueError):
            CallawaySantAnna(min_units=1)
        with self.assertRaises(ValueError):
            CallawaySantAnna(alpha=0.0)
        with self.assertRaises(ValueError):
            CallawaySantAnna(min_units=100).fit(f["outcome"], f["unit"], f["period"], ft)
        with self.assertRaises(RuntimeError):
            CallawaySantAnna().estimate()
        self.assertIn("Callaway-Sant'Anna", self.res.summary())
        self.assertIn("event study", self.res.summary())

    def test_twfe_contrast(self):
        # static TWFE is biased under this dynamic heterogeneity; CS recovers the truth.
        f = self.frame
        twfe = TwoWayFixedEffects().fit(f["outcome"], f["unit"], f["period"], f["treated"]).estimate()
        truth = self.ds.truth["overall_att"]
        cs_err = abs(self.res.overall_att - truth)
        twfe_err = abs(twfe.estimate - truth)
        self.assertGreater(twfe_err, cs_err)
        self.assertGreater(twfe_err, 0.2)
        self.assertLess(cs_err, 0.1)

    def test_reproducible(self):
        f = self.frame
        a = CallawaySantAnna(n_boot=30, seed=4).fit(f["outcome"], f["unit"], f["period"], f["first_treat"]).estimate()
        b = CallawaySantAnna(n_boot=30, seed=4).fit(f["outcome"], f["unit"], f["period"], f["first_treat"]).estimate()
        self.assertEqual(a.overall_se, b.overall_se)
        self.assertEqual(a.overall_att, b.overall_att)


if __name__ == "__main__":
    unittest.main()
