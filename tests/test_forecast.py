import unittest

import numpy as np

from causal_or.datasets import load
from causal_or.ops import (
    bias,
    compare_forecasters,
    croston,
    error_summary,
    holt,
    holt_winters,
    mae,
    mape,
    mase,
    moving_average,
    rmse,
    rolling_origin_eval,
    seasonal_naive,
    ses,
)


class TestSmoothing(unittest.TestCase):
    def test_ses_constant_and_alpha_one(self):
        y = np.full(20, 7.0)
        res = ses(y, alpha=0.3, horizon=3)
        np.testing.assert_allclose(res.forecast, 7.0)
        np.testing.assert_allclose(res.fitted, 7.0)
        self.assertEqual(res.method, "ses")
        self.assertEqual(res.params["alpha"], 0.3)
        # alpha = 1: forecast is the naive last value, fitted[t] = y[t-1]
        r1 = ses(np.array([1.0, 2.0, 3.0, 4.0]), alpha=1.0, horizon=2)
        np.testing.assert_allclose(r1.fitted[1:], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(r1.forecast, [4.0, 4.0])
        self.assertIn("ses", res.summary())

    def test_holt_tracks_trend(self):
        t = np.arange(40, dtype=float)
        y = 2.0 + 3.0 * t
        res = holt(y, alpha=0.8, beta=0.8, horizon=5)
        expected = 2.0 + 3.0 * np.arange(40, 45)
        np.testing.assert_allclose(res.forecast, expected, atol=0.6)
        self.assertLess(abs(res.fitted[-1] - y[-1]), 0.6)
        self.assertEqual(res.method, "holt")

    def test_holt_winters_additive(self):
        rng = np.random.default_rng(0)
        t = np.arange(80, dtype=float)
        season = np.tile([0.0, 2.0, -1.0, 0.5], 20)
        y = 10.0 + 0.2 * t + season + rng.normal(scale=0.1, size=80)
        res = holt_winters(y, alpha=0.3, beta=0.05, gamma=0.2, season_length=4, horizon=4)
        expected = 10.0 + 0.2 * np.arange(80, 84) + np.array([0.0, 2.0, -1.0, 0.5])
        np.testing.assert_allclose(res.forecast, expected, atol=1.0)
        self.assertTrue(np.isnan(res.fitted[0]) and np.isnan(res.fitted[3]))
        self.assertTrue(np.all(np.isfinite(res.fitted[4:])))
        self.assertEqual(res.method, "holt_winters_add")

    def test_holt_winters_multiplicative(self):
        rng = np.random.default_rng(1)
        t = np.arange(80, dtype=float)
        pattern = np.tile([1.0, 1.3, 0.8, 1.05], 20)
        y = (20.0 + 0.1 * t) * pattern * (1 + rng.normal(scale=0.01, size=80))
        res = holt_winters(y, alpha=0.3, beta=0.05, gamma=0.2, season_length=4, multiplicative=True, horizon=4)
        expected = (20.0 + 0.1 * np.arange(80, 84)) * np.array([1.0, 1.3, 0.8, 1.05])
        np.testing.assert_allclose(res.forecast, expected, rtol=0.12)
        self.assertEqual(res.method, "holt_winters_mul")
        with self.assertRaises(ValueError):
            holt_winters(np.r_[y[:2], -1.0, y[3:]], season_length=4, multiplicative=True)

    def test_seasonal_naive_moving_average(self):
        y = np.array([10.0, 20.0, 30.0, 40.0, 11.0, 21.0])
        res = seasonal_naive(y, season_length=4, horizon=5)
        np.testing.assert_allclose(res.forecast, [30.0, 40.0, 11.0, 21.0, 30.0])
        self.assertTrue(np.isnan(res.fitted[0]))
        self.assertEqual(res.fitted[4], 10.0)
        ma = moving_average(np.array([1.0, 2.0, 3.0, 4.0]), window=2, horizon=1)
        self.assertAlmostEqual(ma.forecast[0], 3.5)
        self.assertAlmostEqual(ma.fitted[3], 2.5)
        self.assertTrue(np.isnan(ma.fitted[0]))

    def test_croston(self):
        y = np.array([0, 0, 5, 0, 0, 0, 8, 0, 0, 6, 0, 0, 0, 0, 7], dtype=float)
        res = croston(y, alpha=0.2, horizon=2)
        self.assertGreater(res.forecast[0], 0.0)
        self.assertEqual(res.forecast[0], res.forecast[1])
        self.assertTrue(np.all(res.fitted[:3] == 0.0))
        sba = croston(y, alpha=0.2, sba=True)
        self.assertAlmostEqual(sba.forecast[0], res.forecast[0] * (1 - 0.1))
        self.assertEqual(sba.method, "croston_sba")
        zeros = croston(np.zeros(10), alpha=0.2)
        self.assertTrue(np.all(zeros.forecast == 0.0))
        with self.assertRaises(ValueError):
            croston(y, alpha=0.0)
        with self.assertRaises(ValueError):
            croston(-y, alpha=0.2)

    def test_validation(self):
        with self.assertRaises(ValueError):
            ses([1.0])
        with self.assertRaises(ValueError):
            ses([1.0, 2.0], alpha=0.0)
        with self.assertRaises(ValueError):
            ses([1.0, 2.0], horizon=0)
        with self.assertRaises(ValueError):
            holt([1.0, 2.0])
        with self.assertRaises(ValueError):
            holt_winters(np.ones(6), season_length=4)
        with self.assertRaises(ValueError):
            seasonal_naive([1.0, 2.0], season_length=3)
        with self.assertRaises(ValueError):
            moving_average([1.0, np.nan, 3.0])
        with self.assertRaises(ValueError):
            moving_average([1.0, 2.0], window=0)


class TestMetrics(unittest.TestCase):
    def test_known_metrics(self):
        y = np.array([10.0, 20.0, 30.0, 40.0])
        f = np.array([12.0, 18.0, 33.0, 40.0])
        self.assertAlmostEqual(mae(y, f), (2 + 2 + 3 + 0) / 4)
        self.assertAlmostEqual(rmse(y, f), np.sqrt((4 + 4 + 9 + 0) / 4))
        self.assertAlmostEqual(bias(y, f), (2 - 2 + 3 + 0) / 4)
        self.assertAlmostEqual(mape(y, f), 100 * np.mean([2 / 10, 2 / 20, 3 / 30, 0]))
        s = error_summary(y, f)
        self.assertEqual(set(s), {"mae", "rmse", "bias", "mape", "mase"})

    def test_mape_skips_zeros_and_mase_scale(self):
        y = np.array([0.0, 10.0, 20.0])
        f = np.array([1.0, 12.0, 18.0])
        self.assertAlmostEqual(mape(y, f), 100 * np.mean([2 / 10, 2 / 20]))
        # seasonal-naive scale = mean(|y_t - y_{t-1}|) = (10 + 10)/2 = 10
        self.assertAlmostEqual(mase(y, f, season_length=1), np.mean([1.0, 2.0, 2.0]) / 10.0)
        self.assertTrue(np.isnan(mape(np.zeros(3), np.ones(3))))
        # nan predictions are ignored
        f_nan = np.array([12.0, np.nan, 33.0, 40.0])
        y4 = np.array([10.0, 20.0, 30.0, 40.0])
        self.assertAlmostEqual(mae(y4, f_nan), (2 + 3 + 0) / 3)
        with self.assertRaises(ValueError):
            mae([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            mase([1.0, 2.0], [1.0, 2.0], season_length=2)


class TestBacktesting(unittest.TestCase):
    def test_rolling_origin_on_seasonal_series(self):
        ds = load("demand_series", n=220, seed=0)
        y = ds.frame["demand"].to_numpy()
        hw = rolling_origin_eval(y, "holt_winters", initial_window=120, horizon=7, step=7,
                                 params={"season_length": 7}, season_length_for_mase=7)
        sn = rolling_origin_eval(y, "seasonal_naive", initial_window=120, horizon=7, step=7,
                                 params={"season_length": 7}, season_length_for_mase=7)
        self.assertGreater(hw["n_folds"], 5)
        self.assertEqual(hw["horizon"], 7)
        self.assertLess(hw["rmse"], sn["rmse"])
        self.assertLess(hw["mase"], sn["mase"])
        self.assertGreater(hw["mase"], 0.0)
        self.assertEqual(set(hw), {"method", "n_folds", "horizon", "mae", "rmse", "bias", "mape", "mase"})

    def test_compare_forecasters(self):
        ds = load("demand_series", n=180, seed=1)
        y = ds.frame["demand"].to_numpy()
        rows = compare_forecasters(y, ["ses", "holt", "seasonal_naive", "holt_winters"],
                                   initial_window=100, horizon=7, step=7,
                                   method_params={"holt_winters": {"season_length": 7},
                                                  "seasonal_naive": {"season_length": 7}},
                                   season_length_for_mase=7)
        self.assertEqual(len(rows), 4)
        rmses = [r["rmse"] for r in rows]
        self.assertEqual(rmses, sorted(rmses))
        hw = [r for r in rows if r["method"] == "holt_winters"][0]
        ses_row = [r for r in rows if r["method"] == "ses"][0]
        self.assertLess(hw["rmse"], ses_row["rmse"])

    def test_croston_on_intermittent_dataset(self):
        ds = load("intermittent_demand", n=200, seed=0)
        y = ds.frame["demand"].to_numpy()
        self.assertGreater(ds.truth["nonzero_rate"], 0.2)
        res = croston(y, alpha=0.2, horizon=6)
        self.assertGreater(res.forecast[0], 0.0)
        self.assertLess(res.forecast[0], ds.truth["mean_positive_size"] * 1.5)
        ev = rolling_origin_eval(y, "croston", initial_window=120, horizon=6, step=6)
        self.assertGreater(ev["n_folds"], 5)
        self.assertTrue(np.isfinite(ev["mae"]))

    def test_validation(self):
        y = np.arange(30.0)
        with self.assertRaises(ValueError):
            rolling_origin_eval(y, "unknown_method")
        with self.assertRaises(ValueError):
            rolling_origin_eval(y, "ses", initial_window=1, horizon=1)
        with self.assertRaises(ValueError):
            rolling_origin_eval(y, "ses", initial_window=10, horizon=0)
        with self.assertRaises(ValueError):
            rolling_origin_eval(y, "ses", initial_window=10, horizon=1, step=0)
        with self.assertRaises(ValueError):
            rolling_origin_eval([1.0, 2.0], "ses", initial_window=1, horizon=1)
        with self.assertRaises(ValueError):
            compare_forecasters(y, ["nope"], initial_window=10, horizon=1)
        self.assertEqual(rolling_origin_eval(y, "ses", initial_window=25, horizon=5, step=1)["n_folds"], 1)


if __name__ == "__main__":
    unittest.main()
