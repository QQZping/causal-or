#!/usr/bin/env python3
"""Example 10: forecast backtesting on seasonal and intermittent demand.

Run: python examples/10_forecast_backtest.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_or.datasets import load
from causal_or.ops import compare_forecasters, croston, holt_winters


def main() -> None:
    ds = load("demand_series", n=220, seed=0)
    y = ds.frame["demand"].to_numpy()
    rows = compare_forecasters(
        y, ["ses", "holt", "seasonal_naive", "holt_winters"], initial_window=120, horizon=7, step=7,
        method_params={"holt_winters": {"season_length": 7}, "seasonal_naive": {"season_length": 7}},
        season_length_for_mase=7,
    )
    print("rolling-origin backtest (14 folds, horizon 7), sorted by RMSE:")
    for r in rows:
        print(f"  {r['method']:14s} RMSE {r['rmse']:7.3f}  MAE {r['mae']:6.3f}  MASE {r['mase']:.3f}  bias {r['bias']:+.2f}")
    best = holt_winters(y, season_length=7, horizon=7)
    print("Holt-Winters next 7 days:", [round(float(v), 1) for v in best.forecast])

    ds2 = load("intermittent_demand", n=200, seed=0)
    y2 = ds2.frame["demand"].to_numpy()
    fit = croston(y2, alpha=0.2, horizon=6)
    print(f"\nintermittent demand: {100 * ds2.truth['nonzero_rate']:.0f}% non-zero orders, "
          f"mean size {ds2.truth['mean_positive_size']:.1f}")
    print("Croston next 6 demand periods:", [round(float(v), 2) for v in fit.forecast])


if __name__ == "__main__":
    main()
