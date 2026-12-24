#!/usr/bin/env python3
"""Example 02: four quasi-experimental designs on synthetic industrial data.

Run: python examples/02_quasi_experiments.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from causal_or.causal import LocalLinearRDD, SyntheticControl, TwoWayFixedEffects, IV2SLS, density_balance_test
from causal_or.datasets import load, sc_panel_matrix


def main() -> None:
    # --- Difference-in-differences ------------------------------------------
    ds = load("line_yield_did", n_units=60, n_periods=10, first_treat=5, effect=2.4, seed=0)
    f = ds.frame
    did = TwoWayFixedEffects().fit(f["yield"], f["unit"], f["period"], f["did"]).estimate()
    print(f"TWFE DiD   : {did.estimate:.3f} (SE {did.se:.3f}) | truth {ds.truth['att']:.3f}")

    # --- Instrumental variables ---------------------------------------------
    ds = load("pricing_iv", n=6000, seed=0)
    f = ds.frame
    controls = f[["season", "income"]].to_numpy()
    iv = IV2SLS().fit(controls, f["price"], f["demand"], f["cost_shock"]).estimate()
    print(f"2SLS slope : {iv.estimate:.3f} (first-stage F {iv.detail['first_stage_F']:.1f}) | truth {ds.truth['price_coef']:.3f}")

    # --- Regression discontinuity --------------------------------------------
    ds = load("threshold_rdd", n=4000, seed=0)
    f = ds.frame
    x, y = f["efficiency_score"].to_numpy(), f["savings_pct"].to_numpy()
    rd = LocalLinearRDD(cutoff=65.0, bandwidth=8.0).fit(x, y).estimate()
    dens = density_balance_test(x, cutoff=65.0, bandwidth=5.0)
    print(f"RD jump    : {rd.estimate:.3f} (SE {rd.se:.3f}) | truth {ds.truth['tau']:.3f} | density p {dens['p_value']:.3f}")

    # --- Synthetic control ---------------------------------------------------
    ds = load("synthetic_control_panel", n_donors=20, n_pre=15, n_post=8, effect=3.0, seed=0)
    Y, donors = sc_panel_matrix(ds)
    sc = SyntheticControl(n_pre=15, placebo=True).fit(Y, donor_names=donors).estimate()
    print(f"Synth ctrl : ATT {sc.att:.3f} | pre RMSPE {sc.pre_rmspe:.3f} | placebo p {sc.placebo_p:.3f} | truth {ds.truth['att']:.3f}")
    top = np.argsort(-sc.weights)[:2]
    print("  top donor weights:", {donors[i]: round(float(sc.weights[i]), 3) for i in top})


if __name__ == "__main__":
    main()
