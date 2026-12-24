#!/usr/bin/env python3
"""Example 08: refutation battery and sensitivity analysis for a headline estimate.

Run: python examples/08_refutation_battery.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from causal_or.causal import (
    AIPWEstimator,
    e_value_standardized,
    run_refutations,
    summarize_refutations,
)
from causal_or.datasets import load


def main() -> None:
    ds = load("factory_energy", n=2500, seed=0)
    X, T, y = ds.as_arrays()
    est = AIPWEstimator(estimand="ATE", n_folds=5).fit(X, T, y).estimate()
    print(est.summary())
    print(f"truth ATE = {ds.truth['ate']:.3f}, naive difference = {ds.truth['naive_diff']:.3f}")

    print("\nRefutation battery:")
    results = run_refutations(lambda: AIPWEstimator(estimand="ATE"), X, T, y, n_perm=20, n_rep=8, seed=0)
    print(summarize_refutations(results))

    print("\nSensitivity to unmeasured confounding:")
    d = est.estimate / float(np.std(y))
    se_d = est.se / float(np.std(y))
    ev = e_value_standardized(d, se=se_d)
    print(f"  standardised effect d = {d:.3f} (SE {se_d:.3f})")
    print(f"  E-value (point) = {ev['e_point']:.2f}; E-value (CI limit) = {ev.get('e_ci', float('nan')):.2f}")
    print("  Interpretation: an unmeasured confounder would need risk-ratio associations of at least")
    print(f"  {ev['e_point']:.2f} with both treatment and outcome (beyond the covariates) to explain the effect away.")


if __name__ == "__main__":
    main()
