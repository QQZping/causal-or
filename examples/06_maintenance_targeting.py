#!/usr/bin/env python3
"""Example 06: causal targeting beats blanket maintenance allocation.

Run: python examples/06_maintenance_targeting.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from causal_or.causal import XLearner, qini_coefficient
from causal_or.datasets import load
from causal_or.prescriptive import compare_targeting_vs_blanket, schedule_maintenance


def main() -> None:
    ds = load("maintenance_uplift", n=5000, seed=0)
    X, T, y = ds.as_arrays()
    cate_true = ds.truth["cate"]

    cate_hat = XLearner().fit(X, T, y).predict_cate(X)
    pehe = float(np.sqrt(np.mean((cate_hat - cate_true) ** 2)))
    print(f"X-learner: PEHE {pehe:.3f}, Qini coefficient {qini_coefficient(cate_hat, T, y):.1f}")

    rng = np.random.default_rng(0)
    cost = rng.integers(3, 13, size=len(T)).astype(float)
    n_periods, budget = 6, 60.0

    for name, cate in (("estimated CATE", cate_hat), ("oracle CATE", cate_true)):
        sched = schedule_maintenance(cate, cost, n_periods, budget)
        print(f"\n{name}: {sched.summary()}")
        for t, (items, spend) in enumerate(zip(sched.periods, sched.per_period_spend)):
            print(f"  period {t}: {len(items):2d} machines, {spend:5.1f} hours")

    cmp = compare_targeting_vs_blanket(cate_hat, cost, n_periods, budget, n_random_draws=200, seed=0)
    print("\ntargeted benefit      :", round(cmp["targeted_benefit"], 1))
    print("blanket benefit       :", round(cmp["blanket_benefit"], 1))
    print("random expected benefit:", round(cmp["random_expected_benefit"], 1))
    print(f"targeted lift vs random: {100 * cmp['targeted_vs_random_lift']:.1f}%")


if __name__ == "__main__":
    main()
