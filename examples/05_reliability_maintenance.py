#!/usr/bin/env python3
"""Example 05: reliability from censored fleet data and preventive maintenance intervals.

Run: python examples/05_reliability_maintenance.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_or.datasets import load
from causal_or.ops import maintenance_plan_summary, residual_life, weibull_fit


def main() -> None:
    ds = load("machine_failures", n_machines=400, seed=0)
    f = ds.frame
    fit = weibull_fit(f["time"].to_numpy(), censored=(f["failed"] == 0).to_numpy())
    print("truth:", {k: round(v, 3) for k, v in ds.truth.items() if isinstance(v, float)})
    print(fit.summary())
    print(f"median life {fit.quantile(0.5):.1f} | B10 life {fit.quantile(0.1):.1f} | residual life at 150: {residual_life(150.0, fit):.1f}")

    plan = maintenance_plan_summary(fit, cost_corrective=400.0, cost_preventive=100.0)
    age = plan["age_replacement"]
    block = plan["block_replacement"]
    print(f"\nage replacement : T* = {age['interval']:.1f}, cost rate {age['cost_rate']:.4f} "
          f"(no-PM rate {age['no_pm_cost_rate']:.4f}, savings {age['savings']:.4f})")
    print(f"block replacement: T* = {block['interval']:.1f}, cost rate {block['cost_rate']:.4f}")
    print("\nWhy finite? We estimated beta =", round(fit.beta, 2), "> 1 (wear-out). With beta <= 1 the solver reports inf (never replace preventively).")


if __name__ == "__main__":
    main()
