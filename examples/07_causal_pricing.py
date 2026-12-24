#!/usr/bin/env python3
"""Example 07: causal pricing - OLS versus IV demand estimation.

Run: python examples/07_causal_pricing.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_or.datasets import load
from causal_or.prescriptive import LinearDemandModel


def main() -> None:
    ds = load("pricing_iv", n=6000, seed=0)
    f = ds.frame
    controls = f[["season", "income"]].to_numpy()
    print(f"true slope {ds.truth['price_coef']}, true optimal price {ds.truth['optimal_price']:.2f} (marginal cost 10)")

    models = {
        "OLS, no controls": LinearDemandModel().fit(f["price"], f["demand"]),
        "OLS, with controls": LinearDemandModel().fit(f["price"], f["demand"], controls=controls),
        "IV, with controls": LinearDemandModel().fit(f["price"], f["demand"], controls=controls, instrument=f["cost_shock"]),
    }
    for name, model in models.items():
        est = model.estimate()
        res = model.optimal_price(marginal_cost=10.0)
        lo, hi = res.ci
        print(f"\n{name}: slope {est.slope:.3f} (SE {est.se_slope:.3f}), first-stage F {est.detail.get('first_stage_F', float('nan'))}")
        print(f"  p* = {res.price:.2f}, 95% CI [{lo:.2f}, {hi:.2f}], q* = {res.quantity:.1f}, profit = {res.profit:.1f}")

    best = models["IV, with controls"]
    res = best.optimal_price(10.0)
    print("\nAt the IV optimum: elasticity =", round(best.estimate().elasticity(res.price), 3))
    print("Profit ratio vs true optimum (IV):", round(res.profit / ((ds.truth["optimal_price"] - 10.0) * (120 - 1.8 * ds.truth["optimal_price"])), 4))


if __name__ == "__main__":
    main()
