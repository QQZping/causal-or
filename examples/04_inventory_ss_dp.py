#!/usr/bin/env python3
"""Example 04: newsvendor, (s, S) dynamic programming and simulation validation.

Run: python examples/04_inventory_ss_dp.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from causal_or.ops import (
    SsPolicySolver,
    eoq,
    newsvendor_normal,
    simulate_inventory_ss,
)


def main() -> None:
    print("EOQ:", round(eoq(demand=10000, order_cost=50, holding_cost=2.0), 2))
    nv = newsvendor_normal(mu=100, sigma=20, cu=8.0, co=3.0)
    print(f"Newsvendor: critical fractile {nv.in_stock_probability:.4f}, Q* = {nv.quantity:.2f}, expected cost {nv.expected_cost:.2f}")

    demand_values = [0, 1, 2, 3, 4]
    demand_probs = [0.1, 0.25, 0.3, 0.2, 0.15]
    solver = SsPolicySolver(holding_cost=1.0, stockout_cost=6.0, fixed_order_cost=12.0, unit_cost=2.0,
                            demand_values=demand_values, demand_probs=demand_probs, horizon=6, x_max=14)
    pol = solver.solve()
    print(f"\n(s, S) DP: s = {pol.s}, S = {pol.S}, expected 6-period cost = {pol.expected_cost:.3f}")
    print("order_up_to table:", pol.order_up_to.tolist())
    best_fixed = min(solver.evaluate(s, S) for s in range(-1, 9) for S in range(s + 1, 12))
    print(f"best stationary policy cost over 6 periods: {best_fixed:.3f} (DP can be time-varying)")

    long_solver = SsPolicySolver(holding_cost=1.0, stockout_cost=6.0, fixed_order_cost=12.0, unit_cost=2.0,
                                 demand_values=demand_values, demand_probs=demand_probs, horizon=150, x_max=14)
    stationary_avg = long_solver.evaluate(pol.s, pol.S) / 150.0

    def sampler(rng: np.random.Generator) -> int:
        return int(rng.choice(demand_values, p=demand_probs))

    sim = simulate_inventory_ss(pol.s, pol.S, sampler, n_periods=12000, seed=0)
    print(f"\nSimulation of (s, S) = ({pol.s}, {pol.S}):")
    print(f"  long-run DP average cost / period : {stationary_avg:.3f}")
    print(f"  simulated average cost / period   : {sim['mean_cost_per_period']:.3f} "
          f"(rel. error {100 * abs(sim['mean_cost_per_period'] - stationary_avg) / stationary_avg:.1f}%)")
    print(f"  fill rate {sim['fill_rate']:.3f}, cycle service level {sim['cycle_service_level']:.3f}, "
          f"mean on-hand {sim['mean_on_hand']:.2f}, orders {sim['n_orders']}")


if __name__ == "__main__":
    main()
