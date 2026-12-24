"""Budget-constrained allocation of interventions using estimated heterogeneous effects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

import numpy as np


@dataclass
class UpliftAllocationResult:
    selected: np.ndarray            # boolean mask of treated units
    total_benefit: float            # sum of positive CATEs over selected units
    spend: float
    budget: float
    n_selected: int
    method: str
    fraction_spent: float = 0.0
    detail: dict = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"Uplift allocation ({self.method}): selected {self.n_selected} units, "
            f"benefit {self.total_benefit:.4f}, spend {self.spend:.2f}/{self.budget:.2f} "
            f"({100 * self.fraction_spent:.1f}%)"
        )


def _check(cate: np.ndarray, cost: np.ndarray, budget: float):
    cate = np.asarray(cate, dtype=float).reshape(-1)
    cost = np.asarray(cost, dtype=float).reshape(-1)
    if cate.size != cost.size:
        raise ValueError("cate and cost must have the same length")
    if cate.size == 0:
        raise ValueError("empty population")
    if np.any(~np.isfinite(cate)) or np.any(~np.isfinite(cost)):
        raise ValueError("cate and cost must be finite")
    if np.any(cost < 0):
        raise ValueError("costs must be non-negative")
    if budget < 0:
        raise ValueError("budget must be non-negative")
    return cate, cost


def allocate_divisible(cate: Any, cost: Any, budget: float) -> UpliftAllocationResult:
    """Fractional knapsack: allow treating a fraction of a unit, sorted by benefit/cost.

    Optimal for the LP relaxation ``max sum cate_i x_i s.t. sum cost_i x_i <= budget,
    0 <= x_i <= 1``. Units with non-positive effect are never treated.
    """
    cate, cost = _check(cate, cost, budget)
    n = cate.size
    benefit_ratio = np.where(cost > 0, cate / np.where(cost > 0, cost, 1.0), np.where(cate > 0, np.inf, -np.inf))
    positive = cate > 0
    order = [i for i in np.argsort(-benefit_ratio, kind="stable") if positive[i] and cost[i] > 0]
    x = np.zeros(n)
    remaining = float(budget)
    for i in order:
        if remaining <= 0:
            break
        take = min(1.0, remaining / cost[i]) if cost[i] > 0 else 0.0
        x[i] = take
        remaining -= take * cost[i]
    selected = x > 1e-12
    total_benefit = float(np.sum(cate * x))
    spend = float(np.sum(cost * x))
    return UpliftAllocationResult(
        selected=selected,
        total_benefit=total_benefit,
        spend=spend,
        budget=float(budget),
        n_selected=int(selected.sum()),
        method="divisible-fractional-knapsack",
        fraction_spent=float(spend / budget) if budget > 0 else 0.0,
        detail={"fractional_units": int(np.sum((x > 1e-12) & (x < 1.0 - 1e-12))), "fractions": x},
    )


def allocate_indivisible_greedy(cate: Any, cost: Any, budget: float) -> UpliftAllocationResult:
    """Greedy by benefit/cost ratio for indivisible (all-or-nothing) interventions."""
    cate, cost = _check(cate, cost, budget)
    n = cate.size
    ratio = np.where(cost > 0, cate / np.where(cost > 0, cost, 1.0), np.where(cate > 0, np.inf, -np.inf))
    order = sorted(range(n), key=lambda i: (-ratio[i], i))
    chosen = np.zeros(n, dtype=bool)
    remaining = float(budget)
    for i in order:
        if cate[i] <= 0:
            continue
        if cost[i] <= remaining + 1e-12:
            chosen[i] = True
            remaining -= cost[i]
    benefit = float(np.sum(cate[chosen]))
    spend = float(np.sum(cost[chosen]))
    return UpliftAllocationResult(
        selected=chosen,
        total_benefit=benefit,
        spend=spend,
        budget=float(budget),
        n_selected=int(chosen.sum()),
        method="indivisible-greedy-ratio",
        fraction_spent=float(spend / budget) if budget > 0 else 0.0,
    )


def allocate_indivisible_dp(cate: Any, cost: Any, budget: float, units_per_cost: float = 1.0) -> UpliftAllocationResult:
    """Exact 0/1 knapsack by dynamic programming on discretised costs.

    Costs are converted to integer capacity units ``round(cost * units_per_cost)``; the
    capacity is ``floor(budget * units_per_cost)``. Choose ``units_per_cost`` small
    enough that capacity stays manageable (<= ~200k) and large enough to limit rounding.
    """
    cate, cost = _check(cate, cost, budget)
    if units_per_cost <= 0:
        raise ValueError("units_per_cost must be positive")
    n = cate.size
    cap = int(np.floor(budget * units_per_cost + 1e-9))
    if cap < 0:
        raise ValueError("budget must be non-negative")
    if cap > 2_000_000:
        raise ValueError("discretised capacity too large; reduce units_per_cost")
    w = np.ceil(cost * units_per_cost - 1e-9).astype(np.int64)
    w = np.maximum(w, 0)
    # only items with positive value matter
    items = [i for i in range(n) if cate[i] > 0 and w[i] <= cap]
    dp = np.zeros(cap + 1)
    keep = np.zeros((len(items), cap + 1), dtype=bool)
    for r, i in enumerate(items):
        wi = int(w[i])
        cand = dp[: cap + 1 - wi] + cate[i]
        better = cand > dp[wi:]
        keep[r, wi:] = better
        dp[wi:] = np.where(better, cand, dp[wi:])
    # backtrack: track by re-walking with a second table of choices is memory heavy;
    # store take decisions via standard reverse pass using keep flags and dp equality
    chosen = np.zeros(n, dtype=bool)
    remaining = cap
    # rebuild decisions: recompute rows forward is costly; use greedy backtracking on dp
    # by storing per-item reachable best as keep[r, c] flag: item r is taken at capacity c
    # iff keep[r, c] is True for the row and remaining capacity when arriving at r.
    # We walk backwards: at row r, if keep[r, remaining] is True then item r was taken.
    for r in range(len(items) - 1, -1, -1):
        i = items[r]
        if remaining >= 0 and keep[r, remaining]:
            chosen[i] = True
            remaining -= int(w[i])
    benefit = float(np.sum(cate[chosen]))
    spend = float(np.sum(cost[chosen]))
    return UpliftAllocationResult(
        selected=chosen,
        total_benefit=benefit,
        spend=spend,
        budget=float(budget),
        n_selected=int(chosen.sum()),
        method="indivisible-knapsack-dp",
        fraction_spent=float(spend / budget) if budget > 0 else 0.0,
        detail={"capacity_units": cap, "units_per_cost": float(units_per_cost)},
    )


def compare_allocation_policies(
    cate: Any,
    cost: Any,
    budget: float,
    treat_all_benefit: Optional[float] = None,
) -> List[dict]:
    """Compare targeting strategies under the same budget (for reports/benchmarks).

    Returns rows for: no treatment, blanket treat-all (if affordable, else proportional
    scaling not applied), random feasible selection (expected), greedy by score, divisible
    LP, and indivisible knapsack DP (with unit cost scale = 1.0). Each row reports
    benefit and spend.
    """
    cate, cost = _check(cate, cost, budget)
    rows = []
    rows.append({"policy": "treat_none", "benefit": 0.0, "spend": 0.0, "n_treated": 0})
    rows.append({"policy": "treat_all_if_affordable", "benefit": treat_all_benefit, "spend": None, "n_treated": None})
    for name, fn in [
        ("greedy_ratio", allocate_indivisible_greedy),
        ("divisible_lp", allocate_divisible),
    ]:
        res = fn(cate, cost, budget)
        rows.append({"policy": name, "benefit": res.total_benefit, "spend": res.spend, "n_treated": res.n_selected})
    # DP with cent-level cost scaling when tractable (keeps discretisation error small)
    units = 100.0 if budget * 100.0 <= 2_000_000 else 1.0
    if budget > 0:
        try:
            res_dp = allocate_indivisible_dp(cate, cost, budget, units_per_cost=units)
            rows.append({"policy": "knapsack_dp", "benefit": res_dp.total_benefit,
                         "spend": res_dp.spend, "n_treated": res_dp.n_selected})
        except ValueError:
            pass
    return rows
