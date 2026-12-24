"""Maintenance portfolio selection and multi-period scheduling from causal uplift estimates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .allocation import UpliftAllocationResult, allocate_indivisible_dp, allocate_indivisible_greedy


@dataclass
class MaintenanceSchedule:
    """Multi-period maintenance plan produced from estimated uplift and costs."""

    periods: List[List[int]]
    unscheduled: List[int]
    total_benefit: float
    spend: float
    budget: float
    per_period_spend: List[float]
    budget_per_period: float
    method: str
    detail: Dict[str, Any] = field(default_factory=dict)

    def flat_assignments(self) -> List[Tuple[int, int]]:
        return [(i, t) for t, items in enumerate(self.periods) for i in items]

    def summary(self) -> str:
        loads = ", ".join(f"P{t}: {len(items)} ({spend:.0f})" for t, (items, spend) in
                          enumerate(zip(self.periods, self.per_period_spend)))
        return (
            f"MaintenanceSchedule ({self.method}): benefit {self.total_benefit:.2f}, "
            f"spend {self.spend:.1f}/{self.budget:.1f}; {loads}"
        )


def _choose_units(total_budget: float, max_capacity: int = 200_000) -> float:
    """Pick the largest integer-cost scaling that keeps the DP table within budget."""
    if total_budget <= 0:
        return 1.0
    return float(min(1.0, max_capacity / max(total_budget, 1.0))) or 1.0


def select_maintenance_portfolio(
    benefit: Sequence[float],
    cost: Sequence[float],
    budget: float,
    units_per_cost: Optional[float] = None,
) -> UpliftAllocationResult:
    """Select machines maximising total avoided-risk benefit under a budget.

    Uses exact 0/1 knapsack DP on discretised costs when tractable; otherwise falls back
    to the greedy benefit/cost heuristic. Only machines with positive estimated benefit
    are eligible.
    """
    b = np.asarray(benefit, dtype=float).reshape(-1)
    c = np.asarray(cost, dtype=float).reshape(-1)
    if b.size != c.size or b.size == 0:
        raise ValueError("benefit and cost must be non-empty and of equal length")
    if budget < 0:
        raise ValueError("budget must be non-negative")
    unit = _choose_units(budget) if units_per_cost is None else float(units_per_cost)
    try:
        return allocate_indivisible_dp(b, c, budget, units_per_cost=unit)
    except ValueError:
        return allocate_indivisible_greedy(b, c, budget)


def schedule_maintenance(
    benefit: Sequence[float],
    cost: Sequence[float],
    n_periods: int,
    budget_per_period: float,
    max_per_period: Optional[int] = None,
    units_per_cost: Optional[float] = None,
) -> MaintenanceSchedule:
    """Plan preventive maintenance across ``n_periods`` periods.

    Two stages: (1) choose the portfolio with exact knapsack over the total budget
    ``n_periods * budget_per_period``; (2) assign selected machines to periods by
    descending benefit using best-fit (smallest resulting load) subject to the per-period
    budget and optional headcount cap. Machines that cannot be placed are reported in
    ``unscheduled``.
    """
    if n_periods < 1:
        raise ValueError("n_periods must be >= 1")
    if budget_per_period < 0:
        raise ValueError("budget_per_period must be non-negative")
    if max_per_period is not None and max_per_period < 0:
        raise ValueError("max_per_period must be >= 0")
    b = np.asarray(benefit, dtype=float).reshape(-1)
    c = np.asarray(cost, dtype=float).reshape(-1)
    if b.size != c.size or b.size == 0:
        raise ValueError("benefit and cost must be non-empty and of equal length")
    if np.any(c < 0):
        raise ValueError("costs must be non-negative")
    total_budget = float(n_periods * budget_per_period)
    portfolio = select_maintenance_portfolio(b, c, total_budget, units_per_cost=units_per_cost)
    selected = [int(i) for i in np.flatnonzero(portfolio.selected)]
    # assign: highest benefit first into the cheapest feasible period (best-fit)
    selected.sort(key=lambda i: (-b[i], i))
    periods: List[List[int]] = [[] for _ in range(n_periods)]
    loads = [0.0] * n_periods
    unscheduled: List[int] = []
    for i in selected:
        best_t = None
        for t in range(n_periods):
            if loads[t] + c[i] <= budget_per_period + 1e-9:
                if max_per_period is not None and len(periods[t]) >= max_per_period:
                    continue
                if best_t is None or loads[t] < loads[best_t] - 1e-12:
                    best_t = t
        if best_t is None:
            unscheduled.append(i)
        else:
            periods[best_t].append(i)
            loads[best_t] += float(c[i])
    scheduled = [i for items in periods for i in items]
    total_benefit = float(np.sum(b[scheduled])) if scheduled else 0.0
    spend = float(sum(loads))
    method = portfolio.method
    return MaintenanceSchedule(
        periods=periods,
        unscheduled=unscheduled,
        total_benefit=total_benefit,
        spend=spend,
        budget=total_budget,
        per_period_spend=[float(x) for x in loads],
        budget_per_period=float(budget_per_period),
        method=method,
        detail={"portfolio_benefit": portfolio.total_benefit, "n_selected": int(len(selected)),
                "packing_loss": float(portfolio.total_benefit - total_benefit)},
    )


def compare_targeting_vs_blanket(
    benefit: Sequence[float],
    cost: Sequence[float],
    n_periods: int,
    budget_per_period: float,
    n_random_draws: int = 200,
    seed: int = 0,
) -> Dict[str, float]:
    """Compare causal targeting with blanket / random allocation under the same budget.

    The blanket policy treats machines in index order until budget runs out (as a
    scheduler with no prioritisation would); the random baseline draws random orderings
    and reports the expected benefit. The causal policy uses :func:`schedule_maintenance`.
    """
    b = np.asarray(benefit, dtype=float).reshape(-1)
    c = np.asarray(cost, dtype=float).reshape(-1)
    if b.size != c.size or b.size == 0:
        raise ValueError("benefit and cost must be non-empty and of equal length")
    total_budget = n_periods * budget_per_period

    def feasible_benefit(order: Sequence[int]) -> float:
        remaining = total_budget
        val = 0.0
        for i in order:
            if c[i] <= remaining + 1e-12:
                val += b[i]
                remaining -= c[i]
        return float(val)

    targeted = schedule_maintenance(b, c, n_periods, budget_per_period).total_benefit
    blanket = feasible_benefit(list(range(b.size)))
    rng = np.random.default_rng(seed)
    random_vals = [feasible_benefit(rng.permutation(b.size)) for _ in range(n_random_draws)]
    return {
        "targeted_benefit": float(targeted),
        "blanket_benefit": float(blanket),
        "random_expected_benefit": float(np.mean(random_vals)),
        "random_p05_benefit": float(np.quantile(random_vals, 0.05)),
        "targeted_vs_random_lift": float(targeted / max(np.mean(random_vals), 1e-9) - 1.0),
    }
