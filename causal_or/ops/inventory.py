"""Inventory models: EOQ/EPQ, newsvendor and finite-horizon (s, S) policy optimisation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# Deterministic lot sizing
# ---------------------------------------------------------------------------
def eoq(demand: float, order_cost: float, holding_cost: float) -> float:
    """Economic order quantity ``sqrt(2 K D / h)``."""
    if demand <= 0 or order_cost <= 0 or holding_cost <= 0:
        raise ValueError("demand, order_cost and holding_cost must be positive")
    return math.sqrt(2.0 * order_cost * demand / holding_cost)


def eoq_with_backorders(demand: float, order_cost: float, holding_cost: float, backorder_cost: float) -> Tuple[float, float]:
    """EOQ with planned backorders. Returns ``(Q*, B*)`` where ``B*`` is the maximum shortage."""
    for name, val in (("demand", demand), ("order_cost", order_cost), ("holding_cost", holding_cost), ("backorder_cost", backorder_cost)):
        if val <= 0:
            raise ValueError(f"{name} must be positive")
    q = math.sqrt(2.0 * order_cost * demand * (holding_cost + backorder_cost) / (holding_cost * backorder_cost))
    b = q * holding_cost / (holding_cost + backorder_cost)
    return q, b


def eoq_total_cost(demand: float, order_cost: float, holding_cost: float, q: float) -> float:
    """Annual ordering + holding cost for a lot size ``q``."""
    if q <= 0:
        raise ValueError("q must be positive")
    return order_cost * demand / q + holding_cost * q / 2.0


def epq(demand: float, order_cost: float, holding_cost: float, production_rate: float) -> float:
    """Economic production quantity with finite production rate ``p > d``."""
    if production_rate <= demand:
        raise ValueError("production_rate must exceed demand")
    return math.sqrt(2.0 * order_cost * demand / (holding_cost * (1.0 - demand / production_rate)))


# ---------------------------------------------------------------------------
# Newsvendor
# ---------------------------------------------------------------------------
def newsvendor_critical_fraction(cu: float, co: float) -> float:
    """Optimal in-stock probability ``cu / (cu + co)``."""
    if cu <= 0 or co <= 0:
        raise ValueError("underage and overage costs must be positive")
    return cu / (cu + co)


@dataclass
class NewsvendorResult:
    quantity: float
    expected_cost: float
    expected_profit: Optional[float]
    in_stock_probability: float


def newsvendor_cost(q: float, demand: Sequence[float], cu: float, co: float) -> float:
    """Empirical expected underage + overage cost of ordering ``q``."""
    d = np.asarray(demand, dtype=float).reshape(-1)
    if d.size == 0:
        raise ValueError("demand sample is empty")
    return float(np.mean(cu * np.maximum(d - q, 0.0) + co * np.maximum(q - d, 0.0)))


def newsvendor_normal(mu: float, sigma: float, cu: float, co: float) -> NewsvendorResult:
    """Newsvendor with normally distributed demand."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    cf = newsvendor_critical_fraction(cu, co)
    z = float(stats.norm.ppf(cf))
    q = mu + sigma * z
    # expected shortage E[(D-q)+] = sigma * (phi(z) - z * (1 - Phi(z)))
    loss = sigma * (stats.norm.pdf(z) - z * stats.norm.sf(z))
    excess = q - mu + loss
    cost = cu * loss + co * excess
    revenue_placeholder = None
    return NewsvendorResult(q, float(cost), revenue_placeholder, cf)


def newsvendor_empirical(demand: Sequence[float], cu: float, co: float) -> NewsvendorResult:
    """Newsvendor solution for an empirical demand sample (SAA / critical quantile)."""
    d = np.sort(np.asarray(demand, dtype=float).reshape(-1))
    if d.size == 0:
        raise ValueError("demand sample is empty")
    cf = newsvendor_critical_fraction(cu, co)
    # smallest observed demand with empirical CDF >= critical fraction
    idx = int(math.ceil(cf * d.size)) - 1
    idx = min(max(idx, 0), d.size - 1)
    q = float(d[idx])
    cost = newsvendor_cost(q, d, cu, co)
    pstock = float(np.mean(d <= q))
    return NewsvendorResult(q, cost, None, pstock)


def newsvendor_optimal_empirical(demand: Sequence[float], cu: float, co: float) -> NewsvendorResult:
    """Exhaustive search over candidate order quantities (SAA optimum)."""
    d = np.asarray(demand, dtype=float).reshape(-1)
    if d.size == 0:
        raise ValueError("demand sample is empty")
    candidates = np.unique(d)
    costs = [newsvendor_cost(q, d, cu, co) for q in candidates]
    j = int(np.argmin(costs))
    q = float(candidates[j])
    return NewsvendorResult(q, float(costs[j]), None, float(np.mean(d <= q)))


# ---------------------------------------------------------------------------
# Service levels
# ---------------------------------------------------------------------------
def safety_stock(service_level: float, sigma_demand: float, lead_time: float) -> float:
    """Safety stock ``z * sigma * sqrt(L)`` for a cycle service level."""
    if not (0.0 < service_level < 1.0):
        raise ValueError("service_level must lie in (0, 1)")
    if sigma_demand < 0 or lead_time < 0:
        raise ValueError("sigma_demand and lead_time must be non-negative")
    return float(stats.norm.ppf(service_level) * sigma_demand * math.sqrt(lead_time))


def reorder_point(mean_demand: float, lead_time: float, ss: float) -> float:
    """Reorder point = expected lead-time demand + safety stock."""
    if mean_demand < 0 or lead_time < 0 or ss < 0:
        raise ValueError("inputs must be non-negative")
    return float(mean_demand * lead_time + ss)


# ---------------------------------------------------------------------------
# Finite-horizon (s, S) policy by backward induction
# ---------------------------------------------------------------------------
@dataclass
class SsPolicy:
    s: int
    S: int
    order_up_to: np.ndarray  # indexed by starting inventory 0..x_max
    value: np.ndarray        # cost-to-go at the start of a period
    expected_cost: float
    history: List[np.ndarray] = field(default_factory=list)


class SsPolicySolver:
    """Finite-horizon lost-sales inventory problem solved by backward induction.

    State is on-hand inventory ``x in {0, ..., x_max}``. Each period the planner may
    raise inventory to any ``y > x`` at cost ``K + c (y - x)`` (fixed + linear), then
    demand ``D`` is realised: leftover units incur holding cost ``h``, unmet demand
    incurs penalty ``p`` (lost sales), and the next state is ``max(y - D, 0)``.
    The optimal policy has an (s, S) structure; both the policy table and the
    ``(s, S)`` pair are returned.
    """

    def __init__(
        self,
        holding_cost: float,
        stockout_cost: float,
        fixed_order_cost: float,
        unit_cost: float,
        demand_values: Sequence[float],
        demand_probs: Sequence[float],
        horizon: int,
        x_max: int = 40,
    ):
        if holding_cost < 0 or stockout_cost < 0 or fixed_order_cost < 0 or unit_cost < 0:
            raise ValueError("costs must be non-negative")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        vals = np.asarray(demand_values, dtype=int).reshape(-1)
        probs = np.asarray(demand_probs, dtype=float).reshape(-1)
        if vals.size != probs.size or vals.size == 0:
            raise ValueError("demand_values and demand_probs must align")
        if np.any(vals < 0):
            raise ValueError("demand values must be non-negative integers")
        if np.any(probs < 0) or abs(probs.sum() - 1.0) > 1e-6:
            raise ValueError("demand_probs must be a probability distribution")
        if x_max < vals.max():
            raise ValueError("x_max must be at least the maximum demand")
        self.h = float(holding_cost)
        self.p = float(stockout_cost)
        self.K = float(fixed_order_cost)
        self.c = float(unit_cost)
        self.demand_values = vals
        self.demand_probs = probs / probs.sum()
        self.horizon = int(horizon)
        self.x_max = int(x_max)

    def _expected_stage(self, y: int, V_next: np.ndarray) -> float:
        """E_D[ h (y-D)+ + p (D-y)+ + V_next((y-D)+) ] for post-order inventory y."""
        total = 0.0
        for d, pr in zip(self.demand_values, self.demand_probs):
            left = max(y - int(d), 0)
            shortage = max(int(d) - y, 0)
            total += pr * (self.h * left + self.p * shortage + V_next[left])
        return float(total)

    def solve(self) -> SsPolicy:
        n = self.x_max + 1
        V_next = np.zeros(n)
        history = []
        order_up_to = np.arange(n)
        for _ in range(self.horizon):
            G = np.array([self._expected_stage(y, V_next) for y in range(n)])
            # ordering cost from x to y>x: K + c(y-x) + G(y)
            # suffix minimum of H(y) = c*y + G(y)
            H = self.c * np.arange(n) + G
            suffix_arg = np.zeros(n, dtype=int)
            suffix_val = np.zeros(n)
            best_idx = n - 1
            best_val = H[n - 1]
            for y in range(n - 1, -1, -1):
                if H[y] <= best_val + 1e-12:
                    best_val = H[y]
                    best_idx = y
                suffix_arg[y] = best_idx
                suffix_val[y] = best_val
            V_cur = np.empty(n)
            policy_cur = np.arange(n)
            for x in range(n):
                no_order = G[x]
                if x + 1 < n:
                    order = self.K - self.c * x + suffix_val[x + 1]
                    if order < no_order - 1e-12:
                        V_cur[x] = order
                        policy_cur[x] = suffix_arg[x + 1]
                        continue
                V_cur[x] = no_order
                policy_cur[x] = x
            V_next = V_cur
            order_up_to = policy_cur
            history.append(V_cur.copy())
        order_idx = np.flatnonzero(order_up_to > np.arange(n))
        s = int(order_idx.max()) if order_idx.size else -1
        # S is the common order-up-to level among ordering states
        S = int(order_up_to[0]) if order_idx.size else 0
        self._G_last = None
        return SsPolicy(
            s=s,
            S=S,
            order_up_to=order_up_to,
            value=V_next,
            expected_cost=float(V_next[0]),
            history=history,
        )

    def evaluate(self, s: int, S: int) -> float:
        """Expected finite-horizon cost of a fixed (s, S) policy starting from 0 inventory."""
        if not (-1 <= s < S <= self.x_max):
            raise ValueError("require -1 <= s < S <= x_max")
        n = self.x_max + 1
        V_next = np.zeros(n)
        for _ in range(self.horizon):
            G = np.array([self._expected_stage(y, V_next) for y in range(n)])
            V_cur = np.empty(n)
            for x in range(n):
                if x <= s:
                    V_cur[x] = self.K + self.c * (S - x) + G[S]
                else:
                    V_cur[x] = G[x]
            V_next = V_cur
        return float(V_next[0])
