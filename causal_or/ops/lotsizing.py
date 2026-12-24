"""Deterministic dynamic lot sizing: Wagner-Whitin, Silver-Meal and least-unit-cost."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class LotSizingResult:
    method: str
    orders: List[Tuple[int, float]]
    total_cost: float
    setup_cost: float
    holding_cost: float
    unit_cost: float = 0.0
    period_costs: List[Dict[str, float]] = field(default_factory=list)

    @property
    def n_orders(self) -> int:
        return len(self.orders)

    def summary(self) -> str:
        return (
            f"{self.method}: {len(self.orders)} orders, total cost {self.total_cost:.4f} "
            f"(setup {self.setup_cost:.2f}, holding {self.holding_cost:.2f}, unit {self.unit_cost:.2f}); "
            f"orders={[(t, round(q, 2)) for t, q in self.orders]}"
        )


def _validate(demands: Any, setup_cost: float, holding_cost: float, unit_cost: float) -> np.ndarray:
    d = np.asarray(demands, dtype=float).reshape(-1)
    if d.size == 0:
        raise ValueError("demands must not be empty")
    if np.any(~np.isfinite(d)) or np.any(d < 0):
        raise ValueError("demands must be finite and non-negative")
    if setup_cost < 0 or holding_cost < 0 or unit_cost < 0:
        raise ValueError("costs must be non-negative")
    return d


def _cost_of_lot(d: np.ndarray, j: int, t: int, setup: float, hold: float, unit: float) -> Tuple[float, float, float]:
    """Cost of one order at period ``j`` covering demand periods ``j..t``.

    Returns ``(total, holding, purchase)`` where holding is
    ``h * sum_{i=j..t} (i - j) d_i``.
    """
    qty = float(d[j:t + 1].sum())
    if qty <= 1e-15:
        return 0.0, 0.0, 0.0
    holding = float(hold * np.sum((np.arange(j, t + 1) - j) * d[j:t + 1]))
    purchase = float(unit * qty)
    return setup + holding + purchase, holding, purchase


def wagner_whitin(demands: Any, setup_cost: float, holding_cost: float, unit_cost: float = 0.0) -> LotSizingResult:
    """Exact uncapacitated lot sizing by the Wagner-Whitin dynamic programme.

    ``f[t]`` is the minimum cost to satisfy demand in periods ``0..t-1``. The last order
    placed at period ``j`` covers ``j..t-1`` with cost
    ``K + c sum d + h sum (i-j) d_i``, so

    ```
    f[t] = min_{0 <= j < t} f[j] + K + c sum_{i=j}^{t-1} d_i + h sum_{i=j}^{t-1} (i - j) d_i.
    ```

    The DP is exact for backlog-free demand with linear holding cost and no capacity.
    """
    d = _validate(demands, setup_cost, holding_cost, unit_cost)
    T = d.size
    f = np.full(T + 1, np.inf)
    f[0] = 0.0
    choice = np.zeros(T + 1, dtype=int)
    for t in range(1, T + 1):
        for j in range(t):
            cost, _, _ = _cost_of_lot(d, j, t - 1, setup_cost, holding_cost, unit_cost)
            cand = f[j] + cost
            if cand < f[t] - 1e-12:
                f[t] = cand
                choice[t] = j
    lots: List[Tuple[int, int]] = []
    t = T
    while t > 0:
        j = int(choice[t])
        lots.append((j, t - 1))
        t = j
    lots.reverse()
    orders: List[Tuple[int, float]] = []
    period_rows: List[Dict[str, float]] = []
    setup_total = holding_total = purchase_total = 0.0
    for j, t in lots:
        qty = float(d[j:t + 1].sum())
        total, holding, purchase = _cost_of_lot(d, j, t, setup_cost, holding_cost, unit_cost)
        setup_total += setup_cost
        holding_total += holding
        purchase_total += purchase
        if qty > 0:
            orders.append((int(j), qty))
        period_rows.append({"order_period": int(j), "cover_until": int(t), "quantity": qty,
                            "holding_cost": holding})
    return LotSizingResult("wagner_whitin", orders, float(f[T]), float(setup_total),
                           float(holding_total), float(purchase_total), period_rows)


def silver_meal(demands: Any, setup_cost: float, holding_cost: float, unit_cost: float = 0.0) -> LotSizingResult:
    """Silver-Meal heuristic: extend an order while the average cost per covered period falls."""
    d = _validate(demands, setup_cost, holding_cost, unit_cost)
    T = d.size
    orders: List[Tuple[int, float]] = []
    periods: List[Dict[str, float]] = []
    setup_total = holding_total = purchase_total = 0.0
    j = 0
    while j < T:
        best_t = j
        best_avg = _cost_of_lot(d, j, j, setup_cost, holding_cost, unit_cost)[0] / 1.0
        t = j + 1
        while t < T:
            cost = _cost_of_lot(d, j, t, setup_cost, holding_cost, unit_cost)[0]
            avg = cost / (t - j + 1)
            if avg <= best_avg + 1e-12:
                best_avg = avg
                best_t = t
                t += 1
            else:
                break
        qty = float(d[j:best_t + 1].sum())
        total, holding, purchase = _cost_of_lot(d, j, best_t, setup_cost, holding_cost, unit_cost)
        if qty > 0:
            setup_total += setup_cost
            holding_total += holding
            purchase_total += purchase
            orders.append((int(j), qty))
            periods.append({"order_period": int(j), "cover_until": int(best_t), "quantity": qty,
                            "holding_cost": holding})
        j = best_t + 1
    total_cost = setup_total + holding_total + purchase_total
    return LotSizingResult("silver_meal", orders, float(total_cost), float(setup_total),
                           float(holding_total), float(purchase_total), periods)


def least_unit_cost(demands: Any, setup_cost: float, holding_cost: float, unit_cost: float = 0.0) -> LotSizingResult:
    """Least-unit-cost heuristic: extend an order while cost per unit does not increase."""
    d = _validate(demands, setup_cost, holding_cost, unit_cost)
    T = d.size
    orders: List[Tuple[int, float]] = []
    periods: List[Dict[str, float]] = []
    setup_total = holding_total = purchase_total = 0.0
    j = 0
    while j < T:
        best_t = j
        while True:
            t = best_t + 1
            if t >= T:
                break
            qty_prev = float(d[j:t].sum())
            qty_next = float(d[j:t + 1].sum())
            if qty_prev <= 1e-12:
                best_t = t
                continue
            if qty_next <= 1e-12:
                break
            c_prev = _cost_of_lot(d, j, t - 1, setup_cost, holding_cost, unit_cost)[0] / qty_prev
            c_next = _cost_of_lot(d, j, t, setup_cost, holding_cost, unit_cost)[0] / qty_next
            if c_next <= c_prev + 1e-12:
                best_t = t
            else:
                break
        qty = float(d[j:best_t + 1].sum())
        total, holding, purchase = _cost_of_lot(d, j, best_t, setup_cost, holding_cost, unit_cost)
        if qty > 0:
            setup_total += setup_cost
            holding_total += holding
            purchase_total += purchase
            orders.append((int(j), qty))
            periods.append({"order_period": int(j), "cover_until": int(best_t), "quantity": qty,
                            "holding_cost": holding})
        j = best_t + 1
    total_cost = setup_total + holding_total + purchase_total
    return LotSizingResult("least_unit_cost", orders, float(total_cost), float(setup_total),
                           float(holding_total), float(purchase_total), periods)


def lot_for_lot(demands: Any, setup_cost: float, holding_cost: float, unit_cost: float = 0.0) -> LotSizingResult:
    """Lot-for-lot benchmark: order exactly the current period demand each period."""
    d = _validate(demands, setup_cost, holding_cost, unit_cost)
    orders = [(int(t), float(q)) for t, q in enumerate(d) if q > 0]
    setup_total = setup_cost * len(orders)
    holding_total = 0.0
    purchase_total = unit_cost * float(d.sum())
    total = setup_total + holding_total + purchase_total
    return LotSizingResult("lot_for_lot", orders, float(total), float(setup_total), 0.0, float(purchase_total))


def brute_force_lot_sizing(demands: Any, setup_cost: float, holding_cost: float, unit_cost: float = 0.0) -> LotSizingResult:
    """Enumerate all lot partitions (reference for small horizons, T <= 15).

    With non-negative holding cost any schedule can be shifted left so that each lot is
    a contiguous block ``[j, t]`` starting where the previous block ended, hence every
    candidate is a partition of ``0..T-1`` and there are ``2^(T-1)`` of them.
    """
    d = _validate(demands, setup_cost, holding_cost, unit_cost)
    T = d.size
    if T > 15:
        raise ValueError("brute force limited to 15 periods")
    best_cost = float("inf")
    best_lots: List[Tuple[int, int]] = []
    for mask in range(1 << max(T - 1, 0)):
        starts = [0] + [t for t in range(1, T) if (mask >> (t - 1)) & 1] + [T]
        lots = [(starts[k], starts[k + 1] - 1) for k in range(len(starts) - 1)]
        cost = sum(_cost_of_lot(d, j, t, setup_cost, holding_cost, unit_cost)[0] for j, t in lots)
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_lots = lots
    orders = [(int(j), float(d[j:t + 1].sum())) for j, t in best_lots]
    orders = [(j, q) for j, q in orders if q > 0]
    setup_total = setup_cost * len(orders)
    holding_total = float(sum(_cost_of_lot(d, j, t, setup_cost, holding_cost, unit_cost)[1] for j, t in best_lots))
    purchase_total = unit_cost * float(d.sum())
    return LotSizingResult("brute_force", orders, float(best_cost), float(setup_total),
                           holding_total, float(purchase_total))
