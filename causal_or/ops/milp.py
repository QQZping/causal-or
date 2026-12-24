"""Mixed-integer linear programming: branch-and-bound on top of the simplex solver.

Only ``<=`` constraints are accepted; equalities can be written as a pair of inequalities.
Variables are bounded below by 0 and may be declared binary or general integer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .lp import solve_lp


@dataclass
class MILPResult:
    status: str  # optimal, infeasible, node_limit
    x: Optional[np.ndarray]
    objective: Optional[float]
    nodes: int
    lp_bound: Optional[float]
    gap: Optional[float]
    message: str = ""


def _prepare_bounds(n: int, bounds: Optional[Sequence[Tuple[float, float]]]):
    lo = np.zeros(n)
    hi = np.full(n, np.inf)
    if bounds is not None:
        if len(bounds) != n:
            raise ValueError("bounds length must equal number of variables")
        for j, (a, b) in enumerate(bounds):
            if a is None:
                a = 0.0
            if b is None:
                b = np.inf
            if a > b:
                raise ValueError(f"invalid bounds for variable {j}: ({a}, {b})")
            lo[j] = float(a)
            hi[j] = float(b)
    return lo, hi


def branch_and_bound(
    c: Sequence[float],
    A_ub,
    b_ub,
    integrality: Sequence[int],
    maximize: bool = True,
    bounds: Optional[Sequence[Tuple[float, float]]] = None,
    tol: float = 1e-7,
    int_tol: float = 1e-5,
    max_nodes: int = 20000,
) -> MILPResult:
    """Solve a MILP by depth-first branch-and-bound with best-bound pruning.

    Parameters
    ----------
    c : objective coefficients
    A_ub, b_ub : inequality constraints ``A_ub x <= b_ub``
    integrality : sequence of 0/1 (0 continuous, 1 integer). Integer variables with
        bounds ``(0, 1)`` are binary.
    maximize : maximise (default) or minimise
    bounds : optional list of ``(lo, hi)`` per variable (lower bound defaults to 0)
    max_nodes : node budget; exceeding it returns ``status="node_limit"``
    """
    c = np.asarray(c, dtype=float).reshape(-1)
    n = c.size
    if n == 0:
        raise ValueError("empty objective")
    A = np.zeros((0, n)) if A_ub is None else np.asarray(A_ub, dtype=float)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    b = np.zeros(0) if b_ub is None else np.asarray(b_ub, dtype=float).reshape(-1)
    if A.shape[0] != b.size or (A.shape[0] and A.shape[1] != n):
        raise ValueError("A_ub / b_ub shape mismatch")
    integ = np.asarray(integrality, dtype=int).reshape(-1)
    if integ.size != n:
        raise ValueError("integrality length mismatch")
    lo, hi = _prepare_bounds(n, bounds)
    if np.any((integ == 1) & ~np.isfinite(hi)):
        raise ValueError("integer variables need finite upper bounds")

    # shift to y = x - lo >= 0 and append upper-bound rows y <= hi - lo
    shift_rhs = b - A @ lo
    upper_rows = []
    for j in range(n):
        if np.isfinite(hi[j]):
            row = np.zeros(n)
            row[j] = 1.0
            upper_rows.append(row)
    if upper_rows:
        A_all = np.vstack([A, np.array(upper_rows)]) if A.shape[0] else np.array(upper_rows)
        b_all = np.concatenate([shift_rhs, np.array([hi[j] - lo[j] for j in range(n) if np.isfinite(hi[j])])])
    else:
        A_all, b_all = A, shift_rhs
    c_eff = c.copy()

    best_obj = -np.inf if maximize else np.inf
    best_x: Optional[np.ndarray] = None
    nodes = 0
    root_bound = None
    exhausted = True

    def better(a: float, b_: float) -> bool:
        return a > b_ + tol if maximize else a < b_ - tol

    # stack entries: (extra_rows, extra_rhs) added to the LP relaxation
    stack: List[Tuple[np.ndarray, np.ndarray]] = [(np.zeros((0, n)), np.zeros(0))]
    while stack:
        rows, rows_b = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            exhausted = False
            break
        if rows.shape[0]:
            A_node = np.vstack([A_all, rows])
            b_node = np.concatenate([b_all, rows_b])
        else:
            A_node, b_node = A_all, b_all
        # depth-first with pruning: solve the relaxation
        res = solve_lp(c_eff, A_node, b_node, maximize=maximize)
        if res.status != "optimal":
            continue
        if root_bound is None:
            root_bound = res.objective
        bound = res.objective
        if best_x is not None and not better(bound, best_obj):
            continue
        x = res.x + lo
        frac_idx = [j for j in range(n) if integ[j] == 1 and abs(x[j] - round(x[j])) > int_tol]
        if not frac_idx:
            x_int = x.copy()
            for j in range(n):
                if integ[j] == 1:
                    x_int[j] = round(x_int[j])
            obj = float(c_eff @ x_int)
            if best_x is None or better(obj, best_obj):
                best_obj = obj
                best_x = x_int
            continue
        # branch on the most fractional variable
        j = max(frac_idx, key=lambda j: abs(x[j] - round(x[j])))
        v = x[j]
        lo_branch = np.floor(v)
        hi_branch = np.ceil(v)
        # push x_j >= ceil first or x_j <= floor; both expressed in y = x - lo coordinates
        row_le = np.zeros(n)
        row_le[j] = 1.0
        stack.append((np.vstack([rows, row_le]), np.concatenate([rows_b, [lo_branch - lo[j]]])))
        row_ge = np.zeros(n)
        row_ge[j] = -1.0
        stack.append((np.vstack([rows, row_ge]), np.concatenate([rows_b, [-(hi_branch - lo[j])]])))

    if best_x is None:
        status = "infeasible" if exhausted else "node_limit"
        return MILPResult(status, None, None, nodes, root_bound, None, "no feasible integer solution found")
    gap = None
    if root_bound is not None and np.isfinite(root_bound) and best_obj != 0:
        gap = abs(root_bound - best_obj) / max(abs(best_obj), 1e-9)
    return MILPResult("optimal" if exhausted else "node_limit", best_x, float(best_obj), nodes, root_bound, gap)


# ---------------------------------------------------------------------------
# Classic combinatorial models
# ---------------------------------------------------------------------------
def knapsack(values: Sequence[float], weights: Sequence[float], capacity: float, maximize: bool = True) -> MILPResult:
    """0/1 knapsack via branch-and-bound."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if v.shape != w.shape or v.size == 0:
        raise ValueError("values and weights must be non-empty arrays of equal length")
    if np.any(w <= 0):
        raise ValueError("weights must be positive")
    n = v.size
    return branch_and_bound(
        v if maximize else -v,
        w.reshape(1, -1),
        np.array([float(capacity)]),
        integrality=np.ones(n, dtype=int),
        maximize=True,
        bounds=[(0, 1)] * n,
    )


def knapsack_dp(values: Sequence[float], weights: Sequence[float], capacity: int) -> Tuple[float, List[int]]:
    """Exact 0/1 knapsack by dynamic programming (requires integer weights/capacity)."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=int)
    cap = int(capacity)
    if cap < 0:
        raise ValueError("capacity must be non-negative")
    n = v.size
    dp = np.zeros((n + 1, cap + 1))
    for i in range(1, n + 1):
        dp[i] = dp[i - 1]
        wi = int(w[i - 1])
        if wi <= cap:
            cand = dp[i - 1, : cap + 1 - wi] + v[i - 1]
            dp[i, wi:] = np.maximum(dp[i, wi:], cand)
    chosen: List[int] = []
    remaining = cap
    for i in range(n, 0, -1):
        if abs(dp[i, remaining] - dp[i - 1, remaining]) > 1e-9:
            chosen.append(i - 1)
            remaining -= int(w[i - 1])
    return float(dp[n, cap]), sorted(chosen)


def facility_location(
    fixed_cost: Sequence[float],
    transport_cost,
    demand: Sequence[float],
    capacity: Optional[Sequence[float]] = None,
    max_nodes: int = 8000,
) -> MILPResult:
    """Capacitated (or uncapacitated) facility location as a MILP.

    ``y_i`` binary opens facility ``i``; ``x_ij >= 0`` ships from ``i`` to customer ``j``.
    Constraints: demand satisfaction (two inequalities), ``sum_j x_ij <= cap_i y_i``, and
    ``sum_i x_ij <= demand_j`` (no over-shipping). Objective: minimise fixed + transport.
    """
    fc = np.asarray(fixed_cost, dtype=float).reshape(-1)
    tc = np.asarray(transport_cost, dtype=float)
    d = np.asarray(demand, dtype=float).reshape(-1)
    m, k = tc.shape
    if fc.size != m or d.size != k:
        raise ValueError("inconsistent facility / customer dimensions")
    cap = np.full(m, float(d.sum())) if capacity is None else np.asarray(capacity, dtype=float).reshape(-1)
    if cap.size != m:
        raise ValueError("capacity length mismatch")
    if np.any(cap < 0) or np.any(d < 0):
        raise ValueError("capacity and demand must be non-negative")
    # variable layout: y_0..y_{m-1}, then x_{i,j} at index m + i*k + j
    n = m + m * k
    c = np.zeros(n)
    c[:m] = fc
    c[m:] = tc.reshape(-1)
    rows: List[np.ndarray] = []
    rhs: List[float] = []
    for j in range(k):
        # sum_i x_ij <= d_j and -sum_i x_ij <= -d_j
        row = np.zeros(n)
        for i in range(m):
            row[m + i * k + j] = 1.0
        rows.append(row)
        rhs.append(float(d[j]))
        rows.append(-row)
        rhs.append(float(-d[j]))
        # sum_i x_ij <= d_j * sum_i y_i? not needed for validity
    for i in range(m):
        row = np.zeros(n)
        row[i] = -cap[i]
        for j in range(k):
            row[m + i * k + j] = 1.0
        rows.append(row)
        rhs.append(0.0)
    integrality = np.zeros(n, dtype=int)
    integrality[:m] = 1
    bounds = [(0.0, 1.0)] * m + [(0.0, None)] * (m * k)
    return branch_and_bound(c, np.array(rows), np.array(rhs), integrality, maximize=False, bounds=bounds, max_nodes=max_nodes)
