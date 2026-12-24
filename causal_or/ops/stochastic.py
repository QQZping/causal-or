"""Stochastic programming and risk measures: VaR/CVaR, risk-averse newsvendor, minimax regret."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog


# ---------------------------------------------------------------------------
# Risk measures
# ---------------------------------------------------------------------------
def value_at_risk(losses: Sequence[float], alpha: float = 0.95) -> float:
    """Empirical VaR at level ``alpha`` (the ``alpha``-quantile of the loss distribution)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    l = np.asarray(losses, dtype=float).reshape(-1)
    if l.size == 0:
        raise ValueError("loss sample is empty")
    # smallest order statistic covering at least alpha of the sample mass
    k = max(1, int(math.ceil(alpha * l.size))) - 1
    return float(np.sort(l)[k])


def cvar(losses: Sequence[float], alpha: float = 0.95) -> float:
    """Empirical CVaR (expected shortfall) at level ``alpha``.

    Average of the worst ``1 - alpha`` fraction of losses (at least one observation).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    l = np.asarray(losses, dtype=float).reshape(-1)
    if l.size == 0:
        raise ValueError("loss sample is empty")
    s = np.sort(l)[::-1]
    # guard against floating point noise such as (1 - 0.95) * 1000 = 50.00000000000004
    k = max(1, int(math.ceil((1.0 - alpha) * s.size - 1e-9)))
    return float(s[:k].mean())


def cvar_ru(losses: Sequence[float], alpha: float = 0.95) -> float:
    """CVaR via the Rockafellar-Uryasev representation ``min_eta eta + 1/((1-a)n) sum (l - eta)+``.

    Included as an independent implementation used to cross-check :func:`cvar`.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    l = np.asarray(losses, dtype=float).reshape(-1)
    if l.size == 0:
        raise ValueError("loss sample is empty")
    candidates = np.unique(l)
    best = math.inf
    for eta in candidates:
        val = eta + np.sum(np.maximum(l - eta, 0.0)) / ((1.0 - alpha) * l.size)
        best = min(best, float(val))
    return best


def mean_cvar_frontier(losses: Sequence[float], alphas: Sequence[float]) -> List[Dict[str, float]]:
    """Tabulate mean, VaR and CVaR across confidence levels (risk-return profile)."""
    l = np.asarray(losses, dtype=float)
    rows = []
    for a in alphas:
        rows.append({"alpha": float(a), "mean": float(l.mean()), "var": value_at_risk(l, a), "cvar": cvar(l, a)})
    return rows


# ---------------------------------------------------------------------------
# Risk-averse newsvendor via linear programming (Rockafellar-Uryasev)
# ---------------------------------------------------------------------------
@dataclass
class RiskAverseNewsvendorResult:
    quantity: float
    cvar: float
    var: float
    mean_cost: float
    alpha: float
    in_stock_probability: float
    status: str = "optimal"

    def summary(self) -> str:
        return (
            f"CVaR-{self.alpha:.2f} newsvendor: q={self.quantity:.4f}, CVaR={self.cvar:.4f}, "
            f"VaR={self.var:.4f}, mean cost={self.mean_cost:.4f}"
        )


def cvar_newsvendor(demand: Sequence[float], cu: float, co: float, alpha: float = 0.95) -> RiskAverseNewsvendorResult:
    """Order quantity minimising ``CVaR_alpha`` of the newsvendor cost.

    For a sample ``d_1..d_S`` the problem is the LP

        min_{q, eta, u >= 0}  eta + 1/((1-alpha) S) sum_s u_s
        s.t.  u_s >= cu (d_s - q) - eta
              u_s >= co (q - d_s) - eta

    where the two constraints linearise ``u_s >= cost_s(q) - eta`` with
    ``cost_s(q) = cu (d_s - q)^+ + co (q - d_s)^+``. The solution is at least as
    conservative (higher quantity) as the risk-neutral critical-fractile order.
    """
    d = np.asarray(demand, dtype=float).reshape(-1)
    if d.size == 0:
        raise ValueError("demand sample is empty")
    if cu <= 0 or co <= 0:
        raise ValueError("underage and overage costs must be positive")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    S = d.size
    # variables: [q, eta, u_1..u_S]
    c = np.zeros(S + 2)
    c[1] = 1.0
    c[2:] = 1.0 / ((1.0 - alpha) * S)
    # constraints in <= form:
    #  -cu d_s + cu q - eta - u_s <= 0  ->  cu q - eta - u_s <= cu d_s
    #   co d_s - co q - eta - u_s <= 0  -> -co q - eta - u_s <= -co d_s
    A = np.zeros((2 * S, S + 2))
    b = np.zeros(2 * S)
    for s in range(S):
        # shortage branch: u_s >= cu (d_s - q) - eta  <=>  -cu q - eta - u_s <= -cu d_s
        A[2 * s, 0] = -cu
        A[2 * s, 1] = -1.0
        A[2 * s, 2 + s] = -1.0
        b[2 * s] = -cu * d[s]
        # excess branch: u_s >= co (q - d_s) - eta  <=>  co q - eta - u_s <= co d_s
        A[2 * s + 1, 0] = co
        A[2 * s + 1, 1] = -1.0
        A[2 * s + 1, 2 + s] = -1.0
        b[2 * s + 1] = co * d[s]
    bounds = [(0.0, None), (None, None)] + [(0.0, None)] * S
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError("CVaR newsvendor LP failed: " + str(res.message))
    q = float(res.x[0])
    eta = float(res.x[1])
    cost = cu * np.maximum(d - q, 0.0) + co * np.maximum(q - d, 0.0)
    return RiskAverseNewsvendorResult(
        quantity=q,
        cvar=float(res.fun),
        var=eta,
        mean_cost=float(cost.mean()),
        alpha=float(alpha),
        in_stock_probability=float(np.mean(d <= q)),
    )


def risk_averse_frontier(
    demand: Sequence[float],
    cu: float,
    co: float,
    alphas: Sequence[float] = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99),
) -> List[Dict[str, float]]:
    """Order quantity as a function of risk aversion ``alpha`` (efficient frontier)."""
    rows = []
    for a in alphas:
        r = cvar_newsvendor(demand, cu, co, a)
        rows.append({"alpha": float(a), "quantity": r.quantity, "cvar": r.cvar, "mean_cost": r.mean_cost})
    return rows


# ---------------------------------------------------------------------------
# Minimax regret
# ---------------------------------------------------------------------------
def minimax_regret(payoffs: Any) -> Dict[str, Any]:
    """Minimax-regret decision over a discrete scenario/action payoff matrix.

    ``payoffs`` has shape ``(n_scenarios, n_actions)`` containing rewards (higher is
    better). Regret of action ``j`` in scenario ``s`` is
    ``max_k payoffs[s, k] - payoffs[s, j]``; the chosen action minimises the maximum
    regret across scenarios (ties broken by lower mean regret).
    """
    P = np.asarray(payoffs, dtype=float)
    if P.ndim != 2 or P.size == 0:
        raise ValueError("payoffs must be a non-empty 2-D matrix")
    if np.any(~np.isfinite(P)):
        raise ValueError("payoffs must be finite")
    row_best = P.max(axis=1, keepdims=True)
    regret = row_best - P
    max_regret = regret.max(axis=0)
    mean_regret = regret.mean(axis=0)
    # lexicographic: minimal worst-case regret, then minimal average regret
    order = np.lexsort((mean_regret, max_regret))
    best = int(order[0])
    return {
        "action": best,
        "max_regret": float(max_regret[best]),
        "mean_regret": float(mean_regret[best]),
        "worst_case_payoff": float(P[:, best].min()),
        "mean_payoff": float(P[:, best].mean()),
        "regret_matrix": regret,
        "max_regret_by_action": max_regret,
    }


def worst_case_expected_value(payoffs: Any, alpha: float = 0.9) -> Dict[str, Any]:
    """Choose the action maximising CVaR (lower-tail) of the payoff across scenarios."""
    P = np.asarray(payoffs, dtype=float)
    if P.ndim != 2 or P.size == 0:
        raise ValueError("payoffs must be a non-empty 2-D matrix")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    losses = -P  # CVaR of loss = - lower-tail CVaR of payoff
    scores = np.array([-cvar(losses[:, j], alpha) for j in range(P.shape[1])])
    best = int(np.argmax(scores))
    return {"action": best, "cvar_payoff": float(scores[best]), "scores": scores}
