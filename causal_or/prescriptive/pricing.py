"""Causal demand estimation and optimal pricing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

import numpy as np
from scipy import stats

from ..causal.outcome import ols_fit


@dataclass
class DemandEstimate:
    intercept: float
    slope: float
    se_intercept: float
    se_slope: float
    cov: np.ndarray            # 2x2 covariance of (intercept, slope)
    method: str
    n: int
    controls: int = 0
    detail: dict = field(default_factory=dict)

    def quantity(self, price: float) -> float:
        return float(self.intercept + self.slope * price)

    def elasticity(self, price: float, quantity: Optional[float] = None) -> float:
        q = self.quantity(price) if quantity is None else quantity
        if abs(q) < 1e-12:
            return float("nan")
        return float(self.slope * price / q)

    def profit(self, price: float, marginal_cost: float) -> float:
        return float((price - marginal_cost) * self.quantity(price))


@dataclass
class PricingResult:
    price: float
    quantity: float
    profit: float
    se_price: float
    alpha: float
    marginal_cost: float
    method: str
    ci: Tuple[float, float] = (0.0, 0.0)

    def summary(self) -> str:
        return (
            f"Optimal price ({self.method}): p*={self.price:.4f} "
            f"(SE {self.se_price:.4f}, {100 * (1 - self.alpha):.0f}% CI [{self.ci[0]:.4f}, {self.ci[1]:.4f}]), "
            f"q*={self.quantity:.2f}, profit={self.profit:.2f}"
        )


class LinearDemandModel:
    """Linear demand ``q = a + b p + controls + e`` estimated by OLS or 2SLS.

    Price is typically endogenous (managers set it in response to demand shocks), so
    passing an ``instrument`` (e.g. a cost shock) identifies the slope ``b`` by 2SLS with
    controls partialled out. Only the (intercept, slope) covariance is needed for pricing
    decisions and is reported in :class:`DemandEstimate`.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)

    def fit(self, price: Any, quantity: Any, controls: Any = None, instrument: Any = None) -> "LinearDemandModel":
        p = np.asarray(price, dtype=float).reshape(-1)
        q = np.asarray(quantity, dtype=float).reshape(-1)
        n = p.size
        if q.size != n:
            raise ValueError("price and quantity must have the same length")
        if n < 4:
            raise ValueError("need at least 4 observations")
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
            raise ValueError("price and quantity must be finite")
        if controls is None:
            Xc = np.zeros((n, 0))
        else:
            Xc = np.asarray(controls, dtype=float)
            if Xc.ndim == 1:
                Xc = Xc.reshape(-1, 1)
            if Xc.shape[0] != n:
                raise ValueError("controls must have the same number of rows as price")

        if instrument is not None:
            Z = np.asarray(instrument, dtype=float)
            if Z.ndim == 1:
                Z = Z.reshape(-1, 1)
            if Z.shape[0] != n:
                raise ValueError("instrument must have the same number of rows as price")
            W = np.column_stack([np.ones(n), Xc, p])
            Zf = np.column_stack([np.ones(n), Xc, Z])
            ztz_inv = np.linalg.pinv(Zf.T @ Zf)
            PzW = Zf @ (ztz_inv @ (Zf.T @ W))
            Pzy = Zf @ (ztz_inv @ (Zf.T @ q))
            A_inv = np.linalg.pinv(W.T @ PzW)
            beta = A_inv @ (W.T @ Pzy)
            resid = q - W @ beta
            sigma2 = float(resid @ resid) / max(n - W.shape[1], 1)
            cov_full = sigma2 * A_inv
            # first stage F on the excluded instruments (single instrument here)
            fs = ols_fit(np.column_stack([Xc, Z]), p, robust=True, add_const=True)
            k_z = Z.shape[1]
            b_z = fs.coef[-k_z:]
            cov_z = fs.cov[-k_z:, -k_z:]
            f_stat = float(b_z @ np.linalg.pinv(cov_z) @ b_z) / k_z
            estimate = DemandEstimate(
                intercept=float(beta[0]),
                slope=float(beta[-1]),
                se_intercept=float(np.sqrt(max(cov_full[0, 0], 0.0))),
                se_slope=float(np.sqrt(max(cov_full[-1, -1], 0.0))),
                cov=np.array([[cov_full[0, 0], cov_full[0, -1]], [cov_full[-1, 0], cov_full[-1, -1]]]),
                method="iv-2sls",
                n=n,
                controls=Xc.shape[1],
                detail={"first_stage_F": f_stat, "weak_instrument": bool(f_stat < 10.0)},
            )
        else:
            D = np.column_stack([Xc, p]) if Xc.shape[1] else p.reshape(-1, 1)
            res = ols_fit(D, q, robust=True, add_const=True)
            estimate = DemandEstimate(
                intercept=float(res.coef[0]),
                slope=float(res.coef[-1]),
                se_intercept=float(res.se[0]),
                se_slope=float(res.se[-1]),
                cov=np.array([[res.cov[0, 0], res.cov[0, -1]], [res.cov[-1, 0], res.cov[-1, -1]]]),
                method="ols",
                n=n,
                controls=Xc.shape[1],
                detail={"r2": float(res.r2)},
            )
        if estimate.slope >= 0:
            raise ValueError("estimated demand slope is non-negative; a downward-sloping demand curve is required")
        self.estimate_ = estimate
        return self

    def estimate(self) -> DemandEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def optimal_price(self, marginal_cost: float, alpha: Optional[float] = None) -> PricingResult:
        """Profit-maximising price for ``q = a + b p``: ``p* = (b mc - a) / (2 b)``.

        Setting ``d/dp [(p - mc)(a + bp)] = a + 2bp - b mc = 0`` gives the formula.
        The delta-method standard error uses the gradient of ``p*`` with respect to
        ``(a, b)``: ``dp/da = -1/(2b)``, ``dp/db = a/(2 b^2)``.
        """
        est = self.estimate()
        a, b = est.intercept, est.slope
        if b >= 0:
            raise ValueError("slope must be negative")
        if marginal_cost < 0:
            raise ValueError("marginal_cost must be non-negative")
        al = self.alpha if alpha is None else float(alpha)
        price = (b * marginal_cost - a) / (2.0 * b)
        grad = np.array([-1.0 / (2.0 * b), a / (2.0 * b * b)])
        var = float(grad @ est.cov @ grad)
        se = float(np.sqrt(max(var, 0.0)))
        qstar = est.intercept + est.slope * price
        z = float(stats.norm.ppf(1.0 - al / 2.0))
        return PricingResult(
            price=float(price),
            quantity=float(qstar),
            profit=float((price - marginal_cost) * qstar),
            se_price=se,
            alpha=al,
            marginal_cost=float(marginal_cost),
            method=f"linear-demand-{est.method}",
            ci=(float(price - z * se), float(price + z * se)),
        )

    def summary(self) -> str:
        e = self.estimate()
        return (
            f"LinearDemandModel({e.method}): q = {e.intercept:.3f} + {e.slope:.3f} p "
            f"(slope SE {e.se_slope:.3f}, n={e.n})"
        )
