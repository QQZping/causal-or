"""Regression discontinuity design: local linear estimation, kernel weights and bandwidths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
from scipy import stats


def kernel_weights(u: np.ndarray, kernel: str = "triangular") -> np.ndarray:
    """Kernel weights for scaled distances ``u = (x - x0) / h`` (``|u| > 1`` -> 0).

    Supported kernels: ``triangular`` (``1 - |u|``), ``uniform``, ``epanechnikov``
    (``0.75 (1 - u^2)``), ``gaussian`` (unbounded, exp(-u^2 / 2)).
    """
    u = np.asarray(u, dtype=float)
    if kernel == "triangular":
        return np.where(np.abs(u) <= 1.0, 1.0 - np.abs(u), 0.0)
    if kernel == "uniform":
        return np.where(np.abs(u) <= 1.0, 1.0, 0.0)
    if kernel == "epanechnikov":
        return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u * u), 0.0)
    if kernel == "gaussian":
        return np.exp(-0.5 * u * u)
    raise ValueError(f"unknown kernel '{kernel}'")


def local_linear_at(x: Any, y: Any, x0: float, h: float, kernel: str = "triangular") -> Tuple[float, float, np.ndarray]:
    """Weighted local linear regression evaluated at ``x0``.

    Fits ``y = a + b (x - x0) + e`` with kernel weights ``K((x - x0)/h)`` and returns
    ``(a_hat, robust_se(a_hat), coef)``. The covariance uses the sandwich form
    ``(D'WD)^{-1} D' W^2 diag(e^2) D (D'WD)^{-1}`` which is robust to
    heteroskedasticity and to the weighting (the standard robust RD variance).
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length")
    if h <= 0:
        raise ValueError("bandwidth must be positive")
    u = (x - x0) / h
    w = kernel_weights(u, kernel)
    mask = w > 0
    if mask.sum() < 3:
        raise ValueError("not enough observations within the bandwidth to fit a local line")
    d = np.column_stack([np.ones(mask.sum()), x[mask] - x0])
    ym = y[mask]
    wm = w[mask]
    Dw = d * wm[:, None]
    A = d.T @ Dw
    try:
        A_inv = np.linalg.inv(A)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - collinear points within window
        raise ValueError("local design matrix is singular; increase the bandwidth") from exc
    coef = A_inv @ (Dw.T @ ym)
    resid = ym - d @ coef
    meat = (d * ((wm * resid) ** 2)[:, None]).T @ d
    cov = A_inv @ meat @ A_inv
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    return float(coef[0]), se, coef


def _loocv_score(x: np.ndarray, y: np.ndarray, cutoff: float, h: float, side: str, kernel: str) -> float:
    """Leave-one-out mean squared error of local linear fits on one side of the cutoff."""
    if side == "left":
        mask = x < cutoff
    else:
        mask = x >= cutoff
    xs, ys = x[mask], y[mask]
    if xs.size < 4:
        return float("inf")
    target = cutoff
    sq = 0.0
    count = 0
    # evaluate on an evenly spaced subset of points to keep the CV affordable
    step = max(1, xs.size // 120)
    for i in range(0, xs.size, step):
        keep = np.ones(xs.size, dtype=bool)
        keep[i] = False
        try:
            val, _, _ = local_linear_at(xs[keep], ys[keep], target, h, kernel)
        except ValueError:
            continue
        sq += (ys[i] - val) ** 2
        count += 1
    if count == 0:
        return float("inf")
    return sq / count


def bandwidth_loocv(x: Any, y: Any, cutoff: float = 0.0, kernel: str = "triangular", n_grid: int = 18) -> float:
    """Choose a separate bandwidth either side of the cutoff by leave-one-out CV, then
    return the smaller of the two (the estimator uses a common bandwidth)."""
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    span = float(np.ptp(x))
    if span <= 0:
        raise ValueError("running variable has no variation")
    grid = np.linspace(0.05 * span, 0.6 * span, n_grid)
    scores = []
    for h in grid:
        left = _loocv_score(x, y, cutoff, h, "left", kernel)
        right = _loocv_score(x, y, cutoff, h, "right", kernel)
        scores.append(left + right)
    return float(grid[int(np.argmin(scores))])


@dataclass
class RDResult:
    estimate: float
    se: float
    bandwidth: float
    n_left: int
    n_right: int
    kernel: str
    alpha: float = 0.05
    mu_left: float = 0.0
    mu_right: float = 0.0

    @property
    def ci(self) -> Tuple[float, float]:
        z = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
        return (self.estimate - z * self.se, self.estimate + z * self.se)

    @property
    def p_value(self) -> float:
        if self.se <= 0:
            return float("nan")
        return float(2.0 * stats.norm.sf(abs(self.estimate / self.se)))

    def summary(self) -> str:
        lo, hi = self.ci
        return (
            f"Sharp RD (local linear, {self.kernel} kernel, h={self.bandwidth:.4f})\n"
            f"  tau = {self.estimate:.4f} (SE {self.se:.4f}, {100 * (1 - self.alpha):.0f}% CI [{lo:.4f}, {hi:.4f}], p={self.p_value:.4g})\n"
            f"  n_left={self.n_left}, n_right={self.n_right}"
        )


class LocalLinearRDD:
    """Sharp regression discontinuity estimator with a common bandwidth on both sides."""

    def __init__(
        self,
        cutoff: float = 0.0,
        bandwidth: Optional[float] = None,
        kernel: str = "triangular",
        alpha: float = 0.05,
    ):
        if bandwidth is not None and bandwidth <= 0:
            raise ValueError("bandwidth must be positive")
        self.cutoff = float(cutoff)
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.alpha = float(alpha)

    def fit(self, x: Any, y: Any) -> "LocalLinearRDD":
        x = np.asarray(x, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=float).reshape(-1)
        if x.shape != y.shape:
            raise ValueError("x and y must have the same length")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("inputs contain NaN or infinite values")
        left = x < self.cutoff
        right = ~left
        if left.sum() < 3 or right.sum() < 3:
            raise ValueError("need at least 3 observations on each side of the cutoff")
        h = self.bandwidth
        if h is None:
            h = bandwidth_loocv(x, y, self.cutoff, self.kernel)
        self.bandwidth_ = float(h)
        mu_r, se_r, _ = local_linear_at(x[right], y[right], self.cutoff, h, self.kernel)
        mu_l, se_l, _ = local_linear_at(x[left], y[left], self.cutoff, h, self.kernel)
        self.estimate_ = RDResult(
            estimate=float(mu_r - mu_l),
            se=float(np.sqrt(se_r ** 2 + se_l ** 2)),
            bandwidth=float(h),
            n_left=int(left.sum()),
            n_right=int(right.sum()),
            kernel=self.kernel,
            alpha=self.alpha,
            mu_left=float(mu_l),
            mu_right=float(mu_r),
        )
        return self

    def estimate(self) -> RDResult:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() first")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()


def density_balance_test(x: Any, cutoff: float = 0.0, bandwidth: float = 0.5, alpha: float = 0.05) -> dict:
    """Heuristic McCrary-style manipulation check.

    Counts observations within ``bandwidth`` either side of the cutoff and tests whether
    the right side is disproportionately populated using ``z = (n_R - n_L) / sqrt(n_R + n_L)``.
    Under a smooth density this statistic is approximately standard normal. A large
    positive z suggests sorting/bunching just above the cutoff.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive")
    left = int(np.sum((x >= cutoff - bandwidth) & (x < cutoff)))
    right = int(np.sum((x >= cutoff) & (x < cutoff + bandwidth)))
    if left + right == 0:
        raise ValueError("no observations near the cutoff")
    z = (right - left) / np.sqrt(right + left)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {"n_left": left, "n_right": right, "z": float(z), "p_value": p, "significant": bool(p < alpha)}
