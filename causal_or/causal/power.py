"""Experiment design: sample size, power, cluster randomisation and CUPED."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from scipy import stats


def _z(prob: float) -> float:
    return float(stats.norm.ppf(prob))


def _two_sided_z(alpha: float, two_sided: bool = True) -> float:
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    return _z(1.0 - alpha / 2.0) if two_sided else _z(1.0 - alpha)


def _power_z(power: float) -> float:
    if not (0.0 < power < 1.0):
        raise ValueError("power must lie in (0, 1)")
    return _z(power)


# ---------------------------------------------------------------------------
# Means / continuous outcomes
# ---------------------------------------------------------------------------
def sample_size_means(
    delta: float,
    sigma: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> Dict[str, float]:
    """Per-arm sample size for a two-sample mean comparison (normal approximation).

    ``ratio = n_treated / n_control``. For equal allocation the familiar formula is
    ``n per arm = 2 (z_{1-alpha/2} + z_power)^2 sigma^2 / delta^2``.
    """
    if delta <= 0 or sigma <= 0:
        raise ValueError("delta and sigma must be positive")
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    za = _two_sided_z(alpha, two_sided)
    zb = _power_z(power)
    n_control = (1.0 + 1.0 / ratio) * (sigma ** 2) * (za + zb) ** 2 / (delta ** 2)
    n0 = int(math.ceil(n_control))
    n1 = int(math.ceil(ratio * n_control))
    return {
        "n_treated": n1, "n_control": n0, "total": n1 + n0,
        "delta": float(delta), "sigma": float(sigma), "alpha": float(alpha),
        "power": float(power), "ratio": float(ratio), "two_sided": bool(two_sided),
    }


def power_means(n_treated: int, n_control: int, delta: float, sigma: float,
                alpha: float = 0.05, two_sided: bool = True) -> float:
    """Power of a two-sample mean comparison for given arm sizes."""
    if n_treated < 1 or n_control < 1:
        raise ValueError("arm sizes must be >= 1")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    za = _two_sided_z(alpha, two_sided)
    se = sigma * math.sqrt(1.0 / n_treated + 1.0 / n_control)
    ncp = abs(delta) / se
    return float(stats.norm.cdf(ncp - za) + stats.norm.cdf(-ncp - za))


def mde_means(n_treated: int, n_control: int, sigma: float, alpha: float = 0.05,
              power: float = 0.8, two_sided: bool = True) -> float:
    """Minimum detectable absolute difference for given arm sizes."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    za = _two_sided_z(alpha, two_sided)
    zb = _power_z(power)
    return float((za + zb) * sigma * math.sqrt(1.0 / n_treated + 1.0 / n_control))


# ---------------------------------------------------------------------------
# Proportions
# ---------------------------------------------------------------------------
def sample_size_proportions(
    p0: float,
    p1: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    two_sided: bool = True,
) -> Dict[str, float]:
    """Per-arm sample size for comparing two proportions.

    Uses the pooled-variance formula

    ```
    n_control = [ z_{1-alpha/2} sqrt(pbar (1-pbar)(1 + 1/r))
                  + z_power sqrt(p1(1-p1)/r + p0(1-p0)) ]^2 / (p1 - p0)^2
    ```

    with ``pbar = (r p1 + p0) / (r + 1)`` and ``r = n_treated / n_control``.
    """
    if not (0.0 < p0 < 1.0) or not (0.0 < p1 < 1.0):
        raise ValueError("proportions must lie strictly between 0 and 1")
    if p0 == p1:
        raise ValueError("p0 and p1 must differ")
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    za = _two_sided_z(alpha, two_sided)
    zb = _power_z(power)
    r = ratio
    pbar = (r * p1 + p0) / (r + 1.0)
    num = (za * math.sqrt(pbar * (1 - pbar) * (1 + 1.0 / r))
           + zb * math.sqrt(p1 * (1 - p1) / r + p0 * (1 - p0))) ** 2
    n_control = num / (p1 - p0) ** 2
    n0 = int(math.ceil(n_control))
    n1 = int(math.ceil(r * n_control))
    return {
        "n_treated": n1, "n_control": n0, "total": n1 + n0,
        "p0": float(p0), "p1": float(p1), "alpha": float(alpha), "power": float(power),
        "ratio": float(ratio), "two_sided": bool(two_sided),
    }


def power_proportions(n_treated: int, n_control: int, p0: float, p1: float,
                      alpha: float = 0.05, two_sided: bool = True) -> float:
    """Approximate power of a two-proportion z-test."""
    if n_treated < 1 or n_control < 1:
        raise ValueError("arm sizes must be >= 1")
    if not (0 <= p0 <= 1) or not (0 <= p1 <= 1):
        raise ValueError("proportions must lie in [0, 1]")
    if p0 == p1:
        return float(alpha)
    za = _two_sided_z(alpha, two_sided)
    pbar = (n_treated * p1 + n_control * p0) / (n_treated + n_control)
    se0 = math.sqrt(pbar * (1 - pbar) * (1.0 / n_treated + 1.0 / n_control))
    se1 = math.sqrt(p1 * (1 - p1) / n_treated + p0 * (1 - p0) / n_control)
    if se1 <= 0:
        return 1.0
    ncp = abs(p1 - p0) / se1
    return float(stats.norm.cdf((abs(p1 - p0) - za * se0) / se1) + stats.norm.cdf((-abs(p1 - p0) - za * se0) / se1))


# ---------------------------------------------------------------------------
# Cluster-randomised designs
# ---------------------------------------------------------------------------
def cluster_design_effect(cluster_size: float, icc: float) -> float:
    """Design effect ``1 + (m - 1) * ICC`` for equal-sized clusters of size ``m``."""
    if cluster_size < 1:
        raise ValueError("cluster_size must be >= 1")
    if not (0.0 <= icc <= 1.0):
        raise ValueError("icc must lie in [0, 1]")
    return float(1.0 + (cluster_size - 1.0) * icc)


def sample_size_cluster(
    delta: float,
    sigma: float,
    cluster_size: int,
    icc: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
) -> Dict[str, float]:
    """Cluster-randomised trial sample size: individual design inflated by the design effect.

    Returns the number of clusters per arm (rounded up), total clusters, total individuals
    and the design effect.
    """
    if cluster_size < 1:
        raise ValueError("cluster_size must be >= 1")
    indiv = sample_size_means(delta, sigma, alpha, power, ratio=ratio)
    deff = cluster_design_effect(cluster_size, icc)
    n0_clusters = int(math.ceil(indiv["n_control"] * deff / cluster_size))
    n1_clusters = int(math.ceil(indiv["n_treated"] * deff / cluster_size))
    return {
        "clusters_control": n0_clusters, "clusters_treated": n1_clusters,
        "total_clusters": n0_clusters + n1_clusters,
        "total_individuals": (n0_clusters + n1_clusters) * cluster_size,
        "design_effect": float(deff), "icc": float(icc), "cluster_size": int(cluster_size),
        "alpha": float(alpha), "power": float(power),
    }


# ---------------------------------------------------------------------------
# CUPED
# ---------------------------------------------------------------------------
@dataclass
class CUPEDResult:
    effect: float
    se: float
    se_unadjusted: float
    theta: float
    variance_reduction: float
    ci_low: float
    ci_high: float
    p_value: float
    alpha: float
    correlation: float

    def summary(self) -> str:
        return (
            f"CUPED: effect={self.effect:.4f} (SE {self.se:.4f} vs unadjusted {self.se_unadjusted:.4f}, "
            f"variance reduction {100 * self.variance_reduction:.1f}%), theta={self.theta:.4f}, "
            f"corr(pre,post)={self.correlation:.3f}"
        )


def cuped_variance_reduction(rho: float) -> float:
    """Fraction of outcome variance removed by CUPED: ``rho^2`` with the pre-period outcome.

    The adjusted outcome ``Y - theta (X - mean X)`` with the optimal ``theta`` has
    variance ``Var(Y) (1 - rho^2)``, so the relative variance reduction is ``rho^2``.
    """
    if not (-1.0 <= rho <= 1.0):
        raise ValueError("rho must lie in [-1, 1]")
    return float(rho ** 2)


def cuped_ate(y_post: Any, y_pre: Any, T: Any, alpha: float = 0.05) -> CUPEDResult:
    """CUPED-adjusted treatment effect (Deng et al., 2013).

    ``theta = Cov(Y_pre, Y_post) / Var(Y_pre)``; the adjusted outcome is
    ``Y_adj = Y_post - theta (Y_pre - mean(Y_pre))``. Under randomisation the difference
    in adjusted means is unbiased for the ATE and its variance is reduced by
    approximately ``1 - rho^2``.
    """
    yp = np.asarray(y_post, dtype=float).reshape(-1)
    xp = np.asarray(y_pre, dtype=float).reshape(-1)
    t = np.asarray(T, dtype=float).reshape(-1)
    if not (yp.size == xp.size == t.size):
        raise ValueError("y_post, y_pre and T must have the same length")
    if not set(np.unique(t).tolist()).issubset({0.0, 1.0}) or np.unique(t).size < 2:
        raise ValueError("T must be binary with both arms present")
    cov = float(np.mean((xp - xp.mean()) * (yp - yp.mean())))
    var_x = float(np.var(xp))
    if var_x <= 1e-12:
        raise ValueError("y_pre has no variance; cannot compute CUPED adjustment")
    theta = cov / var_x
    adjusted = yp - theta * (xp - xp.mean())

    def _diff_se(values: np.ndarray):
        a, b = values[t == 1], values[t == 0]
        if a.size < 2 or b.size < 2:
            raise ValueError("need at least two observations per arm")
        diff = float(a.mean() - b.mean())
        se = float(math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
        return diff, se

    eff, se = _diff_se(adjusted)
    _, se_raw = _diff_se(yp)
    z = float(stats.norm.ppf(1 - alpha / 2))
    rho = float(np.corrcoef(xp, yp)[0, 1])
    return CUPEDResult(
        effect=eff, se=se, se_unadjusted=se_raw, theta=float(theta),
        variance_reduction=1.0 - (se * se) / (se_raw * se_raw) if se_raw > 0 else 0.0,
        ci_low=float(eff - z * se), ci_high=float(eff + z * se),
        p_value=float(2 * stats.norm.sf(abs(eff / se))) if se > 0 else float("nan"),
        alpha=float(alpha), correlation=rho,
    )
