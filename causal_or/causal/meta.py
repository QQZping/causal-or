"""Meta-analysis: inverse-variance pooling, heterogeneity, Egger's test and effect sizes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


@dataclass
class MetaResult:
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    z: float
    p_value: float
    tau2: float
    q: float
    q_p_value: float
    i2: float
    k: int
    method: str
    weights: np.ndarray
    alpha: float = 0.05

    def summary(self) -> str:
        return (
            f"Meta-analysis ({self.method}, k={self.k}): pooled={self.estimate:.4f} "
            f"(SE {self.se:.4f}, CI [{self.ci_low:.4f}, {self.ci_high:.4f}], p={self.p_value:.4g}); "
            f"Q={self.q:.3f} (p={self.q_p_value:.4g}), I2={100 * self.i2:.1f}%, tau2={self.tau2:.4f}"
        )


def _resolve_variances(effects, ses, variances, k):
    if variances is not None:
        v = np.asarray(variances, dtype=float).reshape(-1)
    elif ses is not None:
        v = np.asarray(ses, dtype=float).reshape(-1) ** 2
    else:
        raise ValueError("provide either ses or variances")
    if v.size != k:
        raise ValueError("ses/variances must have the same length as effects")
    if np.any(~np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("variances must be finite and positive")
    return v


def pool_effects(effects: Any, ses: Any = None, variances: Any = None, method: str = "random",
                 alpha: float = 0.05) -> MetaResult:
    """Inverse-variance meta-analysis of effect sizes.

    Parameters
    ----------
    effects : study effect estimates (log risk ratio, mean difference, ...)
    ses, variances : one of them, per-study standard errors or sampling variances
    method : ``"fixed"`` (inverse-variance fixed effect) or ``"random"``
        (DerSimonian-Laird random effects with tau^2 estimated from the Q statistic)
    """
    y = np.asarray(effects, dtype=float).reshape(-1)
    k = y.size
    if k < 2:
        raise ValueError("need at least two studies")
    if np.any(~np.isfinite(y)):
        raise ValueError("effects must be finite")
    if method not in ("fixed", "random"):
        raise ValueError("method must be 'fixed' or 'random'")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    v = _resolve_variances(effects, ses, variances, k)

    w_fixed = 1.0 / v
    est_fixed = float(np.sum(w_fixed * y) / np.sum(w_fixed))
    q = float(np.sum(w_fixed * (y - est_fixed) ** 2))
    df = k - 1
    q_p = float(stats.chi2.sf(q, df))
    i2 = max(0.0, (q - df) / q) if q > 0 else 0.0
    if method == "random":
        c = float(np.sum(w_fixed) - np.sum(w_fixed ** 2) / np.sum(w_fixed))
        tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
        w = 1.0 / (v + tau2)
        est = float(np.sum(w * y) / np.sum(w))
        se = float(math.sqrt(1.0 / np.sum(w)))
    else:
        tau2 = 0.0
        w = w_fixed
        est = est_fixed
        se = float(math.sqrt(1.0 / np.sum(w)))
    z = est / se if se > 0 else float("nan")
    p = float(2.0 * stats.norm.sf(abs(z)))
    zc = float(stats.norm.ppf(1 - alpha / 2))
    return MetaResult(
        estimate=est, se=se, ci_low=float(est - zc * se), ci_high=float(est + zc * se),
        z=float(z), p_value=p, tau2=float(tau2), q=q, q_p_value=q_p, i2=float(i2), k=int(k),
        method=method, weights=np.asarray(w / np.sum(w)), alpha=float(alpha),
    )


def leave_one_out(effects: Any, ses: Any = None, variances: Any = None,
                  method: str = "random") -> List[Dict[str, float]]:
    """Influence of each study: pooled estimate with that study removed."""
    y = np.asarray(effects, dtype=float).reshape(-1)
    k = y.size
    if k < 3:
        raise ValueError("leave-one-out needs at least three studies")
    v = _resolve_variances(effects, ses, variances, k)
    rows = []
    for i in range(k):
        mask = np.ones(k, dtype=bool)
        mask[i] = False
        res = pool_effects(y[mask], variances=v[mask], method=method)
        rows.append({"dropped": int(i), "estimate": res.estimate, "se": res.se, "tau2": res.tau2})
    return rows


@dataclass
class EggerResult:
    intercept: float
    se: float
    t_value: float
    p_value: float
    slope: float
    k: int
    alpha: float = 0.05

    def summary(self) -> str:
        return (
            f"Egger's regression test (k={self.k}): intercept={self.intercept:.4f} "
            f"(SE {self.se:.4f}, t={self.t_value:.3f}, p={self.p_value:.4g}) -> "
            f"{'asymmetry detected' if self.p_value < self.alpha else 'no evidence of funnel asymmetry'}"
        )


def egger_test(effects: Any, ses: Any = None, variances: Any = None, alpha: float = 0.05) -> EggerResult:
    """Egger's regression test for funnel-plot asymmetry (small-study effects).

    Regresses the standard normal deviate ``z_i = y_i / se_i`` on precision ``1 / se_i``
    by OLS; under no small-study effect the intercept is zero. The intercept t-test has
    ``k - 2`` degrees of freedom. With fewer than three studies the test is undefined.
    """
    y = np.asarray(effects, dtype=float).reshape(-1)
    k = y.size
    if k < 3:
        raise ValueError("Egger's test needs at least three studies")
    v = _resolve_variances(effects, ses, variances, k)
    se = np.sqrt(v)
    z = y / se
    prec = 1.0 / se
    X = np.column_stack([np.ones(k), prec])
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ z)
    resid = z - X @ beta
    sigma2 = float(resid @ resid) / (k - 2)
    cov = sigma2 * xtx_inv
    se_int = float(math.sqrt(max(cov[0, 0], 0.0)))
    t_val = float(beta[0] / se_int) if se_int > 0 else float("nan")
    p = float(2.0 * stats.t.sf(abs(t_val), k - 2))
    return EggerResult(float(beta[0]), se_int, t_val, p, float(beta[1]), int(k), float(alpha))


# ---------------------------------------------------------------------------
# Effect sizes from 2x2 tables
# ---------------------------------------------------------------------------
def _check_2x2(a, b, c, d):
    for name, val in (("a", a), ("b", b), ("c", c), ("d", d)):
        if val < 0:
            raise ValueError(f"cell counts must be non-negative ({name}={val})")
    if a + b == 0 or c + d == 0:
        raise ValueError("each group needs at least one observation")
    return float(a), float(b), float(c), float(d)


def risk_ratio_2x2(a: float, b: float, c: float, d: float, alpha: float = 0.05) -> Dict[str, float]:
    """Risk ratio, odds ratio and their log-scale standard errors from a 2x2 table.

    ``a`` treated events, ``b`` treated non-events, ``c`` control events, ``d`` control
    non-events. Zero cells are handled by adding 0.5 to all cells for the log-ratio
    variances (Haldane-Anscombe correction).
    """
    a, b, c, d = _check_2x2(a, b, c, d)
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        corrected = 1.0
    else:
        corrected = 0.0
    rr = (a / (a + b)) / (c / (c + d))
    se_log_rr = math.sqrt(1.0 / a - 1.0 / (a + b) + 1.0 / c - 1.0 / (c + d))
    o_r = (a * d) / (b * c)
    se_log_or = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    z = float(stats.norm.ppf(1 - alpha / 2))
    return {
        "risk_ratio": float(rr), "log_risk_ratio": float(math.log(rr)), "se_log_rr": float(se_log_rr),
        "rr_ci_low": float(math.exp(math.log(rr) - z * se_log_rr)),
        "rr_ci_high": float(math.exp(math.log(rr) + z * se_log_rr)),
        "odds_ratio": float(o_r), "log_odds_ratio": float(math.log(o_r)), "se_log_or": float(se_log_or),
        "or_ci_low": float(math.exp(math.log(o_r) - z * se_log_or)),
        "or_ci_high": float(math.exp(math.log(o_r) + z * se_log_or)),
        "corrected": corrected,
    }


def odds_ratio_2x2(a: float, b: float, c: float, d: float, alpha: float = 0.05) -> Dict[str, float]:
    """Odds ratio with Woolf confidence interval (see :func:`risk_ratio_2x2`)."""
    out = risk_ratio_2x2(a, b, c, d, alpha)
    return {k: out[k] for k in ("odds_ratio", "log_odds_ratio", "se_log_or", "or_ci_low", "or_ci_high", "corrected")}


def cohens_d_from_means(m1: float, s1: float, n1: int, m0: float, s0: float, n0: int) -> Dict[str, float]:
    """Cohen's d with Hedges' small-sample correction ``J`` and its standard error."""
    if n1 < 2 or n0 < 2 or s1 <= 0 or s0 <= 0:
        raise ValueError("need at least two observations per group and positive standard deviations")
    sp = math.sqrt(((n1 - 1) * s1 ** 2 + (n0 - 1) * s0 ** 2) / (n1 + n0 - 2))
    d = (m1 - m0) / sp
    df = n1 + n0 - 2
    j = 1.0 - 3.0 / (4.0 * df - 1.0)
    g = d * j
    se_g = math.sqrt((n1 + n0) / (n1 * n0) + g ** 2 / (2.0 * (n1 + n0)))
    return {"cohens_d": float(d), "hedges_g": float(g), "se_g": float(se_g), "j": float(j)}
