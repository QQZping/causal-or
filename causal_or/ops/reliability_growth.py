"""Reliability growth: Crow-AMSAA power-law NHPP, Laplace trend test and Duane plots."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import stats


def _check_times(times: Any, test_end: Optional[float]) -> Tuple[np.ndarray, float, str, int]:
    t = np.sort(np.asarray(times, dtype=float).reshape(-1))
    if t.size < 2:
        raise ValueError("need at least two failure times")
    if np.any(~np.isfinite(t)) or np.any(t <= 0):
        raise ValueError("failure times must be positive and finite")
    if test_end is None:
        T = float(t[-1])
        termination = "failure"
    else:
        T = float(test_end)
        if T < t[-1]:
            raise ValueError("test_end must be >= the last failure time")
        termination = "time" if T > t[-1] else "failure"
    return t, T, termination, t.size


@dataclass
class CrowAmsaaResult:
    beta: float
    lam: float
    n_failures: int
    test_time: float
    termination: str
    alpha: float
    beta_ci_low: Optional[float]
    beta_ci_high: Optional[float]

    @property
    def intensity_at_end(self) -> float:
        """Failure intensity ``lam * beta * T^(beta - 1)`` at the end of the test."""
        return float(self.lam * self.beta * self.test_time ** (self.beta - 1.0))

    @property
    def mtbf_at_end(self) -> float:
        return float(1.0 / self.intensity_at_end)

    def expected_failures(self, horizon: float) -> float:
        return float(self.lam * horizon ** self.beta)

    def expected_mtbf(self, at_time: float) -> float:
        return float(1.0 / (self.lam * self.beta * at_time ** (self.beta - 1.0)))

    def cumulative_failures_curve(self, grid: Any) -> np.ndarray:
        return self.lam * np.asarray(grid, dtype=float) ** self.beta

    def summary(self) -> str:
        ci = ""
        if self.beta_ci_low is not None:
            ci = f" (CI [{self.beta_ci_low:.3f}, {self.beta_ci_high:.3f}])"
        return (
            f"Crow-AMSAA ({self.termination}-terminated, n={self.n_failures}, T={self.test_time:g}): "
            f"beta={self.beta:.4f}{ci}, lambda={self.lam:.4g}, MTBF at end={self.mtbf_at_end:.2f}"
        )


def crow_amsaa(times: Any, test_end: Optional[float] = None, alpha: float = 0.05) -> CrowAmsaaResult:
    """Crow-AMSAA (power-law NHPP) reliability growth model.

    Expected cumulative failures ``E[N(t)] = lam * t^beta``, intensity
    ``rho(t) = lam * beta * t^(beta-1)``. MLE:

    - time-terminated (``test_end > last failure``):
      ``beta = n / sum_i ln(T / t_i)``, ``lambda = n / T^beta``;
    - failure-terminated (``test_end`` is None or equals the last failure):
      ``beta = n / sum_{i=1}^{n-1} ln(t_n / t_i)``, ``lambda = n / t_n^beta``.

    ``beta > 1`` means the inter-failure times are improving (reliability growth),
    ``beta < 1`` deterioration. For the time-terminated case a ``1 - alpha`` confidence
    interval for ``beta`` uses the chi-square pivot
    ``2 n beta / beta_hat ~ chi2_{2n}``.
    """
    t, T, termination, n = _check_times(times, test_end)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    if termination == "time":
        denom = float(np.sum(np.log(T / t)))
        beta = n / denom
        lam = n / T ** beta
        chi2_low = float(stats.chi2.ppf(alpha / 2.0, 2 * n))
        chi2_high = float(stats.chi2.ppf(1.0 - alpha / 2.0, 2 * n))
        ci_low = float(2 * n * beta / chi2_high)
        ci_high = float(2 * n * beta / chi2_low)
    else:
        denom = float(np.sum(np.log(t[-1] / t[:-1])))
        if denom <= 0:
            raise ValueError("failure times must not all be identical")
        # failure-terminated MLE: n failures observed up to the last failure time t_n
        beta = n / denom
        lam = n / t[-1] ** beta
        ci_low = ci_high = None
    return CrowAmsaaResult(float(beta), float(lam), int(n), float(T), termination, float(alpha), ci_low, ci_high)


def projected_failures(fit: CrowAmsaaResult, horizon: float) -> float:
    """Expected additional failures between the end of the test and ``horizon``."""
    if horizon < fit.test_time:
        raise ValueError("horizon must be >= the test time")
    return float(fit.expected_failures(horizon) - fit.expected_failures(fit.test_time))


def projected_mtbf(fit: CrowAmsaaResult, at_time: float) -> float:
    """Expected MTBF at a future time (instantaneous intensity reciprocal)."""
    if at_time <= 0:
        raise ValueError("at_time must be positive")
    return float(fit.expected_mtbf(at_time))


def laplace_test(times: Any, test_end: Optional[float] = None, alpha: float = 0.05) -> Dict[str, Any]:
    """Laplace central trend test for a repairable system observed on ``[0, T]``.

    With failure times ``t_1..t_n`` inside the window ``T`` the statistic is

    ```
    U = (mean(t_i) - T/2) / (T * sqrt(1 / (12 n)))
    ```

    which is asymptotically standard normal under a homogeneous Poisson process.
    ``U > 0`` (one-sided p small) indicates increasing failure intensity (deterioration),
    ``U < 0`` improving reliability.
    """
    t, T, termination, n = _check_times(times, test_end)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    U = (float(t.mean()) - T / 2.0) / (T * math.sqrt(1.0 / (12.0 * n)))
    p_pos = float(stats.norm.sf(U))
    p_neg = float(stats.norm.cdf(U))
    if p_pos < alpha / 2.0:
        trend = "increasing"
    elif p_neg < alpha / 2.0:
        trend = "decreasing"
    else:
        trend = "no trend"
    return {
        "u": float(U), "p_positive": p_pos, "p_negative": p_neg, "trend": trend,
        "n_failures": int(n), "test_time": float(T), "termination": termination,
    }


def duane(times: Any, test_end: Optional[float] = None) -> Dict[str, float]:
    """Duane plot by OLS of ``ln(cumulative failures)`` on ``ln(failure time)``.

    Uses the failure times ``t_1 < ... < t_n`` with cumulative counts ``1..n``. The slope
    estimates the Crow-AMSAA shape ``beta`` and ``exp(intercept)`` estimates ``lambda``.
    ``test_end`` is accepted for API symmetry but does not change the regression points
    (no failure occurs at the test end).
    """
    t, T, termination, n = _check_times(times, test_end)
    x = np.log(t)
    y = np.log(np.arange(1, n + 1, dtype=float))
    X = np.column_stack([np.ones(x.size), x])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    fitted = X @ coef
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {"slope": float(coef[1]), "intercept": float(coef[0]), "lambda": float(math.exp(coef[0])), "r2": float(r2)}
