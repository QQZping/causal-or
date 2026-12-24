"""Shared primitives for causal estimators.

Every estimator in :mod:`causal_or.causal` returns a :class:`CausalEstimate` so that
downstream code (refutation tests, benchmark harness, reports) can treat results
uniformly regardless of the identification strategy used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy import stats

_SQRT2 = float(np.sqrt(2.0))


def as_2d(X: Any) -> np.ndarray:
    """Coerce an array-like covariate matrix to a 2-D float array."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"X must be 1-D or 2-D, got shape {arr.shape}")
    return arr


def add_intercept(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones to a 2-D design matrix."""
    X = as_2d(X)
    return np.column_stack([np.ones(X.shape[0]), X])


def check_inputs(X: Any, T: Any, y: Any, require_binary: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and normalise ``(X, T, y)`` for estimation.

    Returns
    -------
    X : (n, p) float array
    T : (n,) float array with values in {0, 1} when ``require_binary``
    y : (n,) float array
    """
    X = as_2d(X)
    T = np.asarray(T, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    n = X.shape[0]
    if T.shape[0] != n or y.shape[0] != n:
        raise ValueError(f"length mismatch: X has {n} rows, T has {T.shape[0]}, y has {y.shape[0]}")
    if n < 4:
        raise ValueError("need at least 4 observations")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(T)) and np.all(np.isfinite(y))):
        raise ValueError("inputs contain NaN or infinite values")
    if require_binary:
        uniq = np.unique(T)
        if not set(uniq.tolist()).issubset({0.0, 1.0}):
            raise ValueError(f"treatment must be binary 0/1, got values {uniq[:5]}")
        if uniq.size < 2:
            raise ValueError("treatment has only one observed level; both arms are required")
    return X, T, y


@dataclass
class CausalEstimate:
    """A point estimate of a causal estimand with uncertainty quantification.

    Attributes
    ----------
    estimand : str
        Name of the target estimand, e.g. ``"ATE"``, ``"ATT"``, ``"CATE"``.
    estimate : float
        Point estimate.
    method : str
        Estimator identifier, e.g. ``"ipw-hajek"``, ``"aipw"``.
    se : float or None
        Standard error, if available.
    alpha : float
        Significance level used for confidence intervals (default 0.05).
    n : int or None
        Sample size used for estimation.
    detail : dict
        Estimator-specific diagnostics (propensity overlap, weights, etc.).
    """

    estimand: str
    estimate: float
    method: str
    se: Optional[float] = None
    alpha: float = 0.05
    n: Optional[int] = None
    detail: Dict[str, Any] = field(default_factory=dict)

    # -- derived quantities -------------------------------------------------
    @property
    def z(self) -> Optional[float]:
        if self.se is None or self.se <= 0:
            return None
        return float(self.estimate / self.se)

    @property
    def p_value(self) -> Optional[float]:
        z = self.z
        if z is None:
            return None
        return float(2.0 * stats.norm.sf(abs(z)))

    @property
    def critical_value(self) -> float:
        return float(stats.norm.ppf(1.0 - self.alpha / 2.0))

    @property
    def ci(self) -> Optional[Tuple[float, float]]:
        if self.se is None:
            return None
        half = self.critical_value * self.se
        return (float(self.estimate - half), float(self.estimate + half))

    @property
    def ci_low(self) -> Optional[float]:
        return None if self.ci is None else self.ci[0]

    @property
    def ci_high(self) -> Optional[float]:
        return None if self.ci is None else self.ci[1]

    @property
    def significant(self) -> bool:
        p = self.p_value
        return bool(p is not None and p < self.alpha)

    # -- presentation -------------------------------------------------------
    def summary(self) -> str:
        lines = [f"{self.estimand} ({self.method}) = {self.estimate:.4f}"]
        if self.se is not None:
            lo, hi = self.ci  # type: ignore[misc]
            lines.append(
                f"  SE = {self.se:.4f} | {100 * (1 - self.alpha):.0f}% CI = [{lo:.4f}, {hi:.4f}]"
                f" | z = {self.z:.3f} | p = {self.p_value:.4g}"
            )
        if self.n is not None:
            lines.append(f"  n = {self.n}")
        for key in sorted(self.detail):
            val = self.detail[key]
            if isinstance(val, float):
                lines.append(f"  {key} = {val:.4f}")
            elif isinstance(val, (int, str, bool)):
                lines.append(f"  {key} = {val}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["p_value"] = self.p_value
        out["z"] = self.z
        out["ci"] = list(self.ci) if self.ci is not None else None
        return out

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        se = "" if self.se is None else f", se={self.se:.4f}"
        return f"CausalEstimate({self.estimand}={self.estimate:.4f}{se}, method='{self.method}')"


def bootstrap_se(
    statistic: Callable[[np.ndarray], float],
    n: int,
    n_boot: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> Tuple[float, float, np.ndarray]:
    """Non-parametric bootstrap standard error for a statistic over indices ``0..n-1``.

    Parameters
    ----------
    statistic : callable
        Receives an integer index array (with replacement) and returns a float.
    n : int
        Number of observations to resample from.
    n_boot : int
        Number of bootstrap replications.
    seed : int
        Seed for the resampling RNG (reproducibility).

    Returns
    -------
    se : float
    estimate : float
        Statistic evaluated on the full sample.
    samples : ndarray
        Bootstrap replicates.
    """
    if n_boot < 2:
        raise ValueError("n_boot must be >= 2")
    rng = np.random.default_rng(seed)
    idx_full = np.arange(n)
    point = float(statistic(idx_full))
    reps = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        reps[b] = float(statistic(idx))
    se = float(np.std(reps, ddof=1))
    return se, point, reps
