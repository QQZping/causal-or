"""Continuous-treatment dose-response estimation with the generalized propensity score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass
class DoseResponseResult:
    grid: np.ndarray
    response: np.ndarray
    se: np.ndarray
    slope: float
    se_slope: float
    sigma_treatment: float
    n: int
    alpha: float = 0.05
    clip: Optional[float] = None
    t_degree: int = 1

    def summary(self) -> str:
        r0, r1 = float(self.response[0]), float(self.response[-1])
        return (
            f"GPS dose-response: n={self.n}, grid [{self.grid[0]:.3f}, {self.grid[-1]:.3f}], "
            f"mu(t) {r0:.3f} -> {r1:.3f}; curve slope={self.slope:.4f} (SE {self.se_slope:.4f})"
        )


class GPSDoseResponse:
    """Augmented-IPW dose-response estimator for a continuous treatment.

    Treatment model: ``T = X gamma + eps``, ``eps ~ N(0, sigma^2)``. The generalized
    propensity score (GPS) is ``r(t | x) = phi((t - x gamma)/sigma) / sigma``.

    1. Outcome model ``m(t, x) = E[Y | T = t, X = x]`` is fitted by OLS with a polynomial
       of degree ``t_degree`` in ``t`` plus covariates ``X`` and, when
       ``interactions=True``, interactions between ``t`` and ``X``.
    2. For each grid dose ``t`` the augmented score is

       ```
       mu(t) = (1/n) sum_i [ m(t, x_i) + (y_i - m(T_i, x_i)) * r(t | x_i) / r(T_i | x_i) ]
       ```

       which is consistent when the outcome model is correctly specified and has a
       mean-zero correction term when the GPS ratio is right (the residual term integrates
       to zero against the GPS weighting). Standard errors are the empirical standard
       deviation of the per-unit scores divided by ``sqrt(n)``.

    The curve is the primary object; ``slope`` summarises it by weighted least squares
    (weights ``1 / se(t)^2``) and ``clip`` optionally bounds the GPS density ratio for
    positivity problems.
    """

    def __init__(self, alpha: float = 0.05, clip: Optional[float] = None, t_degree: int = 1,
                 interactions: bool = True):
        if clip is not None and clip <= 0:
            raise ValueError("clip must be positive or None")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if t_degree < 1:
            raise ValueError("t_degree must be >= 1")
        self.alpha = float(alpha)
        self.clip = clip
        self.t_degree = int(t_degree)
        self.interactions = bool(interactions)

    def _design(self, t: np.ndarray, X: np.ndarray) -> np.ndarray:
        cols = [np.ones(t.size)]
        for k in range(1, self.t_degree + 1):
            cols.append(t ** k)
        if X.shape[1]:
            cols.append(X)
            if self.interactions:
                for k in range(1, self.t_degree + 1):
                    cols.append((t ** k)[:, None] * X)
        return np.column_stack(cols)

    def fit(self, X: Any, T: Any, y: Any, grid: Optional[Any] = None, n_grid: int = 19) -> "GPSDoseResponse":
        t = np.asarray(T, dtype=float).reshape(-1)
        yv = np.asarray(y, dtype=float).reshape(-1)
        n = t.size
        if yv.size != n:
            raise ValueError("T and y must have the same length")
        if n < 20:
            raise ValueError("need at least 20 observations")
        if X is None:
            Xa = np.zeros((n, 0))
        else:
            Xa = np.asarray(X, dtype=float)
            if Xa.ndim == 1:
                Xa = Xa.reshape(-1, 1)
            if Xa.shape[0] != n:
                raise ValueError("X must have one row per observation")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(yv)) and np.all(np.isfinite(Xa))):
            raise ValueError("inputs must be finite")
        if float(np.std(t)) < 1e-12:
            raise ValueError("treatment has no variance; cannot estimate a dose-response")
        # --- treatment (GPS) model -------------------------------------------
        D = np.column_stack([np.ones(n), Xa]) if Xa.shape[1] else np.ones((n, 1))
        gamma = np.linalg.lstsq(D, t, rcond=None)[0]
        mu_t = D @ gamma
        resid_t = t - mu_t
        dof = max(n - D.shape[1], 1)
        sigma = float(np.sqrt(max(float(resid_t @ resid_t) / dof, 1e-12)))
        log_gps_at_t = -0.5 * ((t - mu_t) / sigma) ** 2 - np.log(sigma * np.sqrt(2 * np.pi))
        # --- outcome model m(t, x) --------------------------------------------
        Dy = self._design(t, Xa)
        beta = np.linalg.lstsq(Dy, yv, rcond=None)[0]
        fitted = Dy @ beta
        resid_y = yv - fitted
        # --- grid ---------------------------------------------------------------
        if grid is None:
            g = np.unique(np.quantile(t, np.linspace(0.05, 0.95, n_grid)))
        else:
            g = np.unique(np.asarray(grid, dtype=float).reshape(-1))
        if g.size < 2:
            raise ValueError("grid must contain at least two distinct points")
        response = np.empty(g.size)
        se = np.empty(g.size)
        for k, tk in enumerate(g):
            m_k = self._design(np.full(n, tk), Xa) @ beta
            log_gps_tk = -0.5 * ((tk - mu_t) / sigma) ** 2 - np.log(sigma * np.sqrt(2 * np.pi))
            ratio = np.exp(log_gps_tk - log_gps_at_t)
            if self.clip is not None:
                ratio = np.clip(ratio, 1.0 / self.clip, self.clip)
            score = m_k + resid_y * ratio
            response[k] = float(np.mean(score))
            se[k] = float(np.std(score, ddof=1) / np.sqrt(n))
        # summary slope: weighted least-squares fit of the estimated curve
        w_grid = 1.0 / np.maximum(se ** 2, 1e-12)
        gbar = float(np.sum(w_grid * g) / np.sum(w_grid))
        rbar = float(np.sum(w_grid * response) / np.sum(w_grid))
        sxx = float(np.sum(w_grid * (g - gbar) ** 2))
        if sxx <= 1e-12:
            raise ValueError("grid has no spread; cannot summarise a dose-response slope")
        slope = float(np.sum(w_grid * (g - gbar) * (response - rbar)) / sxx)
        se_slope = float(1.0 / np.sqrt(sxx))
        self.result_ = DoseResponseResult(
            grid=g, response=response, se=se, slope=slope, se_slope=se_slope,
            sigma_treatment=sigma, n=int(n), alpha=self.alpha, clip=self.clip, t_degree=self.t_degree,
        )
        self.gamma_ = gamma
        self.beta_ = beta
        self.sigma_ = sigma
        return self

    def estimate(self) -> DoseResponseResult:
        if not hasattr(self, "result_"):
            raise RuntimeError("call fit() before estimate()")
        return self.result_

    def predict(self, t: Any) -> np.ndarray:
        """Interpolate the estimated dose-response at arbitrary dose values."""
        res = self.estimate()
        return np.interp(np.asarray(t, dtype=float), res.grid, res.response)

    def summary(self) -> str:
        return self.estimate().summary()
