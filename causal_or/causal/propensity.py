"""Propensity score estimation, inverse-probability weighting and overlap diagnostics."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import stats

from .base import CausalEstimate, add_intercept, as_2d, check_inputs

_EPS = 1e-6


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def clip_propensity(e: np.ndarray, lo: float = 0.01, hi: float = 0.99) -> np.ndarray:
    """Clip propensity scores to ``[lo, hi]`` to bound the IPW weights (Crump-style trimming)."""
    if not (0.0 < lo < hi < 1.0):
        raise ValueError("require 0 < lo < hi < 1")
    return np.clip(np.asarray(e, dtype=float), lo, hi)


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum(w^2)`` of a non-negative weight vector."""
    w = np.asarray(weights, dtype=float).reshape(-1)
    denom = float(np.sum(w * w))
    if denom <= 0:
        return 0.0
    return float(np.sum(w) ** 2 / denom)


def _rank_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC of ``scores`` for discriminating ``labels == 1`` (Mann-Whitney U)."""
    n1 = int(np.sum(labels == 1))
    n0 = int(np.sum(labels == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(scores)
    return float((np.sum(ranks[labels == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def overlap_summary(e: np.ndarray, T: np.ndarray) -> Dict[str, Any]:
    """Summarise covariate overlap between treated and control groups on the propensity scale."""
    e = np.asarray(e, dtype=float).reshape(-1)
    T = np.asarray(T, dtype=float).reshape(-1)
    return {
        "ps_min": float(np.min(e)),
        "ps_max": float(np.max(e)),
        "ps_mean_treated": float(np.mean(e[T == 1])),
        "ps_mean_control": float(np.mean(e[T == 0])),
        "share_0.1_0.9": float(np.mean((e > 0.1) & (e < 0.9))),
        "share_0.05_0.95": float(np.mean((e > 0.05) & (e < 0.95))),
        "auc": _rank_auc(e, T),
    }


class PropensityModel:
    """Logistic regression propensity model fitted by Newton-Raphson (IRLS).

    A tiny ridge penalty on the slopes keeps the Hessian invertible under
    quasi-complete separation without materially shrinking well-identified models.
    """

    def __init__(self, max_iter: int = 100, tol: float = 1e-9, ridge: float = 1e-8):
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.ridge = float(ridge)

    def fit(self, X: Any, T: Any) -> "PropensityModel":
        X = as_2d(X)
        T = np.asarray(T, dtype=float).reshape(-1)
        if X.shape[0] != T.shape[0]:
            raise ValueError("X and T length mismatch")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(T))):
            raise ValueError("X and T must be finite")
        uniq = np.unique(T)
        if not set(uniq.tolist()).issubset({0.0, 1.0}):
            raise ValueError("treatment must be binary 0/1")
        if uniq.size < 2:
            raise ValueError("treatment must contain both 0 and 1")
        Xd = add_intercept(X)
        n, k = Xd.shape
        beta = np.zeros(k, dtype=float)
        beta[0] = np.log((T.mean() + _EPS) / (1.0 - T.mean() + _EPS))
        reg = np.eye(k) * self.ridge
        reg[0, 0] = 0.0
        self.n_iter_ = 0
        for it in range(1, self.max_iter + 1):
            eta = Xd @ beta
            mu = _sigmoid(eta)
            w = mu * (1.0 - mu) + 1e-12
            grad = Xd.T @ (T - mu) - reg @ beta
            H = (Xd * w[:, None]).T @ Xd + reg + 1e-10 * np.eye(k)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:  # pragma: no cover - extremely ill-conditioned
                step = np.linalg.lstsq(H, grad, rcond=None)[0]
            beta = beta + step
            self.n_iter_ = it
            if float(np.max(np.abs(step))) < self.tol:
                break
        self.coef_ = beta[1:].copy()
        self.intercept_ = float(beta[0])
        self.converged_ = self.n_iter_ < self.max_iter
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        X = as_2d(X)
        return self.intercept_ + X @ self.coef_

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return ``P(T=1 | X)`` clipped away from 0 and 1 for numerical safety."""
        e = _sigmoid(self.decision_function(X))
        return np.clip(e, _EPS, 1.0 - _EPS)

    def summary(self) -> str:
        return (
            f"PropensityModel(intercept={self.intercept_:.4f}, "
            f"||coef||={float(np.linalg.norm(self.coef_)):.4f}, n_iter={self.n_iter_})"
        )


class IPWEstimator:
    """Inverse-probability-weighted estimator of the ATE or ATT.

    With ``normalize=True`` (Hajek estimator) the weights in each arm are scaled to sum
    to one, which is more stable when propensity scores approach 0 or 1. Standard errors
    come from the influence function of the (normalised) weighted mean difference,
    treating the estimated propensity score as fixed (the usual IPW variance estimator).
    """

    def __init__(
        self,
        estimand: str = "ATE",
        trim: float = 0.01,
        normalize: bool = True,
        alpha: float = 0.05,
    ):
        if estimand not in ("ATE", "ATT"):
            raise ValueError("estimand must be 'ATE' or 'ATT'")
        if not (0.0 <= trim < 0.5):
            raise ValueError("trim must lie in [0, 0.5)")
        self.estimand = estimand
        self.trim = float(trim)
        self.normalize = bool(normalize)
        self.alpha = float(alpha)

    # -- internals ----------------------------------------------------------
    def _weights(self, e: np.ndarray, T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.estimand == "ATE":
            w1 = T / e
            w0 = (1.0 - T) / (1.0 - e)
        else:  # ATT
            w1 = T.copy()
            w0 = (1.0 - T) * e / (1.0 - e)
        return w1, w0

    def fit(self, X: Any, T: Any, y: Any) -> "IPWEstimator":
        X, T, y = check_inputs(X, T, y)
        self.n_ = X.shape[0]
        self.ps_ = PropensityModel().fit(X, T)
        e_raw = self.ps_.predict_proba(X)
        if self.trim > 0:
            e = clip_propensity(e_raw, self.trim, 1.0 - self.trim)
        else:
            e = e_raw
        self.propensity_ = e
        self.overlap_ = overlap_summary(e, T)
        w1, w0 = self._weights(e, T)
        self.weights_treated_ = w1
        self.weights_control_ = w0
        p = float(np.mean(T))

        if self.normalize:
            s1, s0 = float(np.sum(w1)), float(np.sum(w0))
            if s1 <= 0 or s0 <= 0:
                raise ValueError("no effective observations in one arm after weighting")
            mu1 = float(np.sum(w1 * y) / s1)
            mu0 = float(np.sum(w0 * y) / s0)
            if self.estimand == "ATE":
                if1 = w1 * (y - mu1) / (s1 / self.n_)
                if0 = w0 * (y - mu0) / (s0 / self.n_)
            else:
                # mu1 is a simple mean over the treated, mu0 a weighted control mean
                if1 = T * (y - mu1) / p
                if0 = w0 * (y - mu0) / (s0 / self.n_)
            infl = if1 - if0
            theta = mu1 - mu0
            se = float(np.std(infl, ddof=1) / np.sqrt(self.n_))
            method = f"ipw-hajek-{self.estimand.lower()}"
        else:
            if self.estimand == "ATE":
                score = w1 * y - w0 * y
                theta = float(np.mean(score))
                infl = score - theta
                se = float(np.std(infl, ddof=1) / np.sqrt(self.n_))
            else:
                u = T * y - w0 * y
                theta = float(np.mean(u) / p)
                infl = (u - theta * T) / p
                se = float(np.std(infl, ddof=1) / np.sqrt(self.n_))
            method = f"ipw-ht-{self.estimand.lower()}"

        self.estimate_ = CausalEstimate(
            estimand=self.estimand,
            estimate=theta,
            method=method,
            se=se,
            alpha=self.alpha,
            n=self.n_,
            detail={
                "trim": self.trim,
                "normalize": self.normalize,
                "ess_treated": effective_sample_size(w1),
                "ess_control": effective_sample_size(w0),
                **self.overlap_,
            },
        )
        return self

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()
