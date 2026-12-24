"""Double/debiased machine learning (DML) for partially linear models."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .base import CausalEstimate, as_2d, check_inputs
from .outcome import make_model


def _cross_fit_residuals(X: np.ndarray, target: np.ndarray, model_spec: Any, n_folds: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return cross-fitted predictions and residuals for ``target ~ X``."""
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)
    pred = np.empty(n, dtype=float)
    for idx in folds:
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        tr = ~mask
        m = make_model(model_spec)
        m.fit(X[tr], target[tr])
        pred[idx] = np.asarray(m.predict(X[idx]), dtype=float).reshape(-1)
    return pred, target - pred


class DoubleMLPLR:
    """Partially linear regression model

        y = theta * T + g(X) + eps,      E[eps | T, X] = 0
        T = m(X) + v,                    E[v | X] = 0

    estimated with Neyman-orthogonal scores and cross-fitting (Chernozhukov et al., 2018).
    ``T`` may be continuous (a dose, a price, an intensity) or binary. The nuisance
    functions ``g`` and ``m`` are learned by arbitrary regressors; residuals
    ``y~ = y - g_hat(X)`` and ``T~ = T - m_hat(X)`` are obtained out-of-fold, and

        theta_hat = sum(T~ y~) / sum(T~^2),
        se(theta_hat) = sqrt( mean((y~ - theta_hat T~)^2) / sum(T~^2) ).

    Nuisance learners that are consistent at slower-than-n^(1/4) rates still yield a
    root-n consistent, asymptotically normal and centred estimator.
    """

    def __init__(
        self,
        model: Any = None,
        n_folds: int = 5,
        alpha: float = 0.05,
        clip: Optional[float] = None,
        seed: int = 0,
    ):
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2 for cross-fitting")
        if clip is not None and clip <= 0:
            raise ValueError("clip must be positive or None")
        self.model = model
        self.n_folds = int(n_folds)
        self.alpha = float(alpha)
        self.clip = clip
        self.seed = int(seed)

    def fit(self, X: Any, T: Any, y: Any) -> "DoubleMLPLR":
        X, T, y = check_inputs(X, T, y, require_binary=False)
        n, p = X.shape
        if self.n_folds > n:
            raise ValueError("n_folds cannot exceed the sample size")
        t_pred, t_res = _cross_fit_residuals(X, T, self.model, self.n_folds, self.seed + 1)
        y_pred, y_res = _cross_fit_residuals(X, y, self.model, self.n_folds, self.seed + 2)
        if self.clip is not None:
            t_res = np.clip(t_res, -self.clip, self.clip)
            y_res = np.clip(y_res, -self.clip, self.clip)
        denom = float(t_res @ t_res)
        if denom <= 1e-12:
            raise ValueError("treatment residual has (near) zero variance; cannot identify theta")
        theta = float(t_res @ y_res / denom)
        eps_res = y_res - theta * t_res
        sigma2 = float(np.mean(eps_res ** 2))
        se = float(np.sqrt(sigma2 / denom))
        # first-stage partial R^2 diagnostics: variance explained by the learner
        r2_t = 1.0 - float(np.mean(t_res ** 2) / np.var(T))
        r2_y = 1.0 - float(np.mean(y_res ** 2) / np.var(y))
        self.residuals_ = (t_res, y_res)
        self.theta_ = theta
        self.estimate_ = CausalEstimate(
            estimand="ATE",
            estimate=theta,
            method="dml-plr",
            se=se,
            alpha=self.alpha,
            n=int(n),
            detail={
                "n_folds": self.n_folds,
                "model": type(make_model(self.model)).__name__,
                "partial_r2_t": r2_t,
                "partial_r2_y": r2_y,
                "sigma": float(np.sqrt(sigma2)),
            },
        )
        return self

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()
