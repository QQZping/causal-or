"""Doubly robust estimation: augmented IPW (AIPW) with optional cross-fitting."""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np

from .base import CausalEstimate, check_inputs
from .outcome import make_model
from .propensity import PropensityModel, clip_propensity, effective_sample_size, overlap_summary


def _fit_outcome_models(model_spec, X, T, y, mask_train=None):
    """Fit m1 on treated and m0 on controls; return fitted models."""
    if mask_train is None:
        mask_train = np.ones(len(T), dtype=bool)
    m1 = make_model(model_spec)
    m0 = make_model(model_spec)
    tr = mask_train & (T == 1)
    co = mask_train & (T == 0)
    m1.fit(X[tr], y[tr])
    m0.fit(X[co], y[co])
    return m1, m0


def _predict(model, X) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float).reshape(-1)


class AIPWEstimator:
    """Augmented inverse-probability-weighted (doubly robust) estimator.

    ATE score: ``m1 - m0 + T (y - m1) / e - (1 - T)(y - m0) / (1 - e)``.

    ATT score: ``(T (y - m0) - (1 - T) e (y - m0) / (1 - e)) / P(T = 1)`` using only the
    control outcome model, which is the efficient DR form for the ATT.

    With ``n_folds > 1`` the nuisances are cross-fitted: each fold's propensity and
    outcome predictions come from models trained on the other folds, which removes the
    own-observation bias that plagues in-sample plug-in scores.
    """

    def __init__(
        self,
        estimand: str = "ATE",
        outcome_model: Any = None,
        trim: float = 0.01,
        n_folds: int = 0,
        alpha: float = 0.05,
    ):
        if estimand not in ("ATE", "ATT"):
            raise ValueError("estimand must be 'ATE' or 'ATT'")
        if not (0.0 <= trim < 0.5):
            raise ValueError("trim must lie in [0, 0.5)")
        if n_folds < 0:
            raise ValueError("n_folds must be >= 0")
        self.estimand = estimand
        self.outcome_model = outcome_model
        self.trim = float(trim)
        self.n_folds = int(n_folds)
        self.alpha = float(alpha)

    # -- nuisance estimation ------------------------------------------------
    def _nuisances(self, X, T, y):
        n = len(T)
        k = self.n_folds
        if k <= 1:
            e = PropensityModel().fit(X, T).predict_proba(X)
            if self.trim > 0:
                e = clip_propensity(e, self.trim, 1.0 - self.trim)
            m1_model, m0_model = _fit_outcome_models(self.outcome_model, X, T, y)
            m1 = _predict(m1_model, X)
            m0 = _predict(m0_model, X)
            return e, m1, m0, {"cross_fit": False}
        rng = np.random.default_rng(12345)
        folds = np.array_split(rng.permutation(n), k)
        e = np.empty(n)
        m1 = np.empty(n)
        m0 = np.empty(n)
        for idx in folds:
            mask_test = np.zeros(n, dtype=bool)
            mask_test[idx] = True
            tr = ~mask_test
            # guard against a fold/training split without both arms
            if len(np.unique(T[tr])) < 2:
                e[idx] = float(np.mean(T))
                m1[idx] = float(np.mean(y[T == 1])) if np.any(T == 1) else float(np.mean(y))
                m0[idx] = float(np.mean(y[T == 0])) if np.any(T == 0) else float(np.mean(y))
                continue
            ps = PropensityModel().fit(X[tr], T[tr])
            e_fold = ps.predict_proba(X[idx])
            if self.trim > 0:
                e_fold = clip_propensity(e_fold, self.trim, 1.0 - self.trim)
            e[idx] = e_fold
            m1_fold, m0_fold = _fit_outcome_models(self.outcome_model, X, T, y, mask_train=tr)
            m1[idx] = _predict(m1_fold, X[idx])
            m0[idx] = _predict(m0_fold, X[idx])
        return e, m1, m0, {"cross_fit": True, "n_folds": k}

    def fit(self, X: Any, T: Any, y: Any) -> "AIPWEstimator":
        X, T, y = check_inputs(X, T, y)
        n = X.shape[0]
        e, m1, m0, info = self._nuisances(X, T, y)
        self.propensity_ = e
        self.mu1_ = m1
        self.mu0_ = m0
        self.overlap_ = overlap_summary(e, T)
        if self.estimand == "ATE":
            psi = m1 - m0 + T * (y - m1) / e - (1.0 - T) * (y - m0) / (1.0 - e)
        else:
            p = float(np.mean(T))
            psi = (T * (y - m0) - (1.0 - T) * e * (y - m0) / (1.0 - e)) / p
        theta = float(np.mean(psi))
        se = float(np.std(psi, ddof=1) / np.sqrt(n))
        detail = {
            "outcome_model": type(make_model(self.outcome_model)).__name__,
            "trim": self.trim,
            "ess_treated": effective_sample_size(T / e),
            "ess_control": effective_sample_size((1.0 - T) / (1.0 - e)),
            **info,
            **self.overlap_,
        }
        self.estimate_ = CausalEstimate(
            estimand=self.estimand,
            estimate=theta,
            method="aipw" + ("-crossfit" if info["cross_fit"] else ""),
            se=se,
            alpha=self.alpha,
            n=n,
            detail=detail,
        )
        return self

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()


def naive_difference(T: Any, y: Any) -> CausalEstimate:
    """Unadjusted difference in means (the benchmark every estimator should beat)."""
    T = np.asarray(T, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if T.shape != y.shape:
        raise ValueError("T and y must have the same length")
    m1 = y[T == 1]
    m0 = y[T == 0]
    if m1.size < 2 or m0.size < 2:
        raise ValueError("need at least two observations per arm")
    theta = float(m1.mean() - m0.mean())
    se = float(np.sqrt(m1.var(ddof=1) / m1.size + m0.var(ddof=1) / m0.size))
    return CausalEstimate("ATE", theta, "difference-in-means", se=se, n=int(T.size))
