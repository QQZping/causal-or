"""Outcome-regression estimators: OLS with robust errors, g-computation and meta-learners."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from .base import CausalEstimate, add_intercept, as_2d, check_inputs
from .propensity import PropensityModel


# ---------------------------------------------------------------------------
# Linear algebra helpers
# ---------------------------------------------------------------------------
@dataclass
class OLSResult:
    """Result of an ordinary least squares fit with HC1 heteroskedasticity-robust errors."""

    coef: np.ndarray
    se: np.ndarray
    cov: np.ndarray
    resid: np.ndarray
    fitted: np.ndarray
    n: int
    k: int
    r2: float
    has_intercept: bool = True

    def summary(self, names: Optional[list] = None) -> str:
        lines = ["OLS fit (HC1 robust SE)"]
        for i, (b, s) in enumerate(zip(self.coef, self.se)):
            label = names[i] if names is not None and i < len(names) else f"b{i}"
            t = b / s if s > 0 else float("nan")
            lines.append(f"  {label:>12s}: {b: .5f}  (se {s:.5f}, t {t: .2f})")
        lines.append(f"  n = {self.n}, k = {self.k}, R2 = {self.r2:.4f}")
        return "\n".join(lines)


def ols_fit(X: Any, y: Any, robust: bool = True, add_const: bool = True) -> OLSResult:
    """Fit ``y = X b + e`` by least squares.

    With ``robust=True`` the covariance matrix is the HC1 sandwich estimator
    ``(X'X)^-1 (sum_i e_i^2 x_i x_i') (X'X)^-1 * n/(n-k)``, which is what the
    regression-adjustment standard errors in this package rely on.
    """
    Xd = as_2d(X)
    if add_const:
        Xd = add_intercept(Xd)
    y = np.asarray(y, dtype=float).reshape(-1)
    n, k = Xd.shape
    if n != y.shape[0]:
        raise ValueError("X and y length mismatch")
    if n <= k:
        raise ValueError("need more observations than parameters")
    xtx_inv = np.linalg.pinv(Xd.T @ Xd)
    coef = xtx_inv @ (Xd.T @ y)
    fitted = Xd @ coef
    resid = y - fitted
    rss = float(resid @ resid)
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")
    if robust:
        xe = Xd * resid[:, None]
        meat = xe.T @ xe
        cov = xtx_inv @ meat @ xtx_inv * (n / max(n - k, 1))
    else:
        sigma2 = rss / max(n - k, 1)
        cov = xtx_inv * sigma2
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return OLSResult(coef=coef, se=se, cov=cov, resid=resid, fitted=fitted, n=n, k=k, r2=r2, has_intercept=add_const)


class RidgeRegressor:
    """Closed-form ridge regression with an unpenalised intercept."""

    def __init__(self, alpha: float = 1.0):
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.alpha = float(alpha)

    def fit(self, X: Any, y: Any) -> "RidgeRegressor":
        X = as_2d(X)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y length mismatch")
        self.x_mean_ = X.mean(axis=0)
        self.y_mean_ = float(y.mean())
        Xc = X - self.x_mean_
        yc = y - self.y_mean_
        p = Xc.shape[1]
        A = Xc.T @ Xc + self.alpha * np.eye(p)
        b = Xc.T @ yc
        try:
            self.coef_ = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.lstsq(A, b, rcond=None)[0]
        self.intercept_ = self.y_mean_ - float(self.x_mean_ @ self.coef_)
        return self

    def predict(self, X: Any) -> np.ndarray:
        X = as_2d(X)
        return self.intercept_ + X @ self.coef_


def _clone_model(model: Any) -> Any:
    """Clone an sklearn-style estimator without requiring scikit-learn."""
    if hasattr(model, "get_params") and hasattr(model, "set_params"):
        try:
            return model.__class__(**model.get_params())
        except Exception:  # pragma: no cover - exotic estimators
            pass
    return copy.deepcopy(model)


def make_model(model: Any = None) -> Any:
    """Resolve the ``model`` argument accepted by the meta-learners.

    ``None`` or ``"ridge"`` -> :class:`RidgeRegressor` with alpha=1.0;
    ``"ols"`` -> :class:`RidgeRegressor` with alpha=0.0;
    a string other than those raises; an estimator instance or factory callable is
    used (cloned) as-is.
    """
    if model is None or model == "ridge":
        return RidgeRegressor(alpha=1.0)
    if model == "ols":
        return RidgeRegressor(alpha=0.0)
    if isinstance(model, str):
        raise ValueError(f"unknown model specification '{model}'")
    return _clone_model(model)


def _fit_predict(model: Any, X: np.ndarray, y: np.ndarray) -> Any:
    m = make_model(model)
    m.fit(X, y)
    return m


def _predict(model: Any, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float).reshape(-1)


# ---------------------------------------------------------------------------
# Regression adjustment (g-computation)
# ---------------------------------------------------------------------------
class RegressionAdjustment:
    """Parametric g-computation / regression adjustment estimator.

    With ``interactions=False`` the model is ``y = a + b T + X g + e`` and the ATE equals
    ``b``. With ``interactions=True`` treatment is interacted with every covariate, so the
    plug-in ATE is ``b + mean(X) @ g_TX`` with a delta-method standard error.
    """

    def __init__(self, interactions: bool = False, alpha: float = 0.05):
        self.interactions = bool(interactions)
        self.alpha = float(alpha)

    def _design(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        cols = [np.ones(len(T)), T, X]
        if self.interactions:
            cols.append(X * T[:, None])
        return np.column_stack(cols)

    def fit(self, X: Any, T: Any, y: Any) -> "RegressionAdjustment":
        X, T, y = check_inputs(X, T, y)
        self.X_ = X
        self.p_ = X.shape[1]
        D = self._design(X, T)
        self.ols_ = ols_fit(D, y, robust=True, add_const=False)
        names = ["intercept", "T"] + [f"x{j}" for j in range(self.p_)]
        if self.interactions:
            names += [f"T*x{j}" for j in range(self.p_)]
        self.names_ = names
        # plug-in ATE and its gradient with respect to the coefficient vector
        D1 = self._design(X, np.ones(len(T)))
        D0 = self._design(X, np.zeros(len(T)))
        diff = D1 - D0  # row i: effect of switching T 0->1 for covariate profile x_i
        grad = diff.mean(axis=0)
        theta = float(grad @ self.ols_.coef)
        var = float(grad @ self.ols_.cov @ grad)
        se = float(np.sqrt(max(var, 0.0)))
        self.estimate_ = CausalEstimate(
            estimand="ATE",
            estimate=theta,
            method="regression-adjustment" + ("-interacted" if self.interactions else ""),
            se=se,
            alpha=self.alpha,
            n=int(len(T)),
            detail={"coef_T": float(self.ols_.coef[1]), "r2": float(self.ols_.r2)},
        )
        return self

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()


# ---------------------------------------------------------------------------
# Meta-learners for heterogeneous treatment effects
# ---------------------------------------------------------------------------
class TLearner:
    """T-learner: fit separate outcome models in each arm, ``tau(x) = mu1(x) - mu0(x)``."""

    def __init__(self, model: Any = None, alpha: float = 0.05):
        self.model = model
        self.alpha = float(alpha)

    def fit(self, X: Any, T: Any, y: Any) -> "TLearner":
        X, T, y = check_inputs(X, T, y)
        self.X_ = X
        mask1, mask0 = T == 1, T == 0
        self.model_treated_ = _fit_predict(self.model, X[mask1], y[mask1])
        self.model_control_ = _fit_predict(self.model, X[mask0], y[mask0])
        tau = self._tau(X)
        self.tau_hat_ = tau
        theta = float(np.mean(tau))
        # plug-in variance: spread of the estimated individual effects / sqrt(n)
        se = float(np.std(tau, ddof=1) / np.sqrt(len(T)))
        self.estimate_ = CausalEstimate(
            estimand="ATE",
            estimate=theta,
            method="t-learner",
            se=se,
            alpha=self.alpha,
            n=int(len(T)),
            detail={"cate_sd": float(np.std(tau, ddof=1)), "model": type(self.model_treated_).__name__},
        )
        return self

    def _tau(self, X: np.ndarray) -> np.ndarray:
        return _predict(self.model_treated_, X) - _predict(self.model_control_, X)

    def predict_cate(self, X: Any) -> np.ndarray:
        return self._tau(as_2d(X))

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()


class SLearner:
    """S-learner: single outcome model with treatment as an extra feature.

    With the default linear specification ``y = a + b T + X g + e``, the CATE is constant
    and equals the coefficient on ``T`` (analytic OLS standard error). With a non-linear
    base model the CATE is ``f(x, 1) - f(x, 0)`` and the reported SE is the plug-in
    standard deviation over the sample.
    """

    def __init__(self, model: Any = None, alpha: float = 0.05):
        self.model = model
        self.alpha = float(alpha)
        self._linear = model is None or (isinstance(model, str) and model in ("ols", "ridge"))

    def fit(self, X: Any, T: Any, y: Any) -> "SLearner":
        X, T, y = check_inputs(X, T, y)
        self.X_ = X
        D = np.column_stack([T, X])
        if self._linear:
            self.ols_ = ols_fit(D, y, robust=True, add_const=True)
            # ols adds the intercept: columns are [1, T, X]
            self.beta_ = self.ols_.coef
            theta = float(self.beta_[1])
            se = float(self.ols_.se[1])
            tau = np.full(len(T), theta)
            self.model_fitted_ = None
            method = "s-learner-linear"
        else:
            D_aug = np.column_stack([T, X])
            self.model_fitted_ = _fit_predict(self.model, D_aug, y)
            tau = self.predict_cate(X)
            theta = float(np.mean(tau))
            se = float(np.std(tau, ddof=1) / np.sqrt(len(T)))
            method = "s-learner"
        self.tau_hat_ = tau
        self.estimate_ = CausalEstimate(
            estimand="ATE",
            estimate=theta,
            method=method,
            se=se,
            alpha=self.alpha,
            n=int(len(T)),
            detail={"cate_sd": float(np.std(tau, ddof=1))},
        )
        return self

    def predict_cate(self, X: Any) -> np.ndarray:
        X = as_2d(X)
        if self._linear:
            return np.full(X.shape[0], float(self.beta_[1]))
        n = X.shape[0]
        X1 = np.column_stack([np.ones(n), X])
        X0 = np.column_stack([np.zeros(n), X])
        return _predict(self.model_fitted_, X1) - _predict(self.model_fitted_, X0)

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()


class XLearner:
    """X-learner (Kuenzel et al., 2019) for heterogeneous treatment effects.

    1. Fit arm-specific outcome models ``mu1``, ``mu0`` (T-learner step).
    2. Impute individual effects ``D1 = y - mu0(x)`` on treated and ``D0 = mu1(x) - y`` on controls.
    3. Fit two CATE regressors ``tau1`` (treated) and ``tau0`` (control).
    4. Combine with propensity weights: ``tau(x) = e(x) tau0(x) + (1 - e(x)) tau1(x)``.
    """

    def __init__(self, model: Any = None, alpha: float = 0.05):
        self.model = model
        self.alpha = float(alpha)

    def fit(self, X: Any, T: Any, y: Any) -> "XLearner":
        X, T, y = check_inputs(X, T, y)
        self.X_ = X
        m, m0 = T == 1, T == 0
        mu1 = _fit_predict(self.model, X[m], y[m])
        mu0 = _fit_predict(self.model, X[m0], y[m0])
        d1 = y[m] - _predict(mu0, X[m])
        d0 = _predict(mu1, X[m0]) - y[m0]
        self.tau1_ = _fit_predict(self.model, X[m], d1)
        self.tau0_ = _fit_predict(self.model, X[m0], d0)
        self.propensity_model_ = PropensityModel().fit(X, T)
        prop = self.propensity_model_.predict_proba(X)
        tau = prop * _predict(self.tau0_, X) + (1.0 - prop) * _predict(self.tau1_, X)
        self.tau_hat_ = tau
        theta = float(np.mean(tau))
        se = float(np.std(tau, ddof=1) / np.sqrt(len(T)))
        self.estimate_ = CausalEstimate(
            estimand="ATE",
            estimate=theta,
            method="x-learner",
            se=se,
            alpha=self.alpha,
            n=int(len(T)),
            detail={"cate_sd": float(np.std(tau, ddof=1))},
        )
        return self

    def predict_cate(self, X: Any) -> np.ndarray:
        X = as_2d(X)
        e = self.propensity_model_.predict_proba(X)
        t1 = _predict(self.tau1_, X)
        t0 = _predict(self.tau0_, X)
        return e * t0 + (1.0 - e) * t1

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()
