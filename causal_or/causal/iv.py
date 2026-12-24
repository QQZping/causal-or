"""Instrumental variables: two-stage least squares with weak-instrument diagnostics."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .base import CausalEstimate, as_2d
from .outcome import ols_fit


class IV2SLS:
    """Two-stage least squares for a single endogenous regressor.

    Model: ``y = a + X b + tau T + e`` where ``T`` is endogenous and ``Z`` provides
    excluded instruments. Controls ``X`` (may be empty) are included in both stages.

    Estimation uses the projection form ``tau_hat = (W' P_Z W)^{-1} W' P_Z y`` with
    ``W = [1, X, T]``, ``Zfull = [1, X, Z]``. The covariance matrix is the standard
    homoskedastic 2SLS sandwich ``sigma^2 (W' P_Z W)^{-1}`` evaluated at the *actual*
    (not first-stage fitted) treatment, which is the correct residual variance.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)

    def fit(self, X: Any, T: Any, y: Any, Z: Any) -> "IV2SLS":
        y = np.asarray(y, dtype=float).reshape(-1)
        T = np.asarray(T, dtype=float).reshape(-1)
        n = y.size
        if T.size != n:
            raise ValueError("T and y length mismatch")
        Xc = np.zeros((n, 0)) if X is None else as_2d(X)
        Zc = as_2d(Z)
        if Xc.shape[0] != n or Zc.shape[0] != n:
            raise ValueError("X, Z, T and y must have the same number of rows")
        if Zc.shape[1] < 1:
            raise ValueError("at least one excluded instrument is required")
        if not (np.all(np.isfinite(y)) and np.all(np.isfinite(T)) and np.all(np.isfinite(Xc)) and np.all(np.isfinite(Zc))):
            raise ValueError("inputs contain NaN or infinite values")

        ones = np.ones((n, 1))
        W = np.column_stack([ones, Xc, T])          # structural regressors
        Zf = np.column_stack([ones, Xc, Zc])        # full instrument set
        # projection onto column space of Zf
        ztz_inv = np.linalg.pinv(Zf.T @ Zf)
        PzW = Zf @ (ztz_inv @ (Zf.T @ W))
        Pzy = Zf @ (ztz_inv @ (Zf.T @ y))
        A = W.T @ PzW
        A_inv = np.linalg.pinv(A)
        beta = A_inv @ (W.T @ Pzy)
        resid = y - W @ beta
        n_par = W.shape[1]
        sigma2 = float(resid @ resid) / max(n - n_par, 1)
        cov = sigma2 * A_inv  # since (W'PzW)^{-1} (W'PzW) (W'PzW)^{-1} = (W'PzW)^{-1}
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        tau = float(beta[-1])
        se_tau = float(se[-1])

        # first stage diagnostics: T on [1, X, Z], robust F test on excluded Z
        fs = ols_fit(np.column_stack([Xc, Zc]), T, robust=True, add_const=True)
        k_z = Zc.shape[1]
        z_idx = slice(fs.coef.size - k_z, fs.coef.size)
        b_z = fs.coef[z_idx]
        cov_z = fs.cov[z_idx, z_idx]
        try:
            f_stat = float(b_z @ np.linalg.pinv(cov_z) @ b_z) / k_z
        except np.linalg.LinAlgError:  # pragma: no cover
            f_stat = float("nan")
        # partial R^2 of the instruments in the first stage
        t_hat_full = fs.fitted
        first_stage_r2 = float(fs.r2)
        resid_restricted = T - T.mean()
        partial_r2 = 1.0 - float(np.sum((T - t_hat_full) ** 2) / np.sum(resid_restricted ** 2))

        self.first_stage_ = fs
        self.estimate_ = CausalEstimate(
            estimand="LATE",
            estimate=tau,
            method="2sls",
            se=se_tau,
            alpha=self.alpha,
            n=int(n),
            detail={
                "first_stage_F": f_stat,
                "weak_instrument": bool(f_stat < 10.0),
                "first_stage_r2": first_stage_r2,
                "partial_r2": float(max(partial_r2, -1.0)),
                "n_instruments": int(k_z),
                "n_controls": int(Xc.shape[1]),
            },
        )
        return self

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()


def wald_iv_estimate(y: Any, T: Any, Z: Any, alpha: float = 0.05) -> CausalEstimate:
    """Just-identified Wald IV estimator ``cov(Z, y) / cov(Z, T)`` (no controls).

    Reported for intuition; the standard error is a first-order delta-method
    approximation from the influence function of the ratio of sample covariances.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    T = np.asarray(T, dtype=float).reshape(-1)
    z = np.asarray(Z, dtype=float).reshape(-1)
    if not (y.size == T.size == z.size):
        raise ValueError("y, T, Z must share the same length")
    zc = z - z.mean()
    num = float(zc @ (y - y.mean()))
    den = float(zc @ (T - T.mean()))
    if abs(den) < 1e-12:
        raise ValueError("instrument has no first-stage variation (zero covariance with T)")
    theta = num / den
    n = y.size
    # influence function: (zc * (y - ybar) - theta * zc * (T - Tbar)) / (den / n) / n
    psi = (zc * (y - y.mean()) - theta * zc * (T - T.mean())) / (den / n)
    se = float(np.std(psi, ddof=1) / np.sqrt(n))
    return CausalEstimate("LATE", float(theta), "wald-iv", se=se, alpha=alpha, n=int(n))
