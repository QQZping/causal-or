"""Difference-in-differences: canonical 2x2, static TWFE and event studies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .base import CausalEstimate, check_inputs
from .outcome import ols_fit


def _binary_01(a: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1)
    uniq = np.unique(a)
    if not set(uniq.tolist()).issubset({0.0, 1.0}):
        raise ValueError(f"{name} must be binary 0/1")
    if uniq.size < 2:
        raise ValueError(f"{name} must have both levels 0 and 1")
    return a


class DiD2x2:
    """Canonical two-group two-period difference-in-differences.

    ``y = a + b1 T + b2 Post + tau (T * Post) + e``. The interaction coefficient ``tau``
    is the ATT under parallel trends; inference uses HC1 heteroskedasticity-robust errors.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)

    def fit(self, y: Any, T: Any, post: Any) -> "DiD2x2":
        y = np.asarray(y, dtype=float).reshape(-1)
        T = _binary_01(T, "T")
        post = _binary_01(post, "post")
        if not (y.shape == T.shape == post.shape):
            raise ValueError("y, T and post must share the same length")
        D = np.column_stack([T, post, T * post])
        res = ols_fit(D, y, robust=True, add_const=True)
        # columns of the augmented design: [const, T, post, T*post]
        tau = float(res.coef[3])
        se = float(res.se[3])
        # cell means for transparency
        cells = {}
        for t_val in (0.0, 1.0):
            for p_val in (0.0, 1.0):
                mask = (T == t_val) & (post == p_val)
                cells[("treat" if t_val else "control", "post" if p_val else "pre")] = float(y[mask].mean())
        self.cells_ = cells
        self.raw_did_ = float((cells[("treat", "post")] - cells[("treat", "pre")])
                              - (cells[("control", "post")] - cells[("control", "pre")]))
        self.estimate_ = CausalEstimate(
            estimand="ATT",
            estimate=tau,
            method="did-2x2",
            se=se,
            alpha=self.alpha,
            n=int(y.size),
            detail={
                "raw_did": self.raw_did_,
                "mean_treat_pre": cells[("treat", "pre")],
                "mean_treat_post": cells[("treat", "post")],
                "mean_control_pre": cells[("control", "pre")],
                "mean_control_post": cells[("control", "post")],
                "r2": float(res.r2),
            },
        )
        return self

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()


def _dummies(ids: np.ndarray, drop_first: bool = True) -> np.ndarray:
    levels = np.unique(ids)
    cols = levels[1:] if drop_first else levels
    return np.column_stack([(ids == lv).astype(float) for lv in cols]) if cols.size else np.zeros((ids.size, 0))


def _cluster_cov(X: np.ndarray, resid: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Cluster-robust sandwich covariance with the usual small-sample correction."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    uniq = np.unique(clusters)
    for g in uniq:
        mask = clusters == g
        Xg = X[mask]
        eg = resid[mask]
        s = Xg.T @ eg
        meat += np.outer(s, s)
    n, k = X.shape
    G = len(uniq)
    if G < 2:
        raise ValueError("need at least two clusters for clustered standard errors")
    scale = (G / (G - 1.0)) * ((n - 1.0) / max(n - k, 1))
    return XtX_inv @ meat @ XtX_inv * scale


@dataclass
class EventStudyResult:
    rel_times: List[int]
    coef: np.ndarray
    se: np.ndarray
    cov: np.ndarray
    reference: int
    pre_joint_p: Optional[float]
    alpha: float = 0.05
    n_units: int = 0
    n_obs: int = 0

    def ci(self, rel_time: Optional[int] = None):
        z = float(stats.norm.ppf(1.0 - self.alpha / 2.0))
        if rel_time is not None:
            idx = self.rel_times.index(rel_time)
            return float(self.coef[idx] - z * self.se[idx]), float(self.coef[idx] + z * self.se[idx])
        return [(float(b - z * s), float(b + z * s)) for b, s in zip(self.coef, self.se)]

    def pre_trend_ok(self) -> bool:
        return self.pre_joint_p is None or self.pre_joint_p > self.alpha

    def summary(self) -> str:
        lines = [f"Event study (reference period {self.reference}, {self.n_units} units, {self.n_obs} obs)"]
        for k, b, s in zip(self.rel_times, self.coef, self.se):
            lines.append(f"  k={k:>3d}: {b: .4f}  (se {s:.4f})")
        if self.pre_joint_p is not None:
            lines.append(f"  joint pre-trend test p = {self.pre_joint_p:.4f}")
        return "\n".join(lines)


class TwoWayFixedEffects:
    """Static TWFE DiD: ``y_it = a_i + g_t + tau D_it + e_it`` with clustered SE by unit."""

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)

    def fit(self, y: Any, unit: Any, time: Any, treat: Any) -> "TwoWayFixedEffects":
        y = np.asarray(y, dtype=float).reshape(-1)
        unit = np.asarray(unit).reshape(-1)
        time = np.asarray(time).reshape(-1)
        treat = np.asarray(treat, dtype=float).reshape(-1)
        if not (y.size == unit.size == time.size == treat.size):
            raise ValueError("y, unit, time and treat must share the same length")
        if not set(np.unique(treat).tolist()).issubset({0.0, 1.0}):
            raise ValueError("treat must be binary")
        U = _dummies(unit, drop_first=True)
        Tm = _dummies(time, drop_first=True)
        X = np.column_stack([np.ones(y.size), U, Tm, treat])
        xtx_inv = np.linalg.pinv(X.T @ X)
        beta = xtx_inv @ (X.T @ y)
        resid = y - X @ beta
        cov = _cluster_cov(X, resid, unit)
        k = X.shape[1]
        self.estimate_ = CausalEstimate(
            estimand="ATT",
            estimate=float(beta[-1]),
            method="twfe-did",
            se=float(np.sqrt(max(cov[-1, -1], 0.0))),
            alpha=self.alpha,
            n=int(y.size),
            detail={"n_units": int(len(np.unique(unit))), "n_periods": int(len(np.unique(time))), "k": int(k)},
        )
        return self

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_


def event_study(
    y: Any,
    unit: Any,
    time: Any,
    first_treat: Any,
    ref: int = -1,
    alpha: float = 0.05,
) -> EventStudyResult:
    """Dynamic TWFE event study with unit and time fixed effects and clustered SE.

    Parameters
    ----------
    y, unit, time : arrays of length n (long panel)
    first_treat : array over *units* (not rows) with the period in which each unit is
        first treated; ``np.inf`` or ``np.nan`` marks never-treated units. Units are
        matched to ``first_treat`` by sorted unique unit id.
    ref : int
        Relative period omitted as the reference category (default -1, the period before
        treatment).
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    unit = np.asarray(unit).reshape(-1)
    time = np.asarray(time, dtype=float).reshape(-1)
    if not (y.size == unit.size == time.size):
        raise ValueError("y, unit and time arrays must have equal length")
    units, inv = np.unique(unit, return_inverse=True)
    ft = np.asarray(first_treat, dtype=float).reshape(-1)
    if ft.size != units.size:
        raise ValueError("first_treat must have one entry per unique unit")
    # relative time per row
    rel = time - ft[inv]
    never = ~np.isfinite(ft[inv])
    rel = np.where(never, np.nan, rel)
    rel_int = np.where(np.isfinite(rel), np.round(rel), np.nan)
    # event-time dummies (relative periods present), excluding the reference
    values = sorted({int(v) for v in rel_int[np.isfinite(rel_int)] if int(v) != ref})
    if not values:
        raise ValueError("no post/pre event times available relative to the reference")
    ev_cols = np.column_stack([((rel_int == v).astype(float)) for v in values])
    # normalise relative periods so that reference period exists in the data for treated
    U = _dummies(unit, drop_first=True)
    Tm = _dummies(time, drop_first=True)
    X = np.column_stack([np.ones(y.size), U, Tm, ev_cols])
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    cov = _cluster_cov(X, resid, unit)
    k_ev = len(values)
    idx = slice(X.shape[1] - k_ev, X.shape[1])
    coef = beta[idx]
    cov_ev = cov[idx, idx]
    se = np.sqrt(np.maximum(np.diag(cov_ev), 0.0))
    pre_idx = [i for i, v in enumerate(values) if v < 0 and v != ref]
    pre_p = None
    if pre_idx:
        # Wald test that all pre-period coefficients (excluding the reference) are zero
        sub_cov = cov_ev[np.ix_(pre_idx, pre_idx)]
        sub_b = coef[pre_idx]
        try:
            stat = float(sub_b @ np.linalg.pinv(sub_cov) @ sub_b)
            pre_p = float(stats.chi2.sf(stat, df=len(pre_idx)))
        except np.linalg.LinAlgError:  # pragma: no cover
            pre_p = None
    return EventStudyResult(
        rel_times=values,
        coef=coef,
        se=se,
        cov=cov_ev,
        reference=int(ref),
        pre_joint_p=pre_p,
        alpha=alpha,
        n_units=int(units.size),
        n_obs=int(y.size),
    )
