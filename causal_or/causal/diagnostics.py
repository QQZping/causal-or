"""Covariate balance diagnostics and propensity overlap summaries."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def standardized_mean_difference(x_treated: Any, x_control: Any) -> float:
    """Absolute-standardised mean difference ``(m1 - m0) / sqrt((s1^2 + s0^2)/2)``."""
    a = np.asarray(x_treated, dtype=float).reshape(-1)
    b = np.asarray(x_control, dtype=float).reshape(-1)
    if a.size < 2 or b.size < 2:
        raise ValueError("need at least two observations per group")
    denom = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
    if denom <= 1e-15:
        return 0.0
    return float((a.mean() - b.mean()) / denom)


def smd_table(X: Any, T: Any, names: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Per-covariate standardised mean differences and variance ratios."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    T = np.asarray(T, dtype=float).reshape(-1)
    if X.shape[0] != T.size:
        raise ValueError("X and T length mismatch")
    if names is None:
        names = [f"x{j}" for j in range(X.shape[1])]
    if len(names) != X.shape[1]:
        raise ValueError("names must have one entry per column")
    rows = []
    for j, name in enumerate(names):
        x1, x0 = X[T == 1, j], X[T == 0, j]
        if x1.size < 2 or x0.size < 2:
            raise ValueError("both arms need at least two observations")
        smd = standardized_mean_difference(x1, x0)
        v1, v0 = float(np.var(x1, ddof=1)), float(np.var(x0, ddof=1))
        rows.append(
            {
                "covariate": name,
                "smd": smd,
                "abs_smd": abs(smd),
                "mean_treated": float(x1.mean()),
                "mean_control": float(x0.mean()),
                "var_ratio": float(v1 / v0) if v0 > 0 else float("nan"),
                "balanced": bool(abs(smd) < 0.1),
            }
        )
    return rows


def balance_summary(X: Any, T: Any, threshold: float = 0.1) -> Dict[str, Any]:
    """Aggregate balance metrics: max/mean |SMD|, number of imbalanced covariates."""
    rows = smd_table(X, T)
    abs_smds = np.array([r["abs_smd"] for r in rows])
    imbalanced = [r["covariate"] for r in rows if r["abs_smd"] >= threshold]
    return {
        "max_abs_smd": float(abs_smds.max()) if abs_smds.size else 0.0,
        "mean_abs_smd": float(abs_smds.mean()) if abs_smds.size else 0.0,
        "n_imbalanced": int(len(imbalanced)),
        "imbalanced": imbalanced,
        "n_covariates": int(len(rows)),
        "threshold": float(threshold),
        "balanced": bool(len(imbalanced) == 0),
    }


def weighted_smd_table(
    X: Any,
    T: Any,
    weights: Any,
    names: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Weighted standardised mean differences (e.g. after IPW reweighting).

    Weighted means and weighted (reliability-type) variances are used with the same
    pooled denominator as :func:`standardized_mean_difference`.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    T = np.asarray(T, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if not (X.shape[0] == T.size == w.size):
        raise ValueError("X, T and weights must align")
    if np.any(w < 0) or np.sum(w) <= 0:
        raise ValueError("weights must be non-negative with positive sum")
    if names is None:
        names = [f"x{j}" for j in range(X.shape[1])]
    rows = []
    for j, name in enumerate(names):
        stats = {}
        for arm in (1.0, 0.0):
            mask = (T == arm) & (w > 0)
            if mask.sum() < 2:
                raise ValueError("not enough weighted observations in one arm")
            xm = X[mask, j]
            wm = w[mask]
            mu = float(np.sum(wm * xm) / np.sum(wm))
            var = float(np.sum(wm * (xm - mu) ** 2) / np.sum(wm))
            stats[arm] = (mu, var)
        (m1, v1), (m0, v0) = stats[1.0], stats[0.0]
        denom = float(np.sqrt((v1 + v0) / 2.0))
        smd = (m1 - m0) / denom if denom > 1e-15 else 0.0
        rows.append(
            {
                "covariate": name,
                "smd": float(smd),
                "abs_smd": abs(float(smd)),
                "mean_treated": m1,
                "mean_control": m0,
                "var_ratio": float(v1 / v0) if v0 > 0 else float("nan"),
                "balanced": bool(abs(smd) < 0.1),
            }
        )
    return rows


def overlap_histogram(e: Any, T: Any, bins: int = 10) -> Dict[str, Any]:
    """Histogram counts of propensity scores by treatment arm (for overlap plots)."""
    e = np.asarray(e, dtype=float).reshape(-1)
    T = np.asarray(T, dtype=float).reshape(-1)
    if e.size != T.size:
        raise ValueError("e and T must have the same length")
    if bins < 1:
        raise ValueError("bins must be >= 1")
    edges = np.linspace(0.0, 1.0, bins + 1)
    h1, _ = np.histogram(e[T == 1], bins=edges)
    h0, _ = np.histogram(e[T == 0], bins=edges)
    return {
        "bin_edges": edges.tolist(),
        "count_treated": h1.tolist(),
        "count_control": h0.tolist(),
        "centers": ((edges[:-1] + edges[1:]) / 2.0).tolist(),
    }
