"""Metrics for evaluating causal estimators and targeting policies."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

import numpy as np


def ate_error(estimate: float, truth: float) -> float:
    """Signed error ``estimate - truth``."""
    return float(estimate - truth)


def absolute_error(estimate: float, truth: float) -> float:
    return float(abs(estimate - truth))


def pehe(cate_hat: Any, cate_true: Any) -> float:
    """Precision in Estimation of Heterogeneous Effects: ``sqrt(mean((hat - true)^2))``."""
    h = np.asarray(cate_hat, dtype=float).reshape(-1)
    t = np.asarray(cate_true, dtype=float).reshape(-1)
    if h.size != t.size:
        raise ValueError("cate_hat and cate_true must have the same length")
    if h.size == 0:
        raise ValueError("empty input")
    return float(np.sqrt(np.mean((h - t) ** 2)))


def policy_value_from_cate(cate_hat: Any, cate_true: Any, threshold: float = 0.0, fraction: float = 1.0) -> float:
    """Population value of treating the units selected by ``cate_hat > threshold``.

    The value is the expected outcome gain per population member,
    ``(1/n) * sum_{i selected} cate_true_i`` (not the average among the selected).
    ``fraction`` restricts treatment to the top ``fraction`` of units ranked by
    ``cate_hat`` (on top of the threshold condition); 1.0 means no budget constraint.
    """
    h = np.asarray(cate_hat, dtype=float).reshape(-1)
    t = np.asarray(cate_true, dtype=float).reshape(-1)
    if h.size != t.size:
        raise ValueError("cate_hat and cate_true must have the same length")
    if h.size == 0:
        raise ValueError("empty input")
    if not (0.0 < fraction <= 1.0):
        raise ValueError("fraction must lie in (0, 1]")
    if fraction < 1.0:
        k = max(1, int(np.floor(fraction * h.size)))
        cutoff = np.sort(h)[::-1][k - 1]
        select = (h >= cutoff) & (h > threshold)
    else:
        select = h > threshold
    return float(np.sum(t[select]) / t.size) if select.any() else 0.0


def policy_regret(cate_hat: Any, cate_true: Any, threshold: float = 0.0, fraction: float = 1.0) -> Dict[str, float]:
    """Regret of the policy that treats units with ``cate_hat > threshold``.

    Returns the oracle-best achievable true value (treat every unit with positive true
    effect, or the top ``fraction`` such units), the achieved value, absolute regret
    (``optimal - achieved``) and relative regret (``regret / |optimal|``, 0 if optimal
    value is 0).
    """
    h = np.asarray(cate_hat, dtype=float).reshape(-1)
    t = np.asarray(cate_true, dtype=float).reshape(-1)
    if h.size != t.size:
        raise ValueError("cate_hat and cate_true must have the same length")
    if h.size == 0:
        raise ValueError("empty input")
    if not (0.0 < fraction <= 1.0):
        raise ValueError("fraction must lie in (0, 1]")
    positive = t > 0
    if fraction < 1.0:
        k = max(1, int(np.floor(fraction * len(t))))
        top_true = np.sort(t)[::-1][:k]
        optimal = float(np.sum(top_true) / len(t))
    else:
        optimal = float(np.sum(t[positive]) / len(t))
    achieved = policy_value_from_cate(h, t, threshold=threshold, fraction=fraction)
    regret = optimal - achieved
    return {
        "optimal_value": optimal,
        "policy_value": achieved,
        "regret": float(regret),
        "relative_regret": float(regret / abs(optimal)) if abs(optimal) > 1e-12 else 0.0,
    }


def coverage(ci_low: Iterable[float], ci_high: Iterable[float], truth: float) -> float:
    """Fraction of confidence intervals ``[low, high]`` that contain ``truth``."""
    low = np.asarray(list(ci_low), dtype=float)
    high = np.asarray(list(ci_high), dtype=float)
    if low.size == 0 or low.size != high.size:
        raise ValueError("ci_low and ci_high must be non-empty and aligned")
    if np.any(low > high):
        raise ValueError("ci_low must not exceed ci_high")
    return float(np.mean((low <= truth) & (truth <= high)))


def interval_width(ci_low: Iterable[float], ci_high: Iterable[float]) -> float:
    low = np.asarray(list(ci_low), dtype=float)
    high = np.asarray(list(ci_high), dtype=float)
    if low.size == 0 or low.size != high.size:
        raise ValueError("ci_low and ci_high must be non-empty and aligned")
    return float(np.mean(high - low))


def summarize_estimates(estimates: Sequence[float], truth: float) -> Dict[str, float]:
    """Bias, RMSE, MAE, empirical SD and 95% interval coverage proxy for replications."""
    e = np.asarray(estimates, dtype=float).reshape(-1)
    if e.size == 0:
        raise ValueError("no estimates")
    bias = float(e.mean() - truth)
    rmse = float(np.sqrt(np.mean((e - truth) ** 2)))
    mae = float(np.mean(np.abs(e - truth)))
    sd = float(np.std(e, ddof=1)) if e.size > 1 else 0.0
    within = float(np.mean(np.abs(e - truth) <= 1.96 * sd)) if sd > 0 else float("nan")
    return {"mean": float(e.mean()), "bias": bias, "rmse": rmse, "mae": mae, "sd": sd, "coverage_proxy": within}
