"""Demand forecasting: exponential smoothing family, Croston and backtesting metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ForecastResult:
    fitted: np.ndarray
    forecast: np.ndarray
    method: str
    params: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.method}: horizon={self.forecast.size}, first forecast={self.forecast[0]:.4f}, "
            f"params={ {k: round(v, 4) for k, v in self.params.items()} }"
        )


def _as_series(y: Any, min_len: int = 2) -> np.ndarray:
    a = np.asarray(y, dtype=float).reshape(-1)
    if a.size < min_len:
        raise ValueError(f"need at least {min_len} observations")
    if np.any(~np.isfinite(a)):
        raise ValueError("series must be finite")
    return a


# ---------------------------------------------------------------------------
# Smoothing methods
# ---------------------------------------------------------------------------
def ses(y: Any, alpha: float = 0.3, horizon: int = 1) -> ForecastResult:
    """Simple exponential smoothing ``l_t = alpha y_t + (1-alpha) l_{t-1}``."""
    y = _as_series(y)
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must lie in (0, 1]")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    fitted = np.empty_like(y)
    level = y[0]
    fitted[0] = y[0]
    for t in range(1, y.size):
        fitted[t] = level
        level = alpha * y[t] + (1.0 - alpha) * level
    return ForecastResult(np.asarray(fitted), np.full(horizon, level), "ses", {"alpha": float(alpha)})


def holt(y: Any, alpha: float = 0.3, beta: float = 0.1, horizon: int = 1) -> ForecastResult:
    """Holt's linear trend method (additive)."""
    y = _as_series(y, 3)
    if not (0.0 < alpha <= 1.0) or not (0.0 <= beta <= 1.0):
        raise ValueError("alpha must lie in (0, 1] and beta in [0, 1]")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    level = y[0]
    trend = y[1] - y[0]
    fitted = np.empty_like(y)
    fitted[0] = y[0]
    for t in range(1, y.size):
        fitted[t] = level + trend
        new_level = alpha * y[t] + (1.0 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1.0 - beta) * trend
        level = new_level
    h = np.arange(1, horizon + 1)
    return ForecastResult(np.asarray(fitted), level + h * trend, "holt",
                          {"alpha": float(alpha), "beta": float(beta)})


def holt_winters(y: Any, alpha: float = 0.3, beta: float = 0.1, gamma: float = 0.2,
                 season_length: int = 7, multiplicative: bool = False, horizon: int = 1) -> ForecastResult:
    """Holt-Winters triple exponential smoothing (additive or multiplicative seasonality).

    Initialisation uses the first ``2 * m`` observations: level = mean of the first
    season, trend = average seasonal difference, seasonal indices = deviations from that
    level. ``fitted`` is ``nan`` for the initial season where no forecast exists; metrics
    ignore ``nan``.
    """
    y = _as_series(y, 2)
    m = int(season_length)
    if m < 2:
        raise ValueError("season_length must be >= 2")
    if y.size < 2 * m:
        raise ValueError("need at least two full seasons")
    if not (0.0 < alpha <= 1.0) or not (0.0 <= beta <= 1.0) or not (0.0 <= gamma <= 1.0):
        raise ValueError("alpha in (0,1], beta and gamma in [0,1]")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if multiplicative and np.any(y[: 2 * m] <= 0):
        raise ValueError("multiplicative seasonality requires strictly positive data")
    fit = np.full(y.size, np.nan)
    if multiplicative:
        season_mean = np.array([np.mean(y[j * m:(j + 1) * m]) for j in range(2)])
        level = season_mean[0]
        trend = (season_mean[1] - season_mean[0]) / m
        season = np.array([y[j] / level for j in range(m)])
    else:
        level = np.mean(y[:m])
        trend = np.mean([(y[m + i] - y[i]) / m for i in range(m)])
        season = np.array([y[i] - level for i in range(m)])
    for t in range(y.size):
        s_idx = t % m
        if t >= m:
            fit[t] = (level + trend) * season[s_idx] if multiplicative else (level + trend) + season[s_idx]
        if multiplicative:
            new_level = alpha * (y[t] / season[s_idx]) + (1.0 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1.0 - beta) * trend
            season[s_idx] = gamma * (y[t] / new_level) + (1.0 - gamma) * season[s_idx]
        else:
            new_level = alpha * (y[t] - season[s_idx]) + (1.0 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1.0 - beta) * trend
            season[s_idx] = gamma * (y[t] - new_level) + (1.0 - gamma) * season[s_idx]
        level = new_level
    forecast = np.empty(horizon)
    for h in range(1, horizon + 1):
        s_idx = (y.size + h - 1) % m
        if multiplicative:
            forecast[h - 1] = (level + h * trend) * season[s_idx]
        else:
            forecast[h - 1] = level + h * trend + season[s_idx]
    return ForecastResult(fit, forecast, "holt_winters_mul" if multiplicative else "holt_winters_add",
                          {"alpha": float(alpha), "beta": float(beta), "gamma": float(gamma),
                           "season_length": float(m)})


def seasonal_naive(y: Any, season_length: int = 7, horizon: int = 1) -> ForecastResult:
    """Forecast ``y_{t} = y_{t-m}``: the standard seasonal benchmark."""
    y = _as_series(y)
    m = int(season_length)
    if m < 1:
        raise ValueError("season_length must be >= 1")
    if y.size < m:
        raise ValueError("need at least one full season")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    fitted = np.full(y.size, np.nan)
    fitted[m:] = y[:-m]
    idx = [y.size - m + ((h - 1) % m) for h in range(1, horizon + 1)]
    return ForecastResult(fitted, np.asarray(y[idx], dtype=float), "seasonal_naive",
                          {"season_length": float(m)})


def moving_average(y: Any, window: int = 3, horizon: int = 1) -> ForecastResult:
    """One-step-ahead moving average of the previous ``window`` observations."""
    y = _as_series(y, 2)
    w = int(window)
    if w < 1:
        raise ValueError("window must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    fitted = np.full(y.size, np.nan)
    for t in range(w, y.size):
        fitted[t] = float(np.mean(y[t - w:t]))
    last = float(np.mean(y[-w:]))
    return ForecastResult(fitted, np.full(horizon, last), "moving_average", {"window": float(w)})


def croston(y: Any, alpha: float = 0.2, horizon: int = 1, sba: bool = False) -> ForecastResult:
    """Croston's method for intermittent demand (separate smoothing of size and interval).

    Only periods with non-zero demand update the level ``z`` and inter-demand interval
    ``p``; the forecast is ``z / p`` (optionally multiplied by ``1 - alpha/2`` for the
    Syntetos-Boylan approximation, ``sba=True``).
    """
    y = _as_series(y)
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must lie in (0, 1]")
    if np.any(y < 0):
        raise ValueError("demand must be non-negative")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    nonzero = np.flatnonzero(y > 0)
    if nonzero.size == 0:
        return ForecastResult(np.zeros_like(y), np.zeros(horizon), "croston", {"alpha": float(alpha)})
    first = int(nonzero[0])
    z = float(y[first])
    p = float(first + 1)
    fitted = np.zeros_like(y)
    fitted[: first + 1] = 0.0
    forecast_value = z / p
    last_t = first
    for t in range(first + 1, y.size):
        fitted[t] = forecast_value
        if y[t] > 0:
            z = alpha * y[t] + (1.0 - alpha) * z
            p = alpha * (t - last_t) + (1.0 - alpha) * p
            last_t = t
            forecast_value = z / p
            if sba:
                forecast_value *= 1.0 - alpha / 2.0
    if sba:
        forecast_value = (z / p) * (1.0 - alpha / 2.0)
    else:
        forecast_value = z / p
    return ForecastResult(np.asarray(fitted), np.full(horizon, forecast_value),
                          "croston_sba" if sba else "croston", {"alpha": float(alpha)})


# ---------------------------------------------------------------------------
# Error metrics
# ---------------------------------------------------------------------------
def _paired(y_true, y_pred):
    a = np.asarray(y_true, dtype=float).reshape(-1)
    b = np.asarray(y_pred, dtype=float).reshape(-1)
    if a.size != b.size:
        raise ValueError("y_true and y_pred must have the same length")
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() == 0:
        raise ValueError("no finite overlapping observations")
    return a[mask], b[mask]


def mae(y_true: Any, y_pred: Any) -> float:
    a, b = _paired(y_true, y_pred)
    return float(np.mean(np.abs(a - b)))


def rmse(y_true: Any, y_pred: Any) -> float:
    a, b = _paired(y_true, y_pred)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def bias(y_true: Any, y_pred: Any) -> float:
    a, b = _paired(y_true, y_pred)
    return float(np.mean(b - a))


def mape(y_true: Any, y_pred: Any) -> float:
    """Mean absolute percentage error (in percent), skipping zero actuals."""
    a, b = _paired(y_true, y_pred)
    mask = np.abs(a) > 1e-12
    if mask.sum() == 0:
        return float("nan")
    return float(100.0 * np.mean(np.abs((a[mask] - b[mask]) / a[mask])))


def mase(y_true: Any, y_pred: Any, season_length: int = 1) -> float:
    """Mean absolute scaled error with the in-sample seasonal-naive scale."""
    a, b = _paired(y_true, y_pred)
    m = int(season_length)
    if m < 1:
        raise ValueError("season_length must be >= 1")
    if a.size <= m:
        raise ValueError("series too short for the seasonal naive scale")
    scale = float(np.mean(np.abs(a[m:] - a[:-m])))
    if scale <= 1e-12:
        return float("inf") if np.any(np.abs(a - b) > 0) else 0.0
    return float(np.mean(np.abs(a - b)) / scale)


def error_summary(y_true: Any, y_pred: Any, season_length: int = 1) -> Dict[str, float]:
    """All error metrics in one dict."""
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "bias": bias(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "mase": mase(y_true, y_pred, season_length=season_length),
    }


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------
def _make_forecaster(method: str) -> Callable[..., ForecastResult]:
    table = {
        "ses": ses,
        "holt": holt,
        "holt_winters": holt_winters,
        "seasonal_naive": seasonal_naive,
        "moving_average": moving_average,
        "croston": croston,
    }
    if method not in table:
        raise ValueError(f"unknown method '{method}'; choose from {sorted(table)}")
    return table[method]


def rolling_origin_eval(
    y: Any,
    method: str = "ses",
    initial_window: int = 20,
    horizon: int = 1,
    step: int = 1,
    params: Optional[Dict[str, Any]] = None,
    season_length_for_mase: int = 1,
) -> Dict[str, Any]:
    """Rolling-origin backtest of a forecasting method.

    For each origin from ``initial_window`` to ``n - horizon`` (stride ``step``) the
    method is fitted on ``y[:origin]`` and evaluated on the next ``horizon`` values.
    Returns aggregated MAE / RMSE / MAPE / bias / MASE, fold count and the pooled errors.
    """
    y = _as_series(y, 3)
    params = dict(params or {})
    horizon = int(horizon)
    step = int(step)
    if horizon < 1 or step < 1:
        raise ValueError("horizon and step must be >= 1")
    if not (2 <= initial_window <= y.size - horizon):
        raise ValueError("initial_window must leave at least one test fold")
    fn = _make_forecaster(method)
    origins = list(range(initial_window, y.size - horizon + 1, step))
    errs = []
    actual = []
    for origin in origins:
        res = fn(y[:origin], horizon=horizon, **params)
        if res.forecast.size != horizon:
            raise ValueError("forecaster returned an unexpected horizon")
        actual.append(y[origin:origin + horizon])
        errs.append(res.forecast - y[origin:origin + horizon])
    err = np.concatenate(errs)
    act = np.concatenate(actual)
    base = y[: initial_window + step * (len(origins) - 1) + horizon]
    return {
        "method": method,
        "n_folds": len(origins),
        "horizon": horizon,
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "mape": mape(act, act - err),
        "mase": mase(act, act - err, season_length=season_length_for_mase),
    }


def compare_forecasters(
    y: Any,
    methods: Sequence[str],
    initial_window: int = 60,
    horizon: int = 7,
    step: int = 7,
    method_params: Optional[Dict[str, Dict[str, Any]]] = None,
    season_length_for_mase: int = 7,
) -> List[Dict[str, Any]]:
    """Backtest several methods on the same folds and return rows sorted by RMSE."""
    method_params = method_params or {}
    rows = []
    for method in methods:
        row = rolling_origin_eval(
            y, method=method, initial_window=initial_window, horizon=horizon, step=step,
            params=method_params.get(method), season_length_for_mase=season_length_for_mase,
        )
        rows.append(row)
    rows.sort(key=lambda r: (r["rmse"], r["method"]))
    return rows
