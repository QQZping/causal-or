"""Statistical process control: control charts, run rules and process capability."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

# Shewhart constants for subgroup sizes n = 2..10
_A2 = {2: 1.880, 3: 1.023, 4: 0.729, 5: 0.577, 6: 0.483, 7: 0.419, 8: 0.373, 9: 0.337, 10: 0.308}
_D3 = {2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0, 7: 0.076, 8: 0.136, 9: 0.184, 10: 0.223}
_D4 = {2: 3.267, 3: 2.574, 4: 2.282, 5: 2.115, 6: 2.004, 7: 1.924, 8: 1.864, 9: 1.816, 10: 1.777}
_d2 = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326, 6: 2.534, 7: 2.704, 8: 2.847, 9: 2.970, 10: 1.777}

SHEWHART_CONSTANTS = {
    n: {"A2": _A2[n], "D3": _D3[n], "D4": _D4[n], "d2": _d2[n]} for n in range(2, 11)
}


@dataclass
class ControlChartResult:
    center: float
    ucl: np.ndarray
    lcl: np.ndarray
    sigma: float
    violations: List[int] = field(default_factory=list)
    method: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.method}: center={self.center:.4f}, UCL={float(np.max(self.ucl)):.4f}, "
            f"LCL={float(np.min(self.lcl)):.4f}, sigma={self.sigma:.4f}, "
            f"{len(self.violations)} violation(s) at {self.violations[:10]}"
        )


def _subgroups(data: Any) -> np.ndarray:
    a = np.asarray(data, dtype=float)
    if a.ndim != 2:
        raise ValueError("subgroup data must be a 2-D array (subgroups x subgroup size)")
    if a.shape[0] < 2 or a.shape[1] < 2:
        raise ValueError("need at least two subgroups of size at least two")
    if np.any(~np.isfinite(a)):
        raise ValueError("data must be finite")
    return a


def xbar_r_chart(subgroups: Any) -> Dict[str, ControlChartResult]:
    """Shewhart X-bar and R charts from subgroup data (subgroup size 2..10).

    ``Xbarbar = mean of subgroup means``, ``Rbar = mean of subgroup ranges``;
    X-bar limits ``Xbarbar +- A2 * Rbar``; R limits ``[D3 * Rbar, D4 * Rbar]``;
    within-subgroup sigma estimate ``Rbar / d2`` where ``d2`` is the unbiasing constant.
    """
    X = _subgroups(subgroups)
    m, n = X.shape
    if n not in _A2:
        raise ValueError("subgroup size must be between 2 and 10")
    means = X.mean(axis=1)
    ranges = X.max(axis=1) - X.min(axis=1)
    xbarbar = float(means.mean())
    rbar = float(ranges.mean())
    x_ucl = np.full(m, xbarbar + _A2[n] * rbar)
    x_lcl = np.full(m, xbarbar - _A2[n] * rbar)
    x_viol = [int(i) for i in np.flatnonzero((means > x_ucl) | (means < x_lcl))]
    r_ucl = np.full(m, _D4[n] * rbar)
    r_lcl = np.full(m, max(_D3[n] * rbar, 0.0))
    r_viol = [int(i) for i in np.flatnonzero(ranges > r_ucl)]
    if _D3[n] > 0:
        r_viol += [int(i) for i in np.flatnonzero(ranges < r_lcl - 1e-12)]
    sigma = rbar / _d2[n]
    xbar = ControlChartResult(xbarbar, x_ucl, x_lcl, sigma, x_viol, "xbar",
                              {"xbar": xbarbar, "rbar": rbar, "subgroup_size": n, "series": means})
    rchart = ControlChartResult(rbar, r_ucl, r_lcl, sigma, r_viol, "r-chart",
                                {"series": ranges, "subgroup_size": n})
    return {"xbar": xbar, "r": rchart}


def p_chart(defectives: Any, sample_sizes: Any, alpha: float = 0.0027) -> ControlChartResult:
    """p-chart for proportion defective with varying sample sizes.

    ``pbar = total defectives / total inspected``; per-sample limits
    ``pbar +- z * sqrt(pbar (1 - pbar) / n_i)``, lower limit clipped at 0.
    """
    d = np.asarray(defectives, dtype=float).reshape(-1)
    n = np.asarray(sample_sizes, dtype=float).reshape(-1)
    if d.size != n.size or d.size < 2:
        raise ValueError("defectives and sample_sizes must align with at least two samples")
    if np.any(n <= 0) or np.any(d < 0) or np.any(d > n):
        raise ValueError("need 0 <= defectives <= sample_sizes and n > 0")
    pbar = float(d.sum() / n.sum())
    z = float(stats.norm.ppf(1 - alpha / 2))
    se = np.sqrt(pbar * (1 - pbar) / n)
    ucl = pbar + z * se
    lcl = np.maximum(pbar - z * se, 0.0)
    p = d / n
    viol = [int(i) for i in np.flatnonzero((p > ucl + 1e-12) | (p < lcl - 1e-12))]
    return ControlChartResult(pbar, ucl, lcl, float(np.sqrt(pbar * (1 - pbar))), viol, "p-chart",
                              {"proportions": p, "expected_se": se, "z": z})


def c_chart(defect_counts: Any, alpha: float = 0.0027) -> ControlChartResult:
    """c-chart for count of defects per inspection unit (constant unit size)."""
    c = np.asarray(defect_counts, dtype=float).reshape(-1)
    if c.size < 2 or np.any(c < 0):
        raise ValueError("need at least two non-negative counts")
    cbar = float(c.mean())
    z = float(stats.norm.ppf(1 - alpha / 2))
    ucl = np.full(c.size, cbar + z * np.sqrt(cbar))
    lcl = np.full(c.size, max(cbar - z * np.sqrt(cbar), 0.0))
    viol = [int(i) for i in np.flatnonzero((c > ucl + 1e-12) | (c < lcl - 1e-12))]
    return ControlChartResult(cbar, ucl, lcl, float(np.sqrt(cbar)), viol, "c-chart", {"series": c})


def u_chart(defect_counts: Any, units: Any, alpha: float = 0.0027) -> ControlChartResult:
    """u-chart for defects per unit with varying inspection unit sizes."""
    d = np.asarray(defect_counts, dtype=float).reshape(-1)
    n = np.asarray(units, dtype=float).reshape(-1)
    if d.size != n.size or d.size < 2 or np.any(n <= 0) or np.any(d < 0):
        raise ValueError("need aligned non-negative counts and positive units")
    ubar = float(d.sum() / n.sum())
    z = float(stats.norm.ppf(1 - alpha / 2))
    se = np.sqrt(ubar / n)
    ucl = ubar + z * se
    lcl = np.maximum(ubar - z * se, 0.0)
    u = d / n
    viol = [int(i) for i in np.flatnonzero((u > ucl + 1e-12) | (u < lcl - 1e-12))]
    return ControlChartResult(ubar, ucl, lcl, float(np.sqrt(ubar)), viol, "u-chart",
                              {"rates": u, "expected_se": se})


def ewma_chart(x: Any, lam: float = 0.2, L: float = 3.0, mu0: Optional[float] = None,
               sigma: Optional[float] = None) -> ControlChartResult:
    """EWMA control chart with time-varying limits.

    ``z_t = lam x_t + (1 - lam) z_{t-1}``, ``z_0 = mu0``; asymptotic-standardised limits
    ``mu0 +- L sigma sqrt(lam/(2-lam) (1 - (1-lam)^{2t}))`` for ``t = 1..m``.
    """
    a = np.asarray(x, dtype=float).reshape(-1)
    if a.size < 2 or np.any(~np.isfinite(a)):
        raise ValueError("need a finite series of length >= 2")
    if not (0.0 < lam <= 1.0):
        raise ValueError("lam must lie in (0, 1]")
    if L <= 0:
        raise ValueError("L must be positive")
    mu = float(a.mean()) if mu0 is None else float(mu0)
    sd = float(a.std(ddof=1)) if sigma is None else float(sigma)
    if sd <= 0:
        raise ValueError("sigma must be positive")
    z = np.empty(a.size)
    prev = mu
    for t in range(a.size):
        prev = lam * a[t] + (1 - lam) * prev
        z[t] = prev
    k = np.arange(1, a.size + 1)
    factor = np.sqrt(lam / (2.0 - lam) * (1.0 - (1.0 - lam) ** (2 * k)))
    ucl = mu + L * sd * factor
    lcl = mu - L * sd * factor
    viol = [int(i) for i in np.flatnonzero((z > ucl + 1e-12) | (z < lcl - 1e-12))]
    return ControlChartResult(mu, ucl, lcl, sd, viol, "ewma-chart", {"series": z, "lam": lam, "L": L})


@dataclass
class CusumResult:
    target: float
    sigma: float
    k: float
    h: float
    cplus: np.ndarray
    cminus: np.ndarray
    signal_indices: List[int]

    def summary(self) -> str:
        return (f"CUSUM (k={self.k}, h={self.h}): target={self.target:.4f}, sigma={self.sigma:.4f}, "
                f"signals at {self.signal_indices}")

    @property
    def signal(self) -> bool:
        return len(self.signal_indices) > 0


def cusum_chart(x: Any, target: Optional[float] = None, sigma: Optional[float] = None,
                k: float = 0.5, h: float = 5.0) -> CusumResult:
    """Tabular CUSUM for detecting a shift of ``k`` sigma.

    ``C+_t = max(0, C+_{t-1} + (x_t - target) - k sigma)``,
    ``C-_t = max(0, C-_{t-1} + (target - x_t) - k sigma)``; a signal occurs when
    either statistic exceeds ``h sigma``. Statistics reset to zero on a signal.
    """
    a = np.asarray(x, dtype=float).reshape(-1)
    if a.size < 2 or np.any(~np.isfinite(a)):
        raise ValueError("need a finite series of length >= 2")
    if k <= 0 or h <= 0:
        raise ValueError("k and h must be positive")
    mu = float(a.mean()) if target is None else float(target)
    sd = float(a.std(ddof=1)) if sigma is None else float(sigma)
    if sd <= 0:
        raise ValueError("sigma must be positive")
    cplus = np.zeros(a.size)
    cminus = np.zeros(a.size)
    signals: List[int] = []
    cp = cm = 0.0
    for t in range(a.size):
        cp = max(0.0, cp + (a[t] - mu) - k * sd)
        cm = max(0.0, cm + (mu - a[t]) - k * sd)
        cplus[t], cminus[t] = cp, cm
        if cp > h * sd or cm > h * sd:
            signals.append(int(t))
            cp = cm = 0.0
    return CusumResult(mu, sd, float(k), float(h), cplus, cminus, signals)


def nelson_rules(x: Any, center: Optional[float] = None, sigma: Optional[float] = None,
                 beyond: int = 3, run_side: int = 9, run_trend: int = 6, run_alt: int = 14,
                 alpha_zone: float = 1.0) -> List[Dict[str, Any]]:
    """Nelson-style run rules on a standardised series.

    Rules implemented (indices are 0-based positions of the point completing a pattern):

    1. a point lies beyond ``beyond`` sigma (default 3);
    2. ``run_side`` (9) consecutive points on the same side of the centre line;
    3. ``run_trend`` (6) consecutive points strictly increasing or decreasing;
    4. ``run_alt`` (14) consecutive points alternating up and down;
    5. 2 of 3 consecutive points beyond 2 sigma on the same side;
    6. 4 of 5 consecutive points beyond 1 sigma on the same side.

    The series is standardised by ``sigma`` about ``center``; missing values are skipped.
    """
    a = np.asarray(x, dtype=float).reshape(-1)
    if a.size < 2 or np.any(~np.isfinite(a)):
        raise ValueError("need a finite series of length >= 2")
    mu = float(a.mean()) if center is None else float(center)
    sd = float(a.std(ddof=1)) if sigma is None else float(sigma)
    if sd <= 0:
        raise ValueError("sigma must be positive")
    if beyond <= 0 or run_side < 2 or run_trend < 2 or run_alt < 2:
        raise ValueError("rule parameters out of range")
    if alpha_zone not in (1.0, 2.0):
        raise ValueError("alpha_zone must be 1.0 or 2.0")
    z = (a - mu) / sd
    out: List[Dict[str, Any]] = []
    # rule 1
    for i in np.flatnonzero(np.abs(z) > beyond):
        out.append({"rule": 1, "index": int(i), "side": 1 if z[i] > 0 else -1})
    # rule 2
    side = np.sign(z)
    side[side == 0] = 1.0
    run = 1
    for i in range(1, len(z)):
        if side[i] == side[i - 1]:
            run += 1
        else:
            run = 1
        if run >= run_side:
            out.append({"rule": 2, "index": int(i), "side": int(side[i])})
    # rule 3
    run_up = run_down = 1
    for i in range(1, len(z)):
        if z[i] > z[i - 1]:
            run_up += 1
            run_down = 1
        elif z[i] < z[i - 1]:
            run_down += 1
            run_up = 1
        else:
            run_up = run_down = 1
        if run_up >= run_trend:
            out.append({"rule": 3, "index": int(i), "direction": 1})
        if run_down >= run_trend:
            out.append({"rule": 3, "index": int(i), "direction": -1})
    # rule 4: alternating up/down
    signs = np.sign(np.diff(z))
    alt = 1
    for i in range(1, len(signs)):
        if signs[i] != 0 and signs[i] == -signs[i - 1]:
            alt += 1
        else:
            alt = 1
        if alt + 1 >= run_alt:
            out.append({"rule": 4, "index": int(i + 1)})
    # rule 5: 2 of 3 beyond 2 sigma same side
    for i in range(2, len(z)):
        window = z[i - 2:i + 1]
        for s in (1.0, -1.0):
            if np.sum(s * window > 2.0) >= 2:
                out.append({"rule": 5, "index": int(i), "side": int(s)})
                break
    # rule 6: 4 of 5 beyond 1 sigma same side
    for i in range(4, len(z)):
        window = z[i - 4:i + 1]
        for s in (1.0, -1.0):
            if np.sum(s * window > 1.0) >= 4:
                out.append({"rule": 6, "index": int(i), "side": int(s)})
                break
    out.sort(key=lambda r: (r["rule"], r["index"]))
    return out


@dataclass
class CapabilityResult:
    cp: float
    cpk: float
    pp: float
    ppk: float
    mean: float
    sigma_within: float
    sigma_overall: float
    lsl: float
    usl: float
    n: int = 0

    def summary(self) -> str:
        return (
            f"Process capability: Cp={self.cp:.3f}, Cpk={self.cpk:.3f}, Pp={self.pp:.3f}, "
            f"Ppk={self.ppk:.3f} (within sigma {self.sigma_within:.4f}, overall sigma {self.sigma_overall:.4f})"
        )


def process_capability(data: Any, lsl: float, usl: float, sigma_within: Optional[float] = None) -> CapabilityResult:
    """Process capability indices Cp/Cpk and process performance Pp/Ppk.

    ``data`` may be 1-D measurements (within sigma estimated from the average moving
    range / 1.128) or 2-D subgroups (``Rbar / d2``); ``sigma_within`` overrides the
    estimate. ``sigma_overall`` is the sample standard deviation of all observations.

    ```
    Cp  = (USL - LSL) / (6 sigma_within)      Cpk = min(USL - mu, mu - LSL) / (3 sigma_within)
    Pp  = (USL - LSL) / (6 sigma_overall)     Ppk = min(USL - mu, mu - LSL) / (3 sigma_overall)
    ```
    """
    if lsl >= usl:
        raise ValueError("require lsl < usl")
    a = np.asarray(data, dtype=float)
    if a.ndim == 2:
        X = _subgroups(a)
        n = X.shape[1]
        if n not in _d2:
            raise ValueError("subgroup size must be between 2 and 10")
        mean = float(X.mean())
        within = float((X.max(axis=1) - X.min(axis=1)).mean() / _d2[n])
        flat = X.ravel()
    elif a.ndim == 1:
        if a.size < 3 or np.any(~np.isfinite(a)):
            raise ValueError("need at least three finite measurements")
        mean = float(a.mean())
        mr = np.abs(np.diff(a))
        within = float(mr.mean() / 1.128)
        flat = a
    else:
        raise ValueError("data must be 1-D measurements or 2-D subgroups")
    if sigma_within is not None:
        if sigma_within <= 0:
            raise ValueError("sigma_within must be positive")
        within = float(sigma_within)
    if within <= 0:
        raise ValueError("within-subgroup sigma estimate is zero")
    overall = float(np.std(flat, ddof=1))
    if overall <= 0:
        raise ValueError("overall sigma estimate is zero")
    cp = (usl - lsl) / (6.0 * within)
    cpk = min(usl - mean, mean - lsl) / (3.0 * within)
    pp = (usl - lsl) / (6.0 * overall)
    ppk = min(usl - mean, mean - lsl) / (3.0 * overall)
    return CapabilityResult(float(cp), float(cpk), float(pp), float(ppk), mean, within, overall,
                            float(lsl), float(usl), int(flat.size))
