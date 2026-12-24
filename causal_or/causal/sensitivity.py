"""Sensitivity analysis for unmeasured confounding: E-values and Rosenbaum bounds."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import stats


# ---------------------------------------------------------------------------
# E-values (VanderWeele & Ding, 2017)
# ---------------------------------------------------------------------------
def e_value_rr(rr: float) -> float:
    """E-value for a risk ratio ``rr``: minimum strength of unmeasured confounding on the
    risk-ratio scale that could explain away the observed association."""
    if rr <= 0:
        raise ValueError("risk ratio must be positive")
    if rr < 1.0:
        rr = 1.0 / rr
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def e_value_standardized(d: float, se: Optional[float] = None, alpha: float = 0.05) -> Dict[str, float]:
    """E-value for a standardised mean difference ``d`` and optionally its confidence limit.

    Uses the VanderWeele-Ding transformation ``RR ~ exp(0.91 d)`` for continuous outcomes.
    When ``se`` is given, also returns the E-value for the confidence limit closest to the
    null (``d_lower = d - z * se``, set to 0 if the interval crosses zero).
    """
    if not np.isfinite(d):
        raise ValueError("d must be finite")

    def _ev(dd: float) -> float:
        if dd <= 0:
            return 1.0
        return e_value_rr(float(np.exp(0.91 * dd)))

    out = {"e_point": _ev(abs(d)) if d != 0 else 1.0}
    if d < 0:
        out["e_point"] = _ev(abs(d))
    if se is not None:
        if se < 0:
            raise ValueError("se must be non-negative")
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        if d >= 0:
            d_lo = d - z * se
        else:
            d_lo = abs(d) - z * se
        out["e_ci"] = _ev(d_lo) if d_lo > 0 else 1.0
        out["ci_bound"] = float(d_lo if d_lo > 0 else 0.0)
    return out


# ---------------------------------------------------------------------------
# Rosenbaum-style bounds for matched pairs (sign-test version)
# ---------------------------------------------------------------------------
@dataclass
class RosenbaumResult:
    gammas: List[float]
    p_upper: List[float]
    gamma_critical: Optional[float]
    alpha: float = 0.05
    n_pairs: int = 0
    n_positive: int = 0

    def summary(self) -> str:
        lines = [f"Rosenbaum bounds (sign-test, n_pairs={self.n_pairs}, positives={self.n_positive})"]
        for g, p in zip(self.gammas, self.p_upper):
            lines.append(f"  Gamma={g:.2f}: upper-bound one-sided p = {p:.4f}")
        if self.gamma_critical is None:
            lines.append("  not significant even at Gamma = 1")
        else:
            lines.append(f"  critical Gamma = {self.gamma_critical:.2f} (largest grid value with p < {self.alpha})")
        return "\n".join(lines)


def rosenbaum_bounds(
    paired_diffs: Any,
    gammas: Optional[Sequence[float]] = None,
    alpha: float = 0.05,
) -> RosenbaumResult:
    """Sensitivity of a matched-pair sign test to hidden bias of odds ratio ``Gamma``.

    Under a bias of magnitude ``Gamma``, a pair that looks favourable may be at most
    ``Gamma`` times as likely to be favourable as unfavourable; the worst case for
    finding an effect sets ``P(d_i > 0) = Gamma / (1 + Gamma)`` for every pair. The
    upper-bound p-value is then the tail probability of ``Binomial(m, Gamma/(1+Gamma))``
    at the observed number of positive differences ``m_pos`` among the ``m`` non-zero
    pairs. ``gamma_critical`` is the largest grid ``Gamma`` whose upper-bound p-value
    stays below ``alpha`` (``None`` if not even ``Gamma = 1`` is significant).
    """
    diffs = np.asarray(paired_diffs, dtype=float).reshape(-1)
    if diffs.size < 2:
        raise ValueError("need at least two paired differences")
    nonzero = diffs[np.abs(diffs) > 1e-12]
    m = nonzero.size
    m_pos = int(np.sum(nonzero > 0))
    if m == 0:
        raise ValueError("all paired differences are zero")
    if gammas is None:
        gammas = [1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
    gammas = [float(g) for g in gammas]
    if any(g < 1.0 for g in gammas):
        raise ValueError("Gamma values must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    p_upper = []
    for g in gammas:
        prob = g / (1.0 + g)
        p = float(stats.binom.sf(m_pos - 1, m, prob))
        p_upper.append(p)
    crit = None
    for g, p in zip(gammas, p_upper):
        if p < alpha:
            crit = g
    return RosenbaumResult(gammas=gammas, p_upper=p_upper, gamma_critical=crit,
                           alpha=float(alpha), n_pairs=m, n_positive=m_pos)


def minimum_detectable_bias(effect: float, se: float, alpha: float = 0.05) -> float:
    """Smallest additive bias (in effect units) that would make the estimate insignificant.

    Bias must move the estimate to the boundary of the two-sided CI: ``|effect| - z SE``.
    Negative values (effect at/below significance threshold) are clipped to 0.
    """
    if se < 0:
        raise ValueError("se must be non-negative")
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return float(max(abs(effect) - z * se, 0.0))
