"""Acceptance sampling: OC curves, producer/consumer risk and sampling plan design."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import stats


def _check_plan(n: float, c: int):
    n = int(n)
    c = int(c)
    if n < 1:
        raise ValueError("sample size must be >= 1")
    if c < 0 or c >= n:
        raise ValueError("acceptance number must satisfy 0 <= c < n")
    return n, c


def _p_grid(p: Any) -> np.ndarray:
    arr = np.asarray(p, dtype=float).reshape(-1)
    if arr.size == 0 or np.any((arr < 0) | (arr > 1)):
        raise ValueError("defective rates must lie in [0, 1]")
    return arr


def oc_curve(n: int, c: int, p_values: Any = None) -> Dict[str, np.ndarray]:
    """Operating characteristic curve ``Pa(p) = P(Binomial(n, p) <= c)``.

    Returns ``{"p": ..., "pa": ...}``; with ``p_values=None`` a 101-point grid on
    ``[0, 1]`` is used.
    """
    n, c = _check_plan(n, c)
    p = np.linspace(0.0, 1.0, 101) if p_values is None else _p_grid(p_values)
    pa = stats.binom.cdf(c, n, p)
    return {"p": p, "pa": np.asarray(pa, dtype=float)}


def acceptance_probability(n: int, c: int, p: Any) -> np.ndarray:
    """Probability of accepting a lot with defective fraction ``p``."""
    n, c = _check_plan(n, c)
    return np.asarray(stats.binom.cdf(c, n, _p_grid(p)), dtype=float)


def single_sampling_risks(n: int, c: int, aql: float, rql: float) -> Dict[str, float]:
    """Producer risk at the AQL and consumer risk at the RQL (LTPD) for plan (n, c).

    Producer risk ``alpha = 1 - Pa(AQL)`` (rejecting a good lot), consumer risk
    ``beta = Pa(RQL)`` (accepting a bad lot).
    """
    n, c = _check_plan(n, c)
    if not (0.0 < aql < rql < 1.0):
        raise ValueError("require 0 < aql < rql < 1")
    pa_aql = float(acceptance_probability(n, c, aql)[0])
    pa_rql = float(acceptance_probability(n, c, rql)[0])
    return {
        "n": n, "c": c, "pa_aql": pa_aql, "pa_rql": pa_rql,
        "producer_risk": 1.0 - pa_aql, "consumer_risk": pa_rql,
    }


def average_outgoing_quality(n: int, c: int, p: Any) -> np.ndarray:
    """Average outgoing quality ``AOQ(p) = p * Pa(p)`` (rectifying inspection, no screening cost)."""
    n, c = _check_plan(n, c)
    p_arr = _p_grid(p)
    return p_arr * acceptance_probability(n, c, p_arr)


def aoql(n: int, c: int, n_grid: int = 1001) -> Dict[str, float]:
    """Average outgoing quality limit: maximum of AOQ(p) over p in (0, 1)."""
    n, c = _check_plan(n, c)
    p = np.linspace(0.0, 1.0, n_grid)
    aoq = average_outgoing_quality(n, c, p)
    i = int(np.argmax(aoq))
    return {"aoql": float(aoq[i]), "worst_p": float(p[i]), "n": n, "c": c}


def average_total_inspection(n: int, c: int, p: float, lot_size: int) -> float:
    """Average total inspection per lot: ``n + (1 - Pa(p)) (N - n)``."""
    n, c = _check_plan(n, c)
    lot = int(lot_size)
    if lot <= n:
        raise ValueError("lot_size must exceed the sample size")
    pa = float(acceptance_probability(n, c, p)[0])
    return float(n + (1.0 - pa) * (lot - n))


def find_single_sampling_plan(
    aql: float,
    rql: float,
    producer_risk: float = 0.05,
    consumer_risk: float = 0.10,
    c_max: int = 40,
    n_max: int = 20000,
) -> Dict[str, float]:
    """Smallest-``n`` single sampling plan meeting both risk constraints.

    For a fixed acceptance number ``c``, ``Pa(rql)`` decreases with ``n``, so the
    consumer-risk condition defines a smallest admissible sample size ``n_min(c)``
    (found by binary search). The plan is admissible only if ``Pa(aql) >= 1 - alpha`` at
    ``n_min(c)`` (larger ``n`` would only reduce it). The admissible plan with the
    smallest ``n`` over ``c = 0..c_max`` is returned (ties go to the smaller ``c``).
    """
    if not (0.0 < aql < rql < 1.0):
        raise ValueError("require 0 < aql < rql < 1")
    if not (0.0 < producer_risk < 1.0) or not (0.0 < consumer_risk < 1.0):
        raise ValueError("risks must lie in (0, 1)")
    best: Optional[Dict[str, float]] = None
    for c in range(0, int(c_max) + 1):
        if stats.binom.cdf(c, int(n_max), rql) > consumer_risk + 1e-12:
            continue
        lo, hi = c + 1, int(n_max)
        while lo < hi:
            mid = (lo + hi) // 2
            if stats.binom.cdf(c, mid, rql) <= consumer_risk + 1e-12:
                hi = mid
            else:
                lo = mid + 1
        n = lo
        if stats.binom.cdf(c, n, aql) < 1.0 - producer_risk - 1e-12:
            continue
        if best is None or n < best["n"]:
            risks = single_sampling_risks(n, c, aql, rql)
            best = {**risks, "aql": float(aql), "rql": float(rql)}
    if best is None:
        raise ValueError("no single sampling plan found within the given limits")
    return best
