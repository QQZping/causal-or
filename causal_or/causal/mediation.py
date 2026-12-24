"""Mediation analysis: natural direct and indirect effects with bootstrap inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class MediationResult:
    total: float
    direct: float
    indirect: float
    proportion: float
    se_total: float
    se_direct: float
    se_indirect: float
    se_proportion: float
    ci_total: Tuple[float, float]
    ci_direct: Tuple[float, float]
    ci_indirect: Tuple[float, float]
    ci_proportion: Tuple[float, float]
    n_boot: int
    n: int
    interaction: bool
    alpha: float = 0.05

    def summary(self) -> str:
        lines = [
            f"Mediation analysis (n={self.n}, bootstrap={self.n_boot}{', T*M interaction' if self.interaction else ''})",
            f"  total effect     : {self.total: .4f}  SE {self.se_total:.4f}  CI [{self.ci_total[0]:.4f}, {self.ci_total[1]:.4f}]",
            f"  direct (NDE)     : {self.direct: .4f}  SE {self.se_direct:.4f}  CI [{self.ci_direct[0]:.4f}, {self.ci_direct[1]:.4f}]",
            f"  indirect (NIE)   : {self.indirect: .4f}  SE {self.se_indirect:.4f}  CI [{self.ci_indirect[0]:.4f}, {self.ci_indirect[1]:.4f}]",
            f"  proportion med.  : {self.proportion: .4f}  SE {self.se_proportion:.4f}  CI [{self.ci_proportion[0]:.4f}, {self.ci_proportion[1]:.4f}]",
        ]
        return "\n".join(lines)


def _point_estimates(T: np.ndarray, M: np.ndarray, y: np.ndarray, X: np.ndarray, interaction: bool) -> Dict[str, float]:
    n = T.size
    Dm = np.column_stack([np.ones(n), T, X]) if X.shape[1] else np.column_stack([np.ones(n), T])
    gamma = np.linalg.lstsq(Dm, M, rcond=None)[0]
    a = float(gamma[1])  # T -> M
    # predicted M under T=0 for each unit (to average M(0) when interaction is present)
    Dm0 = Dm.copy()
    Dm0[:, 1] = 0.0
    m0_hat = float(np.mean(Dm0 @ gamma))
    if interaction:
        Dy = np.column_stack([np.ones(n), T, M, T * M, X]) if X.shape[1] else np.column_stack([np.ones(n), T, M, T * M])
    else:
        Dy = np.column_stack([np.ones(n), T, M, X]) if X.shape[1] else np.column_stack([np.ones(n), T, M])
    beta = np.linalg.lstsq(Dy, y, rcond=None)[0]
    c_prime = float(beta[1])
    b = float(beta[2])
    if interaction:
        d = float(beta[3])
        nde = c_prime + d * m0_hat
        nie = a * (b + d)
    else:
        nde = c_prime
        nie = a * b
    total = nde + nie
    prop = nie / total if abs(total) > 1e-12 else float("nan")
    return {"total": total, "direct": nde, "indirect": nie, "proportion": prop, "a": a, "b": b,
            "c_prime": c_prime}


class MediationAnalysis:
    """Linear mediation model ``T -> M -> Y`` with direct path ``T -> Y``.

    Models (with optional covariates ``X``):

    ```
    M = a0 + a T + X'g + e_M
    Y = b0 + c' T + b M + (+ d T*M) + X'h + e_Y
    ```

    Without interaction: ``NDE = c'``, ``NIE = a b``, total = ``c' + ab``.
    With exposure-mediator interaction the natural effects are
    ``NDE = c' + d E[M(0)]`` and ``NIE = a (b + d)`` where ``E[M(0)]`` is the average
    predicted mediator under no exposure.

    Standard errors and percentile confidence intervals come from a non-parametric
    bootstrap over individuals (the product ``a·b`` is not normally distributed, so a
    bootstrap is the standard inference for the indirect effect).
    """

    def __init__(self, n_boot: int = 200, seed: int = 0, alpha: float = 0.05, interaction: bool = False):
        if n_boot < 10:
            raise ValueError("n_boot must be >= 10")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        self.alpha = float(alpha)
        self.interaction = bool(interaction)

    def fit(self, T: Any, M: Any, y: Any, X: Any = None) -> "MediationAnalysis":
        t = np.asarray(T, dtype=float).reshape(-1)
        m = np.asarray(M, dtype=float).reshape(-1)
        yv = np.asarray(y, dtype=float).reshape(-1)
        n = t.size
        if not (m.size == n and yv.size == n):
            raise ValueError("T, M and y must have the same length")
        if n < 10:
            raise ValueError("need at least 10 observations")
        if np.any(~np.isfinite(t)) or np.any(~np.isfinite(m)) or np.any(~np.isfinite(yv)):
            raise ValueError("inputs must be finite")
        if X is None:
            Xa = np.zeros((n, 0))
        else:
            Xa = np.asarray(X, dtype=float)
            if Xa.ndim == 1:
                Xa = Xa.reshape(-1, 1)
            if Xa.shape[0] != n:
                raise ValueError("X must have one row per observation")
            if np.any(~np.isfinite(Xa)):
                raise ValueError("X must be finite")
        point = _point_estimates(t, m, yv, Xa, self.interaction)
        rng = np.random.default_rng(self.seed)
        keys = ("total", "direct", "indirect", "proportion")
        draws = {k: [] for k in keys}
        for _ in range(self.n_boot):
            idx = rng.integers(0, n, size=n)
            boot = _point_estimates(t[idx], m[idx], yv[idx], Xa[idx], self.interaction)
            for k in keys:
                draws[k].append(boot[k])
        z = float(1.959963984540054) if abs(self.alpha - 0.05) < 1e-12 else float(
            __import__("scipy").stats.norm.ppf(1 - self.alpha / 2)
        )
        out = {}
        for k in keys:
            arr = np.asarray(draws[k], dtype=float)
            finite = arr[np.isfinite(arr)]
            if finite.size < 2:
                finite = np.array([point[k], point[k]])
            out[k] = (point[k], float(np.std(finite, ddof=1)), float(np.quantile(finite, self.alpha / 2)),
                      float(np.quantile(finite, 1 - self.alpha / 2)))
        self.result_ = MediationResult(
            total=point["total"], direct=point["direct"], indirect=point["indirect"], proportion=point["proportion"],
            se_total=out["total"][1], se_direct=out["direct"][1], se_indirect=out["indirect"][1],
            se_proportion=out["proportion"][1],
            ci_total=(out["total"][2], out["total"][3]), ci_direct=(out["direct"][2], out["direct"][3]),
            ci_indirect=(out["indirect"][2], out["indirect"][3]),
            ci_proportion=(out["proportion"][2], out["proportion"][3]),
            n_boot=self.n_boot, n=int(n), interaction=self.interaction, alpha=self.alpha,
        )
        return self

    def estimate(self) -> MediationResult:
        if not hasattr(self, "result_"):
            raise RuntimeError("call fit() before estimate()")
        return self.result_

    def summary(self) -> str:
        return self.estimate().summary()
