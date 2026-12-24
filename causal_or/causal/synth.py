"""Synthetic control method with placebo permutation inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize


def _simplex_weights(target: np.ndarray, donors: np.ndarray, start: Optional[np.ndarray] = None) -> np.ndarray:
    """Minimise ``||target - donors @ w||^2`` over the probability simplex."""
    T0, J = donors.shape
    if J == 0:
        raise ValueError("donor pool is empty")
    if J == 1:
        return np.array([1.0])
    x0 = np.full(J, 1.0 / J) if start is None else start
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * J

    def obj(w):
        r = target - donors @ w
        return float(r @ r)

    def grad(w):
        return -2.0 * donors.T @ (target - donors @ w)

    res = minimize(obj, x0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 300, "ftol": 1e-10})
    w = np.clip(res.x, 0.0, 1.0)
    s = w.sum()
    if s <= 0:
        return np.full(J, 1.0 / J)
    return w / s


@dataclass
class SyntheticControlResult:
    att: float
    weights: np.ndarray
    donor_names: List[str]
    gap: np.ndarray             # post-period gap (treated - synthetic)
    pre_rmspe: float
    post_rmspe: float
    rmspe_ratio: float
    placebo_p: Optional[float]
    placebo_ratios: List[float] = field(default_factory=list)
    pre_gap: Optional[np.ndarray] = None
    n_pre: int = 0

    def summary(self) -> str:
        lines = [
            f"Synthetic control: ATT = {self.att:.4f} (post RMSPE {self.post_rmspe:.4f}, pre RMSPE {self.pre_rmspe:.4f}, ratio {self.rmspe_ratio:.2f})",
            f"  pre periods: {self.n_pre}, donors: {len(self.donor_names)}",
        ]
        if self.placebo_p is not None:
            lines.append(f"  placebo permutation p-value: {self.placebo_p:.4f}")
        order = np.argsort(-self.weights)
        top = [(self.donor_names[i], float(self.weights[i])) for i in order if self.weights[i] > 1e-4][:5]
        lines.append("  top weights: " + ", ".join(f"{n}={w:.3f}" for n, w in top))
        return "\n".join(lines)


class SyntheticControl:
    """Synthetic control estimator for a single treated unit and many donors.

    Parameters
    ----------
    n_pre : int
        Number of pre-treatment periods (rows at the top of the panel).
    placebo : bool
        Whether to run leave-one-out placebo tests for permutation inference.
    """

    def __init__(self, n_pre: int, placebo: bool = True, alpha: float = 0.05):
        if n_pre < 2:
            raise ValueError("n_pre must be >= 2")
        self.n_pre = int(n_pre)
        self.placebo = bool(placebo)
        self.alpha = float(alpha)

    @staticmethod
    def _fit_weights(Y: np.ndarray, n_pre: int) -> np.ndarray:
        treated = Y[:n_pre, 0]
        donors = Y[:n_pre, 1:]
        return _simplex_weights(treated, donors)

    def fit(self, Y: Any, donor_names: Optional[List[str]] = None) -> "SyntheticControl":
        Y = np.asarray(Y, dtype=float)
        if Y.ndim != 2:
            raise ValueError("Y must be a (periods x units) matrix with the treated unit in column 0")
        T, N = Y.shape
        if N < 3:
            raise ValueError("need the treated unit plus at least two donors")
        if not (2 <= self.n_pre < T):
            raise ValueError("n_pre must leave at least one post-treatment period")
        if np.any(~np.isfinite(Y)):
            raise ValueError("Y contains non-finite entries")
        names = list(donor_names) if donor_names is not None else [f"donor_{j}" for j in range(N - 1)]
        if len(names) != N - 1:
            raise ValueError("donor_names must have one name per donor column")
        w = self._fit_weights(Y, self.n_pre)
        synth = Y[:, 1:] @ w
        gap = Y[:, 0] - synth
        pre_gap = gap[: self.n_pre]
        post_gap = gap[self.n_pre:]
        pre_rmspe = float(np.sqrt(np.mean(pre_gap ** 2)))
        post_rmspe = float(np.sqrt(np.mean(post_gap ** 2)))
        ratio = post_rmspe / pre_rmspe if pre_rmspe > 1e-12 else float("inf")
        att = float(np.mean(post_gap))

        placebo_p = None
        ratios: List[float] = []
        if self.placebo:
            # in-space placebos: pretend each donor is treated. The donor pool for a
            # placebo must come from the *actual* donor columns only: including the
            # truly treated unit would let every pseudo-treated donor be fitted almost
            # perfectly through the treated unit's own synthetic combination, which
            # collapses the placebo distribution onto the treated RMSPE ratio.
            donor_cols = list(range(1, N))
            for j in range(N - 1):
                cols = [c for c in donor_cols if c != j + 1]
                Yj = Y[:, cols]
                wj = self._fit_weights(Yj, self.n_pre)
                gapj = Yj[:, 0] - Yj[:, 1:] @ wj
                pre_j = gapj[: self.n_pre]
                post_j = gapj[self.n_pre:]
                r_pre = float(np.sqrt(np.mean(pre_j ** 2)))
                r_post = float(np.sqrt(np.mean(post_j ** 2)))
                r = r_post / r_pre if r_pre > 1e-12 else float("inf")
                ratios.append(r)
            placebo_p = float(np.mean(np.array(ratios) >= ratio - 1e-12))
        self.result_ = SyntheticControlResult(
            att=att,
            weights=w,
            donor_names=names,
            gap=post_gap,
            pre_rmspe=pre_rmspe,
            post_rmspe=post_rmspe,
            rmspe_ratio=ratio,
            placebo_p=placebo_p,
            placebo_ratios=ratios,
            pre_gap=pre_gap,
            n_pre=self.n_pre,
        )
        return self

    def estimate(self) -> SyntheticControlResult:
        if not hasattr(self, "result_"):
            raise RuntimeError("call fit() first")
        return self.result_

    def summary(self) -> str:
        return self.estimate().summary()
