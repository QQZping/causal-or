"""Nearest-neighbour matching on the propensity score or on standardised covariates."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .base import CausalEstimate, as_2d, check_inputs
from .propensity import PropensityModel


class NearestNeighborMatching:
    """k-nearest-neighbour matching estimator (default: ATT via propensity score).

    Parameters
    ----------
    k : int
        Number of controls matched to each treated unit.
    caliper : float
        Maximum distance in units of the matching-score standard deviation. ``None``
        disables the caliper.
    metric : {"propensity", "mahalanobis"}
        ``"propensity"`` matches on the logit propensity score (recommended when p is
        moderate/large). ``"mahalanobis"`` matches on standardised covariates
        (Euclidean distance on z-scores, a diagonal approximation of the Mahalanobis
        metric that avoids inverting a possibly singular covariance matrix).
    replace : bool
        Whether controls can be reused across treated units.
    n_boot : int
        Bootstrap replications over matched pairs for the standard error.
    """

    def __init__(
        self,
        k: int = 1,
        caliper: Optional[float] = 0.2,
        metric: str = "propensity",
        replace: bool = True,
        estimand: str = "ATT",
        n_boot: int = 200,
        seed: int = 0,
        alpha: float = 0.05,
    ):
        if k < 1:
            raise ValueError("k must be >= 1")
        if metric not in ("propensity", "mahalanobis"):
            raise ValueError("metric must be 'propensity' or 'mahalanobis'")
        if estimand != "ATT":
            raise ValueError("NearestNeighborMatching currently targets the ATT only")
        if caliper is not None and caliper <= 0:
            raise ValueError("caliper must be positive or None")
        self.k = int(k)
        self.caliper = caliper
        self.metric = metric
        self.replace = bool(replace)
        self.estimand = estimand
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        self.alpha = float(alpha)

    # -- internals ----------------------------------------------------------
    def _score(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        if self.metric == "propensity":
            self.propensity_model_ = PropensityModel().fit(X, T)
            e = self.propensity_model_.predict_proba(X)
            return np.log(e / (1.0 - e))
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd == 0] = 1.0
        Z = (X - mu) / sd
        self._Z = Z
        return Z  # type: ignore[return-value]

    def _pair_differences(self, score: np.ndarray, T: np.ndarray, y: np.ndarray):
        treated = np.flatnonzero(T == 1)
        controls = np.flatnonzero(T == 0)
        if self.metric == "propensity":
            s = score.reshape(-1)
            ctrl_pts = s[controls].reshape(-1, 1)
            treated_pts = s[treated].reshape(-1, 1)
        else:
            ctrl_pts = score[controls]
            treated_pts = score[treated]
        sd = float(np.std(score))
        if sd <= 0:
            sd = 1.0
        used = np.zeros(len(controls), dtype=bool)
        diffs, matched_ids, n_matched = [], [], 0
        # distance matrix (n_treated x n_controls)
        d2 = (
            np.sum(treated_pts**2, axis=1)[:, None]
            + np.sum(ctrl_pts**2, axis=1)[None, :]
            - 2.0 * treated_pts @ ctrl_pts.T
        )
        d = np.sqrt(np.maximum(d2, 0.0)) / sd
        order_all = np.argsort(d, axis=1)
        for row, ti in enumerate(treated):
            order = order_all[row]
            if not self.replace:
                avail = order[~used[order]]
            else:
                avail = order
            chosen = []
            for cj in avail:
                if self.caliper is not None and d[row, cj] > self.caliper:
                    break
                chosen.append(cj)
                if len(chosen) >= self.k:
                    break
            if not chosen:
                continue
            if not self.replace:
                used[chosen] = True
            ctrl_y = y[controls[chosen]]
            diffs.append(y[ti] - ctrl_y.mean())
            matched_ids.append((ti, controls[chosen]))
            n_matched += 1
        return np.asarray(diffs, dtype=float), matched_ids, n_matched, len(treated)

    def fit(self, X: Any, T: Any, y: Any) -> "NearestNeighborMatching":
        X, T, y = check_inputs(X, T, y)
        score = self._score(X, T)
        diffs, matched_ids, n_matched, n_treated = self._pair_differences(score, T, y)
        if n_matched == 0:
            raise ValueError("no treated units could be matched; relax the caliper or metric")
        theta = float(np.mean(diffs))
        # bootstrap over matched treated units
        rng = np.random.default_rng(self.seed)
        m = len(diffs)
        boots = np.empty(self.n_boot)
        for b in range(self.n_boot):
            idx = rng.integers(0, m, size=m)
            boots[b] = diffs[idx].mean()
        se = float(np.std(boots, ddof=1))
        detail = {
            "n_treated": int(n_treated),
            "n_matched_treated": int(n_matched),
            "match_rate": float(n_matched / n_treated),
            "k": self.k,
            "caliper": -1.0 if self.caliper is None else float(self.caliper),
            "metric": self.metric,
            "replace": self.replace,
            "n_control_used": int(len({c for _, cs in matched_ids for c in cs})),
        }
        self.matched_ids_ = matched_ids
        self.pair_diffs_ = diffs
        self.estimate_ = CausalEstimate(
            estimand=self.estimand,
            estimate=theta,
            method=f"nn-matching-{self.metric}",
            se=se,
            alpha=self.alpha,
            n=int(len(T)),
            detail=detail,
        )
        return self

    def estimate(self) -> CausalEstimate:
        if not hasattr(self, "estimate_"):
            raise RuntimeError("call fit() before estimate()")
        return self.estimate_

    def summary(self) -> str:
        return self.estimate().summary()
