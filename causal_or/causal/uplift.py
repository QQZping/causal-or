"""Uplift modelling and targeting evaluation: Qini curves, AUUC and policy value."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from .base import CausalEstimate, as_2d, check_inputs
from .propensity import PropensityModel, clip_propensity


def _check_scores(score, T, y) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = np.asarray(score, dtype=float).reshape(-1)
    T = np.asarray(T, dtype=float).reshape(-1)
    Y = np.asarray(y, dtype=float).reshape(-1)
    if not (s.shape == T.shape == Y.shape):
        raise ValueError("score, T and y must have the same length")
    if s.size < 4:
        raise ValueError("need at least 4 observations")
    if not set(np.unique(T).tolist()).issubset({0.0, 1.0}) or np.unique(T).size < 2:
        raise ValueError("T must be binary with both arms present")
    return s, T, Y


def qini_curve(score, T, y) -> Tuple[np.ndarray, np.ndarray]:
    """Qini (cumulative uplift) curve for a scoring model.

    Customers are sorted by decreasing score. For the top-``k`` fraction the curve plots
    ``Y_treated(k) - Y_control(k) * n_treated(k) / n_control(k)``: the incremental number
    of successes (or outcome units) attributable to treating the selected group rather
    than a randomly chosen equally sized group.

    Returns ``(fraction, qini)`` both of length ``n``.
    """
    s, T, Y = _check_scores(score, T, y)
    order = np.argsort(-s, kind="stable")
    Ts, Ys = T[order], Y[order]
    cum_t = np.cumsum(Ts)
    cum_c = np.cumsum(1.0 - Ts)
    cum_y1 = np.cumsum(Ts * Ys)
    cum_y0 = np.cumsum((1.0 - Ts) * Ys)
    ratio = np.divide(cum_t, cum_c, out=np.zeros_like(cum_t), where=cum_c > 0)
    # before the first control appears the control mean is undefined; the curve then
    # only counts treated outcomes
    qini = np.where(cum_c > 0, cum_y1 - cum_y0 * ratio, cum_y1)
    frac = np.arange(1, len(s) + 1) / float(len(s))
    return frac, qini


def auuc(score, T, y) -> float:
    """Area under the Qini curve (trapezoidal rule over the top-k fraction)."""
    frac, q = qini_curve(score, T, y)
    return float(np.trapezoid(q, frac)) if hasattr(np, "trapezoid") else float(np.trapz(q, frac))


def random_auuc(T, y) -> float:
    """Expected AUUC of a random ranking (the no-information baseline)."""
    T = np.asarray(T, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    n1 = T.sum()
    n0 = (1 - T).sum()
    if n0 == 0 or n1 == 0:
        raise ValueError("both arms are required")
    # random ranking has expected qini(k) = k * n * (mean_y1 - mean_y0) * n1 / n? Use
    # linear curve from 0 to the full-sample Qini value.
    mean1 = float(y[T == 1].mean())
    mean0 = float(y[T == 0].mean())
    full = float(n1) * (mean1 - mean0)
    return float(0.5 * full)


def qini_coefficient(score, T, y) -> float:
    """Qini coefficient: AUUC minus the random-ranking baseline (positive is good)."""
    return auuc(score, T, y) - random_auuc(T, y)


def uplift_at_k(score, T, y, k: float = 0.1) -> float:
    """Uplift observed in the top ``k`` fraction of the scored population."""
    if not (0.0 < k <= 1.0):
        raise ValueError("k must be in (0, 1]")
    s, T, Y = _check_scores(score, T, y)
    n = len(s)
    m = max(1, int(np.ceil(k * n)))
    order = np.argsort(-s, kind="stable")[:m]
    Ts, Ys = T[order], Y[order]
    n1, n0 = Ts.sum(), (1 - Ts).sum()
    if n1 == 0 or n0 == 0:
        raise ValueError("top-k subset lacks one treatment arm; choose a larger k")
    return float(Ys[Ts == 1].mean() - Ys[Ts == 0].mean())


def _policy_scores(score, T, y, threshold: float, trim: float):
    s, T, Y = _check_scores(score, T, y)
    X = s.reshape(-1, 1)
    ps = PropensityModel().fit(X, T).predict_proba(X)
    e = clip_propensity(ps, trim, 1.0 - trim)
    m1 = _arm_mean_model(X, Y, T == 1, X)
    m0 = _arm_mean_model(X, Y, T == 0, X)
    return s, T, Y, e, m1, m0


def _arm_mean_model(X_fit, y_fit, mask, X_pred):
    """Simple ridge regression of y on score within an arm; robust fallback to mean."""
    if mask.sum() < 2:
        return np.full(X_pred.shape[0], float(y_fit[mask].mean()) if mask.any() else 0.0)
    Xtr = X_fit[mask]
    ytr = y_fit[mask]
    xm, ym = Xtr.mean(axis=0), ytr.mean()
    Xc = Xtr - xm
    denom = float((Xc ** 2).sum()) + 1.0
    coef = (Xc.T @ (ytr - ym)) / denom
    return ym + (X_pred - xm) @ coef


@dataclass
class PolicyValue:
    value: float
    se: float
    treat_fraction: float
    threshold: float
    alpha: float = 0.05

    @property
    def ci(self):
        z = 1.959963984540054 if self.alpha == 0.05 else None
        if z is None:
            from scipy import stats

            z = stats.norm.ppf(1 - self.alpha / 2)
        return (self.value - z * self.se, self.value + z * self.se)

    def summary(self) -> str:
        lo, hi = self.ci
        return (
            f"policy value = {self.value:.4f} (SE {self.se:.4f}, CI [{lo:.4f}, {hi:.4f}]), "
            f"treats {100 * self.treat_fraction:.1f}% of population (threshold {self.threshold:g})"
        )


def evaluate_policy(score, T, y, threshold: float = 0.0, trim: float = 0.01, alpha: float = 0.05) -> PolicyValue:
    """AIPW estimate of the value of the targeting policy ``treat iff score > threshold``.

    The policy value is ``E[ Y(pi(X)) ]``. The doubly robust score for each unit is
    ``m_pi(x) + I(pi=1) T (y - m1)/e + I(pi=0) (1-T)(y - m0)/(1-e)`` with ``m_pi = m1`` or
    ``m0`` according to the policy decision. Outcome regressions are linear in the score
    (ridge-stabilised), propensity is logistic in the score.
    """
    s, T, Y, e, m1, m0 = _policy_scores(score, T, y, threshold, trim)
    treat = (s > threshold).astype(float)
    m_pi = np.where(treat > 0, m1, m0)
    psi = m_pi + treat * T * (Y - m1) / e + (1.0 - treat) * (1.0 - T) * (Y - m0) / (1.0 - e)
    return PolicyValue(
        value=float(np.mean(psi)),
        se=float(np.std(psi, ddof=1) / np.sqrt(len(psi))),
        treat_fraction=float(treat.mean()),
        threshold=float(threshold),
        alpha=alpha,
    )


def best_threshold(score, T, y, grid: Optional[np.ndarray] = None) -> Tuple[float, PolicyValue]:
    """Search a threshold grid maximising the estimated policy value (in-sample)."""
    s = np.asarray(score, dtype=float).reshape(-1)
    if grid is None:
        grid = np.unique(np.quantile(s, np.linspace(0.05, 0.95, 19)))
    best_t, best_v = 0.0, None
    for t in grid:
        v = evaluate_policy(s, T, y, threshold=float(t))
        if best_v is None or v.value > best_v.value:
            best_t, best_v = float(t), v
    return best_t, best_v  # type: ignore[return-value]


class UpliftModel:
    """Convenience wrapper: fit a meta-learner and expose CATE scores for targeting."""

    def __init__(self, learner: str = "t", model: Any = None):
        if learner not in ("t", "x", "s"):
            raise ValueError("learner must be 't', 'x' or 's'")
        self.learner = learner
        self.model = model
        self._est = None

    def fit(self, X: Any, T: Any, y: Any) -> "UpliftModel":
        from .outcome import SLearner, TLearner, XLearner

        cls = {"t": TLearner, "x": XLearner, "s": SLearner}[self.learner]
        self._est = cls(model=self.model).fit(X, T, y)
        return self

    def score(self, X: Any) -> np.ndarray:
        if self._est is None:
            raise RuntimeError("call fit() before score()")
        return self._est.predict_cate(X)

    def evaluate(self, X: Any, T: Any, y: Any, k: float = 0.1) -> Dict[str, float]:
        s = self.score(X)
        return {
            "auuc": auuc(s, T, y),
            "qini_coefficient": qini_coefficient(s, T, y),
            f"uplift_at_{k:g}": uplift_at_k(s, T, y, k),
        }
