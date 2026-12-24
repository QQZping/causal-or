"""Survival analysis for time-to-event industrial data: KM, log-rank, Cox PH and RMST."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _check_time_event(time: Any, event: Any = None) -> Tuple[np.ndarray, np.ndarray]:
    t = np.asarray(time, dtype=float).reshape(-1)
    if t.size < 2:
        raise ValueError("need at least two observations")
    if np.any(~np.isfinite(t)) or np.any(t < 0):
        raise ValueError("survival times must be finite and non-negative")
    if event is None:
        e = np.ones(t.size, dtype=bool)
    else:
        ev = np.asarray(event).reshape(-1)
        if ev.size != t.size:
            raise ValueError("event must have the same length as time")
        e = ev.astype(bool)
    if e.sum() < 1:
        raise ValueError("at least one event is required")
    return t, e


# ---------------------------------------------------------------------------
# Kaplan-Meier
# ---------------------------------------------------------------------------
@dataclass
class KaplanMeierResult:
    times: np.ndarray            # distinct event times
    survival: np.ndarray         # S(t) at those times
    at_risk: np.ndarray
    events: np.ndarray
    var: np.ndarray              # Greenwood variance of S(t)
    ci_low: np.ndarray
    ci_high: np.ndarray
    median: float
    n: int
    n_events: int
    alpha: float = 0.05

    def evaluate(self, t: float) -> float:
        """Right-continuous survival probability at arbitrary time ``t``."""
        idx = np.searchsorted(self.times, t, side="right") - 1
        if idx < 0:
            return 1.0
        return float(self.survival[idx])

    def summary(self) -> str:
        return (
            f"Kaplan-Meier: n={self.n}, events={self.n_events}, median={self.median:.4g}, "
            f"S(last event)={self.survival[-1]:.4f}"
        )


def kaplan_meier(time: Any, event: Any = None, alpha: float = 0.05) -> KaplanMeierResult:
    """Kaplan-Meier survival curve with Greenwood variance and log-log confidence bands.

    At each distinct event time ``t`` with ``n_i`` subjects still at risk and ``d_i``
    events, ``S(t) = prod_{t_i <= t} (1 - d_i / n_i)`` and the Greenwood variance is
    ``S(t)^2 * sum d_i / (n_i (n_i - d_i))``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    t, e = _check_time_event(time, event)
    uniq = np.unique(t[e])
    survival, var, at_risk, events = [], [], [], []
    s = 1.0
    g = 0.0
    for ti in uniq:
        ni = int(np.sum(t >= ti))
        di = int(np.sum((t == ti) & e))
        at_risk.append(ni)
        events.append(di)
        if ni == 0:
            continue
        s *= 1.0 - di / ni
        if ni - di > 0:
            g += di / (ni * (ni - di))
        survival.append(s)
        var.append(s * s * g)
    times = np.asarray(uniq, dtype=float)
    S = np.asarray(survival, dtype=float)
    V = np.asarray(var, dtype=float)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    # log-log transform for the confidence band (avoids intervals outside [0, 1])
    lo = np.empty_like(S)
    hi = np.empty_like(S)
    for i in range(S.size):
        si, vi = S[i], V[i]
        if si <= 0.0:
            lo[i], hi[i] = 0.0, 0.0
        elif si >= 1.0 or vi <= 0.0:
            lo[i], hi[i] = si, si
        else:
            se_ll = np.sqrt(vi) / (si * abs(np.log(si)))
            lo[i] = si ** np.exp(z * se_ll)
            hi[i] = si ** np.exp(-z * se_ll)
    below = np.flatnonzero(S <= 0.5)
    median = float(times[below[0]]) if below.size else float("nan")
    return KaplanMeierResult(times=times, survival=S, at_risk=np.asarray(at_risk), events=np.asarray(events),
                             var=V, ci_low=lo, ci_high=hi, median=median, n=int(t.size),
                             n_events=int(e.sum()), alpha=float(alpha))


def nelson_aalen(time: Any, event: Any = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nelson-Aalen cumulative hazard ``H(t) = sum d_i / n_i`` and its variance."""
    t, e = _check_time_event(time, event)
    uniq = np.unique(t[e])
    H, V = [], []
    h = 0.0
    v = 0.0
    for ti in uniq:
        ni = int(np.sum(t >= ti))
        di = int(np.sum((t == ti) & e))
        h += di / ni
        v += di / (ni * ni)
        H.append(h)
        V.append(v)
    return np.asarray(uniq, dtype=float), np.asarray(H), np.asarray(V)


# ---------------------------------------------------------------------------
# Log-rank test
# ---------------------------------------------------------------------------
@dataclass
class LogRankResult:
    statistic: float
    df: int
    p_value: float
    observed: np.ndarray
    expected: np.ndarray
    groups: List[str] = field(default_factory=list)

    def summary(self) -> str:
        return f"Log-rank: chi2={self.statistic:.4f} (df={self.df}), p={self.p_value:.4g}"


def logrank_test(time: Any, event: Any, group: Any) -> LogRankResult:
    """K-group log-rank test comparing survival distributions.

    The test statistic is ``(O - E)' V^+ (O - E) ~ chi2(k-1)`` where at every distinct
    event time the hypergeometric mean and covariance of the group event counts are
    accumulated (equivalent to the score test of a Cox model with group indicators).
    """
    t, e = _check_time_event(time, event)
    g_raw = np.asarray(group).reshape(-1)
    if g_raw.size != t.size:
        raise ValueError("group must have the same length as time")
    levels = np.unique(g_raw)
    k = levels.size
    if k < 2:
        raise ValueError("need at least two groups")
    if k == 2:
        O = np.zeros(2)
        E = np.zeros(2)
        V = np.zeros((2, 2))
    else:
        O = np.zeros(k)
        E = np.zeros(k)
        V = np.zeros((k, k))
    for ti in np.unique(t[e]):
        at_risk = t >= ti
        n = int(at_risk.sum())
        d = int(np.sum((t == ti) & e))
        if n <= 1 or d == 0:
            continue
        n_g = np.array([int(np.sum(at_risk & (g_raw == lv))) for lv in levels], dtype=float)
        d_g = np.array([int(np.sum((t == ti) & e & (g_raw == lv))) for lv in levels], dtype=float)
        O += d_g
        E += d * n_g / n
        factor = d * (n - d) / (n - 1.0)
        for a in range(k):
            for b in range(k):
                if a == b:
                    V[a, b] += factor * (n_g[a] / n) * (1.0 - n_g[a] / n)
                else:
                    V[a, b] -= factor * (n_g[a] / n) * (n_g[b] / n)
    diff = O - E
    # drop one redundant group (sums to zero)
    Vr = V[:-1, :-1]
    dr = diff[:-1]
    stat = float(dr @ np.linalg.pinv(Vr) @ dr)
    df = k - 1
    p = float(stats.chi2.sf(stat, df))
    return LogRankResult(stat, df, p, O, E, [str(v) for v in levels])


# ---------------------------------------------------------------------------
# Restricted mean survival time
# ---------------------------------------------------------------------------
@dataclass
class RMSTResult:
    tau: float
    rmst: float
    se: float
    ci_low: float
    ci_high: float
    alpha: float = 0.05

    def summary(self) -> str:
        return f"RMST(tau={self.tau:g}) = {self.rmst:.4f} (SE {self.se:.4f}, CI [{self.ci_low:.4f}, {self.ci_high:.4f}])"


def rmst(time: Any, event: Any = None, tau: Optional[float] = None, alpha: float = 0.05) -> RMSTResult:
    """Restricted mean survival time ``int_0^tau S(t) dt`` with Greenwood-based variance.

    The variance follows from the influence of the KM estimator:
    ``Var(RMST) = sum_i [int_{t_i}^{tau} S(u) du]^2 * d_i / (n_i (n_i - d_i))``.
    """
    t, e = _check_time_event(time, event)
    if tau is None:
        tau = float(np.max(t))
    if tau <= 0:
        raise ValueError("tau must be positive")
    km = kaplan_meier(t, e, alpha=alpha)
    times, S = km.times, km.survival
    # step-function integral of S on [0, tau]; S stays at its last value beyond the last event
    area = 0.0
    prev_t, prev_s = 0.0, 1.0
    for ti, si in zip(times, S):
        if ti >= tau:
            break
        area += prev_s * (ti - prev_t)
        prev_t, prev_s = ti, si
    area += prev_s * (tau - prev_t)
    # Greenwood-type variance of the integral
    var = 0.0
    for i, ti in enumerate(times):
        if ti >= tau:
            break
        si = S[i]
        tail = 0.0
        tt, ss = ti, si
        for tj, sj in zip(times[i + 1:], S[i + 1:]):
            if tj >= tau:
                break
            tail += ss * (tj - tt)
            tt, ss = tj, sj
        tail += ss * (tau - tt)
        n_i = int(np.sum(t >= ti))
        d_i = int(np.sum((t == ti) & e))
        if n_i - d_i > 0:
            var += tail * tail * d_i / (n_i * (n_i - d_i))
    se = float(np.sqrt(max(var, 0.0)))
    z = float(stats.norm.ppf(1 - alpha / 2))
    return RMSTResult(float(tau), float(area), se, float(area - z * se), float(area + z * se), alpha)


def rmst_difference(time: Any, event: Any, group: Any, tau: Optional[float] = None, alpha: float = 0.05) -> Dict[str, float]:
    """Difference in RMST between group 1 and group 0 (a collapsible causal effect measure).

    Under randomisation of the group, ``RMST(1) - RMST(0)`` is the average number of time
    units gained by group 1 up to ``tau``.
    """
    t, e = _check_time_event(time, event)
    g = np.asarray(group).reshape(-1)
    if not set(np.unique(g).tolist()).issubset({0, 1}):
        raise ValueError("group must be binary 0/1")
    if np.unique(g).size < 2:
        raise ValueError("both groups are required")
    r1 = rmst(t[g == 1], e[g == 1], tau, alpha)
    r0 = rmst(t[g == 0], e[g == 0], tau, alpha)
    diff = r1.rmst - r0.rmst
    se = float(np.sqrt(r1.se ** 2 + r0.se ** 2))
    z = float(stats.norm.ppf(1 - alpha / 2))
    return {
        "tau": float(r1.tau), "rmst_treated": r1.rmst, "rmst_control": r0.rmst,
        "difference": float(diff), "se": se, "ci_low": float(diff - z * se), "ci_high": float(diff + z * se),
        "p_value": float(2 * stats.norm.sf(abs(diff / se))) if se > 0 else float("nan"),
    }


# ---------------------------------------------------------------------------
# Cox proportional hazards
# ---------------------------------------------------------------------------
@dataclass
class CoxResult:
    coef: np.ndarray
    se: np.ndarray
    z: np.ndarray
    p_value: np.ndarray
    hazard_ratio: np.ndarray
    hr_ci_low: np.ndarray
    hr_ci_high: np.ndarray
    loglik: float
    loglik_null: float
    concordance: float
    n: int
    n_events: int
    names: List[str]
    alpha: float = 0.05
    iterations: int = 0

    def summary(self) -> str:
        lines = [f"Cox PH: n={self.n}, events={self.n_events}, loglik={self.loglik:.3f}, "
                 f"concordance={self.concordance:.3f}"]
        for i, name in enumerate(self.names):
            lines.append(
                f"  {name:>10s}: coef={self.coef[i]: .4f} (SE {self.se[i]:.4f}) HR={self.hazard_ratio[i]:.4f} "
                f"[{self.hr_ci_low[i]:.4f}, {self.hr_ci_high[i]:.4f}] p={self.p_value[i]:.4g}"
            )
        return "\n".join(lines)


class CoxPH:
    """Cox proportional hazards model fitted by Newton-Raphson (Breslow ties).

    Partial log-likelihood for events at times ``t_i`` with risk sets ``R_i``:
    ``l(beta) = sum_i [x_i'beta - log sum_{j in R_i} exp(x_j'beta)]`` (Breslow handles
    ties by using the full risk set for each tied event). The covariance is the inverse
    observed information ``(-H)^{-1}``.
    """

    def __init__(self, alpha: float = 0.05, max_iter: int = 100, tol: float = 1e-8):
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, X: Any, time: Any, event: Any = None, names: Optional[List[str]] = None) -> "CoxPH":
        t, e = _check_time_event(time, event)
        Xa = np.asarray(X, dtype=float)
        if Xa.ndim == 1:
            Xa = Xa.reshape(-1, 1)
        if Xa.shape[0] != t.size:
            raise ValueError("X and time must have the same number of rows")
        if np.any(~np.isfinite(Xa)):
            raise ValueError("X must be finite")
        n, p = Xa.shape
        if p == 0:
            raise ValueError("X needs at least one column")
        if names is None:
            names = [f"x{j}" for j in range(p)]
        if len(names) != p:
            raise ValueError("names length mismatch")
        # centre and scale for numerical stability; transform coefficients back
        mu = Xa.mean(axis=0)
        sd = Xa.std(axis=0)
        sd[sd <= 1e-12] = 1.0
        Xs = (Xa - mu) / sd

        # order by decreasing time, process tied event times as groups
        order = np.lexsort((-e.astype(int), -t))  # time descending; events before censored at same time
        ts = t[order]
        es = e[order]
        Xo = Xs[order]

        def loglik_grad_hess(beta):
            eta = Xo @ beta
            exp_eta = np.exp(np.clip(eta, -50, 50))
            ll = 0.0
            grad = np.zeros(p)
            hess = np.zeros((p, p))
            # cumulative sums over sorted-descending times
            # S0[i] = sum_{j<=i} exp_eta[j], S1[i] = sum exp_eta*x, S2[i] = sum exp_eta*x x'
            s0 = np.cumsum(exp_eta)
            s1 = np.cumsum(exp_eta[:, None] * Xo, axis=0)
            s2 = np.cumsum(exp_eta[:, None, None] * Xo[:, :, None] * Xo[:, None, :], axis=0)
            i = 0
            while i < n:
                j = i
                while j + 1 < n and ts[j + 1] == ts[i]:
                    j += 1
                # block i..j shares the same time; risk set includes all rows <= j
                d_block = int(es[i:j + 1].sum())
                if d_block > 0:
                    last = j
                    S0 = s0[last]
                    S1 = s1[last]
                    S2 = s2[last]
                    mean_x = S1 / S0
                    ev_idx = i + np.flatnonzero(es[i:j + 1])
                    ll += float((Xo[ev_idx] @ beta).sum()) - d_block * np.log(S0)
                    grad += Xo[ev_idx].sum(axis=0) - d_block * mean_x
                    hess -= d_block * (S2 / S0 - np.outer(mean_x, mean_x))
                i = j + 1
            return ll, grad, hess

        beta = np.zeros(p)
        ll, grad, hess = loglik_grad_hess(beta)
        ll_null = ll
        it = 0
        for it in range(1, self.max_iter + 1):
            try:
                step = np.linalg.solve(-hess + 1e-10 * np.eye(p), grad)
            except np.linalg.LinAlgError:  # pragma: no cover
                step = np.linalg.lstsq(-hess, grad, rcond=None)[0]
            # step halving to guarantee an increase in the partial likelihood
            alpha_step = 1.0
            new_beta = beta + step
            new_ll, new_grad, new_hess = loglik_grad_hess(new_beta)
            while new_ll < ll - 1e-10 and alpha_step > 1e-6:
                alpha_step *= 0.5
                new_beta = beta + alpha_step * step
                new_ll, new_grad, new_hess = loglik_grad_hess(new_beta)
            beta, ll, grad, hess = new_beta, new_ll, new_grad, new_hess
            if float(np.max(np.abs(alpha_step * step))) < self.tol:
                break
        cov_s = np.linalg.pinv(-hess)
        # back-transform to original covariate scale
        coef = beta / sd
        se = np.sqrt(np.maximum(np.diag(cov_s), 0.0)) / sd
        z = coef / se
        pval = 2.0 * stats.norm.sf(np.abs(z))
        zc = float(stats.norm.ppf(1 - self.alpha / 2))
        hr = np.exp(coef)
        self.result_ = CoxResult(
            coef=np.asarray(coef), se=np.asarray(se), z=np.asarray(z), p_value=np.asarray(pval),
            hazard_ratio=np.asarray(hr), hr_ci_low=np.exp(coef - zc * se), hr_ci_high=np.exp(coef + zc * se),
            loglik=float(ll), loglik_null=float(ll_null),
            concordance=_concordance(t, e, Xa @ coef), n=int(n), n_events=int(e.sum()),
            names=list(names), alpha=self.alpha, iterations=it,
        )
        return self

    def estimate(self) -> CoxResult:
        if not hasattr(self, "result_"):
            raise RuntimeError("call fit() before estimate()")
        return self.result_

    def summary(self) -> str:
        return self.estimate().summary()


def _concordance(time: np.ndarray, event: np.ndarray, risk_score: np.ndarray) -> float:
    """Harrell's concordance index for a linear predictor."""
    n = time.size
    concordant = 0.0
    comparable = 0.0
    for i in range(n):
        if not event[i]:
            continue
        for j in range(n):
            if time[j] > time[i]:
                comparable += 1.0
                if risk_score[i] > risk_score[j]:
                    concordant += 1.0
                elif risk_score[i] == risk_score[j]:
                    concordant += 0.5
    if comparable == 0:
        return float("nan")
    return float(concordant / comparable)


def cox_ph(X: Any, time: Any, event: Any = None, alpha: float = 0.05, names: Optional[List[str]] = None) -> CoxResult:
    """Convenience wrapper around :class:`CoxPH`."""
    return CoxPH(alpha=alpha).fit(X, time, event, names=names).estimate()
