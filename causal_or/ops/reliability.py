"""Reliability engineering: Weibull life models, maintenance intervals and residual life."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate, optimize, special


@dataclass
class WeibullFit:
    """Maximum-likelihood Weibull life distribution ``F(t) = 1 - exp(-(t/eta)^beta)``."""

    beta: float
    eta: float
    loglik: float
    n: int
    n_failures: int
    converged: bool = True

    def reliability(self, t):
        t = np.asarray(t, dtype=float)
        return np.exp(-((np.maximum(t, 0.0) / self.eta) ** self.beta))

    def cdf(self, t):
        return 1.0 - self.reliability(t)

    def hazard(self, t):
        t = np.asarray(t, dtype=float)
        return (self.beta / self.eta) * (np.maximum(t, 0.0) / self.eta) ** (self.beta - 1.0)

    def quantile(self, p):
        p = np.asarray(p, dtype=float)
        if np.any((p < 0) | (p >= 1)):
            raise ValueError("quantile probability must lie in [0, 1)")
        return self.eta * (-np.log1p(-p)) ** (1.0 / self.beta)

    def mean(self) -> float:
        """MTTF ``eta * Gamma(1 + 1/beta)``."""
        return float(self.eta * special.gamma(1.0 + 1.0 / self.beta))

    def std(self) -> float:
        g1 = special.gamma(1.0 + 1.0 / self.beta)
        g2 = special.gamma(1.0 + 2.0 / self.beta)
        return float(self.eta * math.sqrt(max(g2 - g1 * g1, 0.0)))

    @property
    def mttf(self) -> float:
        return self.mean()

    def summary(self) -> str:
        return (
            f"Weibull MLE: beta={self.beta:.4f}, eta={self.eta:.4f}, "
            f"MTTF={self.mttf:.4f}, n={self.n} (failures={self.n_failures})"
        )


def _weibull_nll_grad(params: np.ndarray, t: np.ndarray, failed: np.ndarray) -> Tuple[float, np.ndarray]:
    a, b = params  # a = log(beta), b = log(eta)
    beta = math.exp(a)
    eta = math.exp(b)
    log_t_over_eta = np.clip(np.log(t) - b, -60.0, 60.0)
    z = np.exp(np.clip(beta * log_t_over_eta, -60.0, 60.0))
    # negative log-likelihood
    nll = -np.sum(failed * (a - b + (beta - 1.0) * log_t_over_eta)) + float(np.sum(z))
    d_a = -np.sum(failed * (1.0 + beta * log_t_over_eta)) + float(np.sum(z * beta * log_t_over_eta))
    # d/db of -sum_failed[a - b + (beta-1)(log t - b)] is beta * n_failed; plus -beta * sum(z)
    d_b = beta * (float(np.sum(failed)) - float(np.sum(z)))
    return float(nll), np.array([d_a, d_b])


def weibull_fit(times: Any, censored: Any = None, max_iter: int = 500) -> WeibullFit:
    """Fit a Weibull distribution by maximum likelihood with right-censoring support.

    Parameters
    ----------
    times : array of lifetimes / observation times (must be > 0)
    censored : optional boolean array, ``True`` where the unit was right-censored
        (still running at ``times[i]``). ``None`` means all units failed.
    """
    t = np.asarray(times, dtype=float).reshape(-1)
    if t.size < 2:
        raise ValueError("at least two observations are required")
    if np.any(~np.isfinite(t)) or np.any(t <= 0):
        raise ValueError("times must be positive and finite")
    if censored is None:
        failed = np.ones(t.size, dtype=bool)
    else:
        c = np.asarray(censored).reshape(-1)
        if c.size != t.size:
            raise ValueError("censored must match times")
        failed = ~c.astype(bool)
    n_fail = int(failed.sum())
    if n_fail < 1:
        raise ValueError("at least one failure is required to fit the location of the failure-time distribution")
    # crude starting values
    eta0 = float(np.mean(t[failed])) if failed.any() else float(np.mean(t))
    beta0 = 1.5
    x0 = np.array([math.log(beta0), math.log(max(eta0, 1e-6))])
    lower = np.array([math.log(1e-3), math.log(float(t.min()) * 1e-3)])
    upper = np.array([math.log(1e3), math.log(float(t.max()) * 1e3)])
    x0 = np.clip(x0, lower + 1e-6, upper - 1e-6)
    res = optimize.minimize(_weibull_nll_grad, x0, args=(t, failed), jac=True, method="L-BFGS-B",
                            bounds=list(zip(lower, upper)), options={"maxiter": max_iter, "ftol": 1e-14, "gtol": 1e-9})
    beta = float(math.exp(res.x[0]))
    eta = float(math.exp(res.x[1]))
    return WeibullFit(beta=beta, eta=eta, loglik=float(-res.fun), n=int(t.size), n_failures=n_fail,
                      converged=bool(res.success))


def mtbf(times: Any, censored: Any = None) -> float:
    """Mean time between failures: total time at risk divided by the number of failures."""
    t = np.asarray(times, dtype=float).reshape(-1)
    if censored is None:
        failed = np.ones(t.size, dtype=bool)
        return float(t.mean())
    c = np.asarray(censored).reshape(-1)
    if c.size != t.size:
        raise ValueError("censored must match times")
    failed = ~c.astype(bool)
    if failed.sum() == 0:
        raise ValueError("no failures observed")
    return float(t.sum() / failed.sum())


def residual_life(t: float, fit: WeibullFit) -> float:
    """Expected remaining useful life given survival up to age ``t``: ``int_t^inf R(u) du / R(t)``."""
    if t < 0:
        raise ValueError("age must be non-negative")
    r_t = float(fit.reliability(t))
    if r_t <= 1e-12:
        return 0.0
    upper = float(fit.eta * (-math.log(1e-12)) ** (1.0 / fit.beta)) + t
    val, _ = integrate.quad(lambda u: float(fit.reliability(u)), t, upper, limit=200)
    return float(val / r_t)


def age_replacement_interval(
    cost_corrective: float,
    cost_preventive: float,
    fit: WeibullFit,
    grid_points: int = 200,
) -> Dict[str, float]:
    """Optimal preventive replacement age minimising long-run cost per unit time.

    Cost rate ``C(T) = (c_p + (c_f - c_p) F(T)) / int_0^T R(u) du``. For an exponential
    life (``beta = 1``) the optimum has the closed form ``T* = eta ln(c_f / c_p)``.
    """
    if cost_corrective <= 0 or cost_preventive <= 0:
        raise ValueError("costs must be positive")
    if cost_corrective < cost_preventive:
        raise ValueError("corrective cost below preventive cost makes replacement never optimal")

    def cost_rate(T: float) -> float:
        F = float(fit.cdf(T))
        integral, _ = integrate.quad(lambda u: float(fit.reliability(u)), 0.0, T, limit=200)
        if integral <= 1e-14:
            return float("inf")
        return (cost_preventive + (cost_corrective - cost_preventive) * F) / integral

    mttf = fit.mean()
    no_pm_rate = cost_corrective / mttf
    if fit.beta <= 1.0:
        # constant or decreasing hazard: preventive replacement never pays off
        return {"interval": float("inf"), "cost_rate": float(no_pm_rate), "no_pm_cost_rate": float(no_pm_rate), "savings": 0.0}
    hi = float(fit.quantile(0.995))
    grid = np.linspace(1e-3 * hi, hi, grid_points)
    rates = np.array([cost_rate(float(T)) for T in grid])
    j = int(np.argmin(rates))
    if j == grid_points - 1:
        # cost rate still falling at the end of the grid: optimal replacement is at/after
        # the practical life limit, compare against the no-preventive-replacement limit
        if no_pm_rate <= rates[j]:
            return {"interval": float("inf"), "cost_rate": float(no_pm_rate), "no_pm_cost_rate": float(no_pm_rate), "savings": 0.0}
        best = float(grid[j])
        best_rate = float(rates[j])
    else:
        lo = float(grid[max(j - 1, 0)])
        up = float(grid[min(j + 1, grid_points - 1)])
        opt = optimize.minimize_scalar(cost_rate, bounds=(lo, up), method="bounded")
        best = float(opt.x) if opt.fun <= rates[j] else float(grid[j])
        best_rate = float(min(cost_rate(best), rates[j]))
    return {"interval": best, "cost_rate": best_rate, "no_pm_cost_rate": float(no_pm_rate), "savings": float(no_pm_rate - best_rate)}


def expected_renewals(t: float, fit: WeibullFit, grid: int = 400, max_terms: int = 200) -> float:
    """Expected number of renewals by time ``t`` for a Weibull renewal process.

    Discrete convolution of the inter-renewal distribution on a grid of ``grid`` steps:
    ``F_k(t) = sum_j F_{k-1}(t - j h) p_j`` with ``p_j = F(jh) - F((j-1)h)`` and
    ``E[N(t)] = sum_k F_k(t)``.
    """
    if t <= 0:
        return 0.0
    h = t / grid
    edges = np.arange(grid + 1) * h
    F = np.asarray(fit.cdf(edges), dtype=float)
    pmf = np.diff(F, prepend=0.0)  # mass of one inter-renewal time in each grid cell
    dist = pmf.copy()  # distribution of S_1 on the grid
    total = float(dist.sum())
    for _ in range(2, max_terms + 1):
        dist = np.convolve(dist, pmf)[: grid + 1]
        inc = float(dist.sum())
        if inc < 1e-12:
            break
        total += inc
    return total


def block_replacement_interval(
    cost_corrective: float,
    cost_preventive: float,
    fit: WeibullFit,
    n_grid: int = 30,
) -> Dict[str, float]:
    """Optimal block-replacement period: replace all units every T, failures in between
    are minimally repaired at ``cost_corrective``.

    Long-run cost rate ``(c_p + c_f E[N(T)]) / T``; minimised numerically over a grid.
    """
    if cost_corrective <= 0 or cost_preventive <= 0:
        raise ValueError("costs must be positive")
    lo = float(fit.quantile(0.05))
    hi = float(fit.quantile(0.98))
    candidates = np.linspace(lo, hi, n_grid)

    def rate(T: float) -> float:
        return (cost_preventive + cost_corrective * expected_renewals(T, fit)) / T

    rates = np.array([rate(float(T)) for T in candidates])
    j = int(np.argmin(rates))
    best_T = float(candidates[j])
    if 0 < j < n_grid - 1:
        opt = optimize.minimize_scalar(rate, bounds=(float(candidates[j - 1]), float(candidates[j + 1])), method="bounded")
        if opt.fun < rates[j]:
            best_T = float(opt.x)
            rates[j] = float(opt.fun)
    return {"interval": best_T, "cost_rate": float(min(rate(best_T), rates[j]))}


def maintenance_plan_summary(fit: WeibullFit, cost_corrective: float, cost_preventive: float) -> Dict[str, Any]:
    """Bundle the age- and block-replacement recommendations with key life metrics."""
    age = age_replacement_interval(cost_corrective, cost_preventive, fit)
    block = block_replacement_interval(cost_corrective, cost_preventive, fit)
    return {
        "beta": fit.beta,
        "eta": fit.eta,
        "mttf": fit.mttf,
        "median": float(fit.quantile(0.5)),
        "age_replacement": age,
        "block_replacement": block,
    }
