"""Queueing models: M/M/1, M/M/c, M/M/1/K, M/G/1, machine repairman and staffing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np


@dataclass
class QueueMetrics:
    model: str
    lam: float
    mu: float
    servers: int
    rho: float
    L: float
    Lq: float
    W: float
    Wq: float
    P0: float
    extra: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.model}: rho={self.rho:.4f}, L={self.L:.4f}, Lq={self.Lq:.4f}, "
            f"W={self.W:.4f}, Wq={self.Wq:.4f}, P0={self.P0:.4f}"
        )


def mm1(lam: float, mu: float) -> QueueMetrics:
    """M/M/1 queue (requires ``lam < mu``)."""
    if lam <= 0 or mu <= 0:
        raise ValueError("lam and mu must be positive")
    rho = lam / mu
    if rho >= 1:
        raise ValueError("M/M/1 is unstable: need lam < mu")
    L = rho / (1.0 - rho)
    Lq = rho * rho / (1.0 - rho)
    W = 1.0 / (mu - lam)
    Wq = lam / (mu * (mu - lam))
    return QueueMetrics("M/M/1", lam, mu, 1, rho, L, Lq, W, Wq, 1.0 - rho, {"prob_busy": rho})


def erlang_c(lam: float, mu: float, c: int) -> float:
    """Erlang C probability: probability an arrival must wait in M/M/c."""
    if c < 1:
        raise ValueError("c must be >= 1")
    if lam <= 0 or mu <= 0:
        raise ValueError("lam and mu must be positive")
    a = lam / mu
    rho = a / c
    if rho >= 1:
        return 1.0
    # numerically stable recursion: sum_{n=0}^{c-1} a^n/n!
    term = 1.0
    total = 1.0
    for n in range(1, c):
        term *= a / n
        total += term
    top = term * a / c / (1.0 - rho)
    return float(top / (total + top))


def mmc(lam: float, mu: float, c: int) -> QueueMetrics:
    """M/M/c queue (c identical servers, infinite waiting room)."""
    if c < 1:
        raise ValueError("c must be >= 1")
    if lam <= 0 or mu <= 0:
        raise ValueError("lam and mu must be positive")
    a = lam / mu
    rho = a / c
    if rho >= 1:
        raise ValueError("M/M/c is unstable: need lam < c*mu")
    pc = erlang_c(lam, mu, c)
    Lq = pc * rho / (1.0 - rho)
    L = Lq + a
    Wq = Lq / lam
    W = Wq + 1.0 / mu
    # P0 via Erlang C identity: P0 = (1 - pc) * sum_{n=0}^{c-1} a^n/n! / ... compute directly
    term = 1.0
    total = 1.0
    for n in range(1, c):
        term *= a / n
        total += term
    P0 = 1.0 / (total + term * a / c / (1.0 - rho))
    return QueueMetrics("M/M/c", lam, mu, c, rho, L, Lq, W, Wq, float(P0), {"erlang_c": pc, "a": a})


def mm1k(lam: float, mu: float, k: int) -> QueueMetrics:
    """M/M/1/K finite-capacity queue; blocked arrivals are lost."""
    if k < 1:
        raise ValueError("K must be >= 1")
    if lam <= 0 or mu <= 0:
        raise ValueError("lam and mu must be positive")
    rho = lam / mu
    if abs(rho - 1.0) < 1e-12:
        P0 = 1.0 / (k + 1)
        pn = np.full(k + 1, P0)
    else:
        P0 = (1.0 - rho) / (1.0 - rho ** (k + 1))
        pn = P0 * rho ** np.arange(k + 1)
    block = float(pn[k])
    lam_eff = lam * (1.0 - block)
    L = float(np.sum(np.arange(k + 1) * pn))
    Lq = float(L - (1.0 - pn[0]))
    W = L / lam_eff
    Wq = Lq / lam_eff
    return QueueMetrics("M/M/1/K", lam, mu, 1, rho, L, Lq, W, Wq, float(P0), {"blocking": block, "lam_eff": lam_eff})


def mg1(lam: float, mu: float, sigma_service: float) -> QueueMetrics:
    """M/G/1 queue via the Pollaczek-Khinchine formula."""
    if lam <= 0 or mu <= 0 or sigma_service < 0:
        raise ValueError("invalid parameters")
    rho = lam / mu
    if rho >= 1:
        raise ValueError("M/G/1 is unstable: need lam < mu")
    Lq = (lam * lam * sigma_service ** 2 + rho ** 2) / (2.0 * (1.0 - rho))
    Wq = Lq / lam
    W = Wq + 1.0 / mu
    L = lam * W
    return QueueMetrics("M/G/1", lam, mu, 1, rho, L, Lq, W, Wq, 1.0 - rho)


def machine_repairman(n_machines: int, lam: float, mu: float, c: int) -> QueueMetrics:
    """Machine repairman model (M/M/c//N): ``n_machines`` machines, ``c`` repairmen.

    Breakdown rate per running machine is ``lam``; each repairman fixes at rate ``mu``.
    The state is the number of failed machines ``n in {0, ..., N}``.
    """
    if n_machines < 1 or c < 1:
        raise ValueError("n_machines and c must be >= 1")
    if lam <= 0 or mu <= 0:
        raise ValueError("lam and mu must be positive")
    N = int(n_machines)
    c = int(min(c, N))
    pi = np.zeros(N + 1)
    pi[0] = 1.0
    for n in range(N):
        birth = (N - n) * lam
        death = min(n + 1, c) * mu
        pi[n + 1] = pi[n] * birth / death
    pi = pi / pi.sum()
    states = np.arange(N + 1)
    E_down = float(np.sum(states * pi))
    Lq = float(np.sum(np.maximum(states - c, 0) * pi))
    # an arriving machine finds all c repairmen busy only in states c..N-1
    p_wait = float(np.sum(pi[c:N]))
    lam_eff = lam * (N - E_down)
    Wq = Lq / lam_eff if lam_eff > 0 else 0.0
    W = Wq + 1.0 / mu
    L = float(E_down)
    availability = 1.0 - E_down / N
    return QueueMetrics(
        "M/M/c//N",
        lam,
        mu,
        c,
        float(lam_eff / (c * mu)),
        L,
        Lq,
        W,
        Wq,
        float(pi[0]),
        {"availability": availability, "E_failed": E_down, "p_wait": p_wait, "lam_eff": lam_eff},
    )


def optimal_servers(
    lam: float,
    mu: float,
    c_min: int = 1,
    c_max: int = 20,
    cost_server: float = 1.0,
    cost_wait: float = 10.0,
) -> Dict[str, object]:
    """Choose the number of servers minimising ``cost_server * c + cost_wait * Lq``.

    Returns a dict with ``best_c``, ``best_cost``, ``total_cost`` per candidate and the
    corresponding :class:`QueueMetrics` for the best staffing level. Candidates that are
    unstable (``lam >= c * mu``) are skipped.
    """
    if c_min < 1 or c_max < c_min:
        raise ValueError("require 1 <= c_min <= c_max")
    table = []
    best = None
    for c in range(c_min, c_max + 1):
        if lam >= c * mu:
            continue
        m = mmc(lam, mu, c)
        total = cost_server * c + cost_wait * m.Lq
        table.append({"c": c, "cost": float(total), "Lq": m.Lq, "Wq": m.Wq})
        if best is None or total < best["cost"]:
            best = {"c": c, "cost": float(total), "Lq": m.Lq, "Wq": m.Wq}
    if best is None:
        raise ValueError("no stable staffing level in the given range")
    return {"best_c": best["c"], "best_cost": best["cost"], "table": table, "metrics": mmc(lam, mu, best["c"])}
