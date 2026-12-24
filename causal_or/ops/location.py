"""Continuous facility location: geometric median, k-median and exact discrete p-median."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class LocationResult:
    point: np.ndarray
    objective: float
    iterations: int
    method: str = "weiszfeld"

    def summary(self) -> str:
        return (f"facility location ({self.method}): at {np.round(self.point, 4).tolist()}, "
                f"weighted distance sum {self.objective:.4f}, iterations {self.iterations}")


def _validate_points(points: Any) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[0] < 1 or p.shape[1] < 1:
        raise ValueError("points must be a non-empty 2-D array")
    if np.any(~np.isfinite(p)):
        raise ValueError("points must be finite")
    return p


def _validate_weights(weights: Any, n: int) -> np.ndarray:
    if weights is None:
        return np.ones(n)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size != n:
        raise ValueError("weights must have one entry per point")
    if np.any(~np.isfinite(w)) or np.any(w < 0) or float(w.sum()) <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    return w


def geometric_median(points: Any, weights: Any = None, tol: float = 1e-9, max_iter: int = 1000) -> LocationResult:
    """Weiszfeld algorithm for the weighted geometric median ``argmin sum w_i ||x - p_i||``.

    For a 1-D problem the solution is the weighted median. If an iterate lands on a data
    point with positive weight the modified Weiszfeld step of Vardi-Zhang is applied:
    with ``R = sum_{j != i} w_j (p_j - p_i) / ||p_j - p_i||`` the point is optimal when
    ``||R|| <= w_i``; otherwise ``x_new = (1 - w_i/||R||) T + (w_i/||R||) p_i``.
    """
    P = _validate_points(points)
    w_raw = _validate_weights(weights, P.shape[0])
    w = w_raw / w_raw.sum()
    x = (w[:, None] * P).sum(axis=0).copy()
    if P.shape[0] == 1:
        return LocationResult(P[0].astype(float), 0.0, 0, "weiszfeld")
    for it in range(1, max_iter + 1):
        diff = P - x
        d = np.sqrt(np.sum(diff ** 2, axis=1))
        on = d < 1e-12
        if on.any():
            i0 = int(np.flatnonzero(on)[0])
            others = ~on
            if not others.any():
                break
            R = np.sum((w[others] / d[others])[:, None] * (P[others] - P[i0]), axis=0)
            normR = float(np.linalg.norm(R))
            if normR <= w[i0] + 1e-14:
                x = P[i0].copy()
                break
            inv = w[others] / d[others]
            T = (inv[:, None] * P[others]).sum(axis=0) / inv.sum()
            x_new = (1.0 - w[i0] / normR) * T + (w[i0] / normR) * P[i0]
        else:
            inv = w / d
            x_new = (inv[:, None] * P).sum(axis=0) / inv.sum()
        if float(np.linalg.norm(x_new - x)) < tol:
            x = x_new
            break
        x = x_new
    obj = float(np.sum(w_raw * np.sqrt(np.sum((P - x) ** 2, axis=1))))
    return LocationResult(np.asarray(x, dtype=float), obj, it, "weiszfeld")


@dataclass
class KMedianResult:
    centers: np.ndarray
    assignment: np.ndarray
    total_cost: float
    iterations: int
    restarts: int
    method: str = "lloyd-weiszfeld"

    def summary(self) -> str:
        return (f"k-median ({self.method}, k={self.centers.shape[0]}): cost {self.total_cost:.4f}, "
                f"iterations {self.iterations}, restarts {self.restarts}")


def _weighted_median_update(points: np.ndarray, weights: np.ndarray, target: np.ndarray, iters: int = 30) -> np.ndarray:
    """A few Weiszfeld steps starting from the demand-weighted mean."""
    if weights.sum() <= 0:
        return target
    x = (weights[:, None] * points).sum(axis=0) / weights.sum()
    for _ in range(iters):
        d = np.sqrt(np.sum((points - x) ** 2, axis=1))
        mask = d > 1e-12
        if not mask.any():
            break
        inv = weights[mask] / d[mask]
        x_new = (inv[:, None] * points[mask]).sum(axis=0) / inv.sum()
        if float(np.linalg.norm(x_new - x)) < 1e-10:
            x = x_new
            break
        x = x_new
    return x


def k_median(
    points: Any,
    k: int,
    demands: Any = None,
    n_init: int = 10,
    max_iter: int = 100,
    seed: int = 0,
    tol: float = 1e-8,
) -> KMedianResult:
    """Continuous k-median (Weber problem) with Lloyd-style alternating optimisation.

    Assignment step: each demand point uses its nearest centre. Update step: each centre
    moves to the weighted geometric median of its assigned points (Weiszfeld), which
    decreases the true objective at every iteration (unlike updating to the mean, which
    would be k-means). Restarts use k-means++-style seeding weighted by demand.
    """
    P = _validate_points(points)
    n = P.shape[0]
    k = int(k)
    if k < 1 or k > n:
        raise ValueError("k must lie between 1 and the number of points")
    w = _validate_weights(demands, n)
    rng = np.random.default_rng(seed)
    best: Optional[KMedianResult] = None
    for r in range(max(1, n_init)):
        # k-means++ seeding with demand weights
        centers = [P[rng.integers(n)]]
        for _ in range(1, k):
            d2 = np.min(np.sum((P[:, None, :] - np.array(centers)[None, :, :]) ** 2, axis=2), axis=1)
            prob = w * d2
            if prob.sum() <= 0:
                idx = int(rng.integers(n))
            else:
                idx = int(rng.choice(n, p=prob / prob.sum()))
            centers.append(P[idx])
        C = np.array(centers, dtype=float)
        assignment = np.zeros(n, dtype=int)
        iterations = 0
        for iterations in range(1, max_iter + 1):
            dist = np.sqrt(np.sum((P[:, None, :] - C[None, :, :]) ** 2, axis=2))
            new_assign = np.argmin(dist, axis=1)
            moved = False
            new_C = C.copy()
            for c in range(k):
                mask = new_assign == c
                if not mask.any():
                    # re-seed an empty cluster at the worst-served point
                    worst = int(np.argmax(w * np.min(dist, axis=1)))
                    new_C[c] = P[worst]
                    moved = True
                    continue
                if w[mask].sum() <= 0:
                    new_C[c] = P[mask].mean(axis=0)
                    continue
                updated = _weighted_median_update(P[mask], w[mask], C[c])
                if float(np.linalg.norm(updated - C[c])) > tol:
                    moved = True
                new_C[c] = updated
            C = new_C
            assign = np.argmin(np.sqrt(np.sum((P[:, None, :] - C[None, :, :]) ** 2, axis=2)), axis=1)
            if not moved and np.array_equal(assign, assignment):
                assignment = assign
                break
            assignment = assign
        dist_final = np.sqrt(np.sum((P - C[assignment]) ** 2, axis=1))
        cost = float(np.sum(w * dist_final))
        C = C[np.argsort(C[:, 0], kind="stable")]
        assignment = np.argmin(np.sqrt(np.sum((P[:, None, :] - C[None, :, :]) ** 2, axis=2)), axis=1)
        cand = KMedianResult(C, assignment, cost, iterations, r + 1)
        if best is None or cand.total_cost < best.total_cost - tol:
            best = cand
    assert best is not None
    return best


def p_median_exact(points: Any, demands: Any, k: int, candidate_indices: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Exact discrete p-median by enumeration (facilities restricted to candidate sites).

    Minimises ``sum_i w_i min_{j in S} ||p_i - p_j||`` over all ``S`` of size ``k``.
    Intended as a reference for small instances (``comb(m, k) <= 200_000``).
    """
    P = _validate_points(points)
    n = P.shape[0]
    w = _validate_weights(demands, n)
    k = int(k)
    cand = list(range(n)) if candidate_indices is None else [int(c) for c in candidate_indices]
    if k < 1 or k > len(cand):
        raise ValueError("k must lie between 1 and the number of candidate sites")
    if math.comb(len(cand), k) > 200_000:
        raise ValueError("too many combinations for exhaustive p-median; restrict candidates or k")
    D = np.sqrt(np.sum((P[:, None, :] - P[None, :, :]) ** 2, axis=2))
    best_cost = float("inf")
    best_set: Tuple[int, ...] = ()
    for S in itertools.combinations(cand, k):
        cost = float(np.sum(w * np.min(D[:, list(S)], axis=1)))
        if cost < best_cost - 1e-12:
            best_cost = cost
            best_set = S
    assignment = np.argmin(D[:, list(best_set)], axis=1)
    return {"sites": list(best_set), "cost": best_cost, "assignment": assignment}
