"""Traveling salesman and vehicle routing heuristics with exact TSP reference."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def distance_matrix(points: Any) -> np.ndarray:
    """Euclidean distance matrix for an ``(n, d)`` array of coordinates."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[0] < 2:
        raise ValueError("points must be a 2-D array with at least two rows")
    diff = p[:, None, :] - p[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))


def _check_matrix(D: Any) -> np.ndarray:
    M = np.asarray(D, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] < 2:
        raise ValueError("distance matrix must be square with at least two nodes")
    if np.any(~np.isfinite(M)) or np.any(M < 0):
        raise ValueError("distances must be finite and non-negative")
    return M


def path_length(tour: Sequence[int], D: Any) -> float:
    """Closed-tour length visiting ``tour`` in order and returning to the start."""
    M = _check_matrix(D)
    t = list(tour)
    if sorted(t) != list(range(M.shape[0])):
        raise ValueError("tour must be a permutation of all nodes")
    return float(sum(M[t[i], t[(i + 1) % len(t)]] for i in range(len(t))))


def nearest_neighbour_tour(D: Any, start: int = 0) -> List[int]:
    """Greedy nearest-neighbour tour starting at ``start``."""
    M = _check_matrix(D)
    n = M.shape[0]
    if not (0 <= start < n):
        raise ValueError("start node out of range")
    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    cur = start
    while unvisited:
        nxt = min(unvisited, key=lambda j: (M[cur, j], j))
        tour.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    return tour


def two_opt(tour: Sequence[int], D: Any, max_iter: int = 1000) -> Tuple[List[int], float]:
    """2-opt local search: repeatedly reverse segments while the tour gets shorter."""
    M = _check_matrix(D)
    t = list(tour)
    n = len(t)
    if sorted(t) != list(range(M.shape[0])):
        raise ValueError("tour must be a permutation of all nodes")
    if n < 4:
        return t, path_length(t, M)
    best_gain = 0.0
    improved = True
    iterations = 0
    while improved and iterations < max_iter:
        improved = False
        iterations += 1
        for i in range(1, n - 1):
            a, b = t[i - 1], t[i]
            for k in range(i + 1, n):
                c, d = t[k], t[(k + 1) % n]
                if k == i:
                    continue
                delta = (M[a, c] + M[b, d]) - (M[a, b] + M[c, d])
                if delta < -1e-12:
                    t[i:k + 1] = reversed(t[i:k + 1])
                    improved = True
                    break
            if improved:
                break
    return t, path_length(t, M)


def held_karp_exact(D: Any) -> Tuple[List[int], float]:
    """Exact TSP by Held-Karp dynamic programming (``O(n^2 2^n)``); n <= 12 recommended."""
    M = _check_matrix(D)
    n = M.shape[0]
    if n > 14:
        raise ValueError("Held-Karp exact solver is limited to 14 nodes")
    # dp[mask][j] = shortest path from 0 visiting mask and ending at j
    INF = float("inf")
    dp = np.full((1 << n, n), INF)
    parent = np.full((1 << n, n), -1, dtype=int)
    dp[1, 0] = 0.0
    for mask in range(1, 1 << n):
        if not (mask & 1):
            continue
        for j in range(n):
            cur = dp[mask, j]
            if cur == INF:
                continue
            for k in range(1, n):
                if mask >> k & 1:
                    continue
                nm = mask | (1 << k)
                cand = cur + M[j, k]
                if cand < dp[nm, k] - 1e-12:
                    dp[nm, k] = cand
                    parent[nm, k] = j
    full = (1 << n) - 1
    closing = np.array([dp[full, j] + M[j, 0] for j in range(n)])
    end = int(np.argmin(closing))
    best = float(closing[end])
    tour = []
    mask, j = full, end
    while j != -1:
        tour.append(j)
        pj = int(parent[mask, j])
        mask ^= 1 << j
        j = pj
    tour.reverse()
    return tour, best


def mst_lower_bound(D: Any) -> float:
    """Weight of a minimum spanning tree: a lower bound on any closed tour."""
    M = _check_matrix(D)
    n = M.shape[0]
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    best = np.full(n, np.inf)
    total = 0.0
    for _ in range(n - 1):
        for v in range(n):
            if not in_tree[v]:
                best[v] = min(best[v], M[:, v][in_tree].min())
        v = int(np.argmin(np.where(in_tree, np.inf, best)))
        total += float(best[v])
        in_tree[v] = True
    return total


@dataclass
class TSPResult:
    tour: List[int]
    length: float
    method: str
    lower_bound: float = 0.0
    exact: bool = False

    @property
    def gap(self) -> float:
        if self.lower_bound <= 0:
            return 0.0
        return float((self.length - self.lower_bound) / self.lower_bound)

    def summary(self) -> str:
        return f"TSP ({self.method}): length {self.length:.4f} (MST bound {self.lower_bound:.4f}, gap {100 * self.gap:.1f}%)"


def solve_tsp(points_or_matrix: Any, method: str = "nn_2opt", start: int = 0) -> TSPResult:
    """Solve a Euclidean TSP with ``method`` in {"nn", "nn_2opt", "exact"}.

    ``points_or_matrix`` is either an ``(n, d)`` coordinate array or a square distance
    matrix. ``lower_bound`` is always the MST weight for the gap display.
    """
    arr = np.asarray(points_or_matrix, dtype=float)
    is_matrix = (
        arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] >= 2
        and np.allclose(np.diag(arr), 0.0) and np.allclose(arr, arr.T)
    )
    D = _check_matrix(arr) if is_matrix else distance_matrix(arr)
    if method not in ("nn", "nn_2opt", "exact"):
        raise ValueError("method must be 'nn', 'nn_2opt' or 'exact'")
    if method == "exact":
        tour, length = held_karp_exact(D)
        optimal_bound = length
        return TSPResult(tour, length, "exact", optimal_bound, True)
    tour = nearest_neighbour_tour(D, start=start)
    if method == "nn":
        return TSPResult(tour, path_length(tour, D), "nn", mst_lower_bound(D))
    improved, length = two_opt(tour, D)
    return TSPResult(improved, length, "nn_2opt", mst_lower_bound(D))


@dataclass
class VRPResult:
    routes: List[List[int]]
    total_distance: float
    n_vehicles: int
    capacity: float
    total_demand: float
    method: str
    route_loads: List[float] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"VRP ({self.method}): {self.n_vehicles} vehicles, total distance {self.total_distance:.3f}, "
            f"loads={[round(x, 1) for x in self.route_loads]} / capacity {self.capacity:g}"
        )


def clarke_wright_savings(D: Any, demands: Any, capacity: float, depot: int = 0) -> VRPResult:
    """Clarke-Wright parallel savings algorithm for the capacitated VRP.

    Starts with one route per customer (depot -> i -> depot) and repeatedly merges the
    feasible pair of routes with the largest saving ``d(depot, i) + d(depot, j) - d(i, j)``
    where ``i`` and ``j`` are route endpoints and the merged demand fits the vehicle.
    """
    M = _check_matrix(D)
    n = M.shape[0]
    dem = np.asarray(demands, dtype=float).reshape(-1)
    if dem.size != n:
        raise ValueError("demands must have one entry per node")
    if np.any(dem < 0):
        raise ValueError("demands must be non-negative")
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    if not (0 <= depot < n):
        raise ValueError("depot out of range")
    customers = [i for i in range(n) if i != depot]
    if not customers:
        raise ValueError("no customers to route")
    if np.any(dem[customers] > capacity + 1e-9):
        raise ValueError("a customer demand exceeds the vehicle capacity")
    # route representation: dict customer -> route id; routes as lists
    routes: Dict[int, List[int]] = {i: [i] for i in customers}
    loads: Dict[int, float] = {i: float(dem[i]) for i in customers}
    owner = {i: i for i in customers}
    savings = []
    for a_idx, i in enumerate(customers):
        for j in customers[a_idx + 1:]:
            s = M[depot, i] + M[depot, j] - M[i, j]
            savings.append((s, i, j))
    savings.sort(key=lambda x: (-x[0], x[1], x[2]))
    for s, i, j in savings:
        ri, rj = owner[i], owner[j]
        if ri == rj:
            continue
        route_i, route_j = routes[ri], routes[rj]
        if loads[ri] + loads[rj] > capacity + 1e-9:
            continue
        # i and j must be endpoints of their routes
        if i not in (route_i[0], route_i[-1]) or j not in (route_j[0], route_j[-1]):
            continue
        if s <= 1e-12 and len(routes) > 1:
            # non-positive saving merges add nothing; stop early only if no savings left
            continue
        # orient route_i so it ends with i, route_j so it starts with j
        if route_i[-1] != i:
            route_i = route_i[::-1]
        if route_j[0] != j:
            route_j = route_j[::-1]
        merged = route_i + route_j
        routes[ri] = merged
        loads[ri] = loads[ri] + loads[rj]
        for c in route_j:
            owner[c] = ri
        del routes[rj]
        del loads[rj]
    route_list = list(routes.values())
    total = 0.0
    loads_out = []
    for r in route_list:
        seq = [depot] + r + [depot]
        total += float(sum(M[seq[k], seq[k + 1]] for k in range(len(seq) - 1)))
        loads_out.append(float(sum(dem[c] for c in r)))
    return VRPResult([list(r) for r in route_list], float(total), len(route_list), float(capacity),
                     float(sum(dem[c] for c in customers)), "clarke_wright", loads_out)


def singleton_routes_distance(D: Any, depot: int = 0) -> float:
    """Distance of the trivial one-customer-per-route solution (reference for savings)."""
    M = _check_matrix(D)
    return float(sum(2.0 * M[depot, i] for i in range(M.shape[0]) if i != depot))


def sweep_algorithm(points: Any, demands: Any, capacity: float, depot: int = 0) -> VRPResult:
    """Sweep heuristic: order customers by polar angle around the depot and fill routes."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 2:
        raise ValueError("points must be an (n, 2) coordinate array")
    D = distance_matrix(p)
    dem = np.asarray(demands, dtype=float).reshape(-1)
    if dem.size != p.shape[0]:
        raise ValueError("demands must have one entry per node")
    if np.any(dem < 0) or capacity <= 0:
        raise ValueError("invalid demands or capacity")
    customers = [i for i in range(p.shape[0]) if i != depot]
    if np.any(dem[customers] > capacity + 1e-9):
        raise ValueError("a customer demand exceeds the vehicle capacity")
    rel = p[customers] - p[depot]
    angles = np.arctan2(rel[:, 1], rel[:, 0])
    order = [customers[k] for k in np.argsort(angles, kind="stable")]
    routes: List[List[int]] = []
    loads: List[float] = []
    current: List[int] = []
    load = 0.0
    for c in order:
        if load + dem[c] > capacity + 1e-9:
            routes.append(current)
            loads.append(load)
            current, load = [], 0.0
        current.append(c)
        load += float(dem[c])
    if current:
        routes.append(current)
        loads.append(load)
    total = 0.0
    for r in routes:
        seq = [depot] + r + [depot]
        total += float(sum(D[seq[k], seq[k + 1]] for k in range(len(seq) - 1)))
    return VRPResult(routes, float(total), len(routes), float(capacity), float(sum(dem[c] for c in customers)),
                     "sweep", loads)
