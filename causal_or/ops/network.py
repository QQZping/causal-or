"""Network optimisation: max flow, min-cost flow, transportation and assignment."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_INF = float("inf")


@dataclass
class MaxFlowResult:
    value: float
    flow: np.ndarray  # flow[i, j] on original arcs
    source_side: List[int]
    sink_side: List[int]
    min_cut_capacity: float
    iterations: int = 0


def _as_capacity_matrix(capacity, n: Optional[int] = None) -> np.ndarray:
    if isinstance(capacity, np.ndarray):
        C = capacity.astype(float)
    elif isinstance(capacity, dict):
        nodes = set()
        for (u, v) in capacity:
            nodes.add(u)
            nodes.add(v)
        n = (max(nodes) + 1) if n is None and nodes else (n or 0)
        C = np.zeros((n, n), dtype=float)
        for (u, v), cap in capacity.items():
            C[u, v] += float(cap)
    else:
        C = np.asarray(capacity, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("capacity must be a square matrix or a dict keyed by (u, v)")
    if np.any(C < 0):
        raise ValueError("capacities must be non-negative")
    return C


def max_flow(capacity, source: int, sink: int) -> MaxFlowResult:
    """Edmonds-Karp maximum flow.

    Returns the flow value, a flow matrix on the original arcs, the residual
    source/sink partition of the minimum cut and its capacity.
    """
    C = _as_capacity_matrix(capacity)
    n = max(C.shape[0], source + 1, sink + 1)
    if C.shape[0] < n:
        C = np.pad(C, ((0, n - C.shape[0]), (0, n - C.shape[1])))
    if source < 0 or sink < 0:
        raise ValueError("node ids must be non-negative")
    if source == sink:
        raise ValueError("source and sink must differ")
    residual = C.copy()
    flow = np.zeros((n, n), dtype=float)
    iterations = 0
    while True:
        parent = [-1] * n
        parent[source] = source
        q = deque([source])
        while q and parent[sink] == -1:
            u = q.popleft()
            for v in range(n):
                if parent[v] == -1 and residual[u, v] > 1e-12:
                    parent[v] = u
                    q.append(v)
                    if v == sink:
                        break
        if parent[sink] == -1:
            break
        # bottleneck along the augmenting path
        aug = _INF
        v = sink
        while v != source:
            u = parent[v]
            aug = min(aug, residual[u, v])
            v = u
        v = sink
        while v != source:
            u = parent[v]
            residual[u, v] -= aug
            residual[v, u] += aug
            # track net flow on original arcs (reverse cancellations reduce flow)
            flow[u, v] += aug
            if C[v, u] > 0:
                flow[v, u] = max(0.0, flow[v, u] - aug)
            v = u
        iterations += 1
    reachable = [False] * n
    reachable[source] = True
    q = deque([source])
    while q:
        u = q.popleft()
        for v in range(n):
            if not reachable[v] and residual[u, v] > 1e-12:
                reachable[v] = True
                q.append(v)
    src_side = [i for i in range(n) if reachable[i]]
    snk_side = [i for i in range(n) if not reachable[i]]
    cut_cap = float(sum(C[u, v] for u in src_side for v in snk_side))
    value = float(sum(flow[source, :]))
    return MaxFlowResult(value, flow, src_side, snk_side, cut_cap, iterations)


@dataclass
class MinCostFlowResult:
    status: str
    cost: Optional[float]
    flow: Dict[Tuple[int, int], float]
    total_flow: float


def min_cost_flow(
    n_nodes: int,
    edges: Sequence[Tuple[int, int, float, float]],
    source: int,
    sink: int,
    required_flow: Optional[float] = None,
    supply: Optional[Sequence[float]] = None,
) -> MinCostFlowResult:
    """Successive shortest augmenting path min-cost flow (Bellman-Ford potentials).

    Parameters
    ----------
    n_nodes : int
    edges : list of (u, v, capacity, cost)
    source, sink : int
        Used when ``required_flow`` is given.
    required_flow : float, optional
        Send exactly this much flow from ``source`` to ``sink`` (minimum cost).
    supply : sequence of float, optional
        Node balances ``b`` with ``sum(b) == 0`` (positive = supply). When provided the
        problem is a transshipment problem and ``source``/``sink`` are ignored.
    """
    if supply is not None:
        s, t = n_nodes, n_nodes + 1
        edge_list = list(edges) + [(s, i, max(b, 0.0), 0.0) for i, b in enumerate(supply) if b > 0]
        edge_list += [(i, t, -b, 0.0) for i, b in enumerate(supply) if b < 0]
        target = float(sum(b for b in supply if b > 0))
    else:
        if required_flow is None:
            raise ValueError("provide required_flow or supply")
        s, t = source, sink
        edge_list = list(edges)
        target = float(required_flow)
    N = n_nodes
    for (u, v, cap, cost) in edge_list:
        if u < 0 or v < 0 or cap < 0:
            raise ValueError("arcs need non-negative node ids and capacities")
        N = max(N, u + 1, v + 1)
    N = max(N, s + 1, t + 1)

    # residual graph as adjacency with edge objects [to, rev, cap, cost, orig_index]
    graph: List[List[list]] = [[] for _ in range(N)]
    arc_refs = []
    for idx, (u, v, cap, cost) in enumerate(edge_list):
        fwd = [v, len(graph[v]), float(cap), float(cost), idx]
        rev = [u, len(graph[u]), 0.0, -float(cost), -1]
        graph[u].append(fwd)
        graph[v].append(rev)
        arc_refs.append(fwd)

    total_flow = 0.0
    total_cost = 0.0
    big = 1e18
    while total_flow < target - 1e-12:
        dist = [big] * N
        in_queue = [False] * N
        prev_node = [-1] * N
        prev_edge = [-1] * N
        dist[s] = 0.0
        q = deque([s])
        in_queue[s] = True
        while q:
            u = q.popleft()
            in_queue[u] = False
            for ei, e in enumerate(graph[u]):
                v, _, cap, cost, _ = e
                if cap > 1e-12 and dist[u] + cost < dist[v] - 1e-12:
                    dist[v] = dist[u] + cost
                    prev_node[v] = u
                    prev_edge[v] = ei
                    if not in_queue[v]:
                        in_queue[v] = True
                        q.append(v)
        if dist[t] >= big / 2:
            return MinCostFlowResult("infeasible", None, {}, total_flow)
        aug = target - total_flow
        v = t
        while v != s:
            u = prev_node[v]
            if u < 0:
                return MinCostFlowResult("infeasible", None, {}, total_flow)
            aug = min(aug, graph[u][prev_edge[v]][2])
            v = u
        v = t
        while v != s:
            u = prev_node[v]
            e = graph[u][prev_edge[v]]
            e[2] -= aug
            graph[v][e[1]][2] += aug
            v = u
        total_flow += aug
        total_cost += aug * dist[t]

    flows: Dict[Tuple[int, int], float] = {}
    for e, (u, v, cap, cost) in zip(arc_refs, edge_list):
        used = float(cap) - e[2]
        if used > 1e-12:
            flows[(u, v)] = flows.get((u, v), 0.0) + used
    return MinCostFlowResult("optimal", total_cost, flows, total_flow)


def transportation(costs, supply, demand) -> Tuple[float, np.ndarray]:
    """Solve the balanced transportation problem via min-cost flow (SSP).

    Returns ``(total_cost, shipment)`` where ``shipment[i, j]`` is the flow from
    supply node ``i`` to demand node ``j``.
    """
    C = np.asarray(costs, dtype=float)
    s = np.asarray(supply, dtype=float).reshape(-1)
    d = np.asarray(demand, dtype=float).reshape(-1)
    if C.shape != (s.size, d.size):
        raise ValueError("cost matrix shape must be (len(supply), len(demand))")
    if abs(s.sum() - d.sum()) > 1e-9 * max(1.0, abs(s.sum())):
        raise ValueError("transportation problem must be balanced (sum supply == sum demand)")
    if np.any(s < 0) or np.any(d < 0):
        raise ValueError("supply and demand must be non-negative")
    m, k = C.shape
    S, T = m + k, m + k + 1
    edges = []
    for i in range(m):
        edges.append((S, i, s[i], 0.0))
        for j in range(k):
            edges.append((i, m + j, min(s[i], d[j]) if s[i] > 0 and d[j] > 0 else 0.0, C[i, j]))
    for j in range(k):
        edges.append((m + j, T, d[j], 0.0))
    res = min_cost_flow(S + 1, edges, S, T, required_flow=float(s.sum()))
    if res.status != "optimal":
        raise RuntimeError("transportation flow failed: " + res.status)
    shipment = np.zeros((m, k))
    for (u, v), f in res.flow.items():
        if u < m and m <= v < m + k:
            shipment[u, v - m] += f
    return float(res.cost), shipment


def hungarian(cost) -> Tuple[float, np.ndarray]:
    """Hungarian algorithm for minimum-cost assignment (rectangular allowed).

    Returns ``(total_cost, assignment)`` where ``assignment[i]`` is the column assigned
    to row ``i``. When rows exceed columns, every column is assigned to exactly one row
    and the returned array has length n_rows with unassigned rows collapsed to the best
    feasible injection.
    """
    a = np.asarray(cost, dtype=float)
    if a.ndim != 2 or a.size == 0:
        raise ValueError("cost must be a non-empty 2-D matrix")
    n, m = a.shape
    if n > m:
        total, col_assign = hungarian(a.T)
        assign = np.full(n, -1, dtype=int)
        for j, i in enumerate(col_assign):
            if i >= 0:
                assign[i] = j
        return total, assign
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)  # p[j] = row matched to column j (1-based), 0 = free
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, _INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = _INF
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assign = np.full(n, -1, dtype=int)
    for j in range(1, m + 1):
        if p[j] != 0:
            assign[p[j] - 1] = j - 1
    total = float(a[np.arange(n), assign].sum())
    return total, assign
