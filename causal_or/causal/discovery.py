"""Causal structure discovery: the PC algorithm with partial-correlation tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import stats


def partial_correlation(x: Any, y: Any, Z: Any = None) -> Tuple[float, float]:
    """Partial correlation of ``x`` and ``y`` given ``Z`` and its two-sided p-value.

    Uses residualisation on ``[1, Z]`` and the Fisher z-transform
    ``sqrt(n - |Z| - 3) * atanh(r)`` for the p-value (linear-Gaussian CI test).
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    n = x.size
    if y.size != n:
        raise ValueError("x and y must have the same length")
    if n < 5:
        raise ValueError("need at least 5 observations")
    k = 0
    if Z is not None:
        Zm = np.asarray(Z, dtype=float)
        if Zm.ndim == 1:
            Zm = Zm.reshape(-1, 1)
        if Zm.shape[0] != n:
            raise ValueError("Z must have one row per observation")
        k = Zm.shape[1]
        if k >= n - 3:
            raise ValueError("too many conditioning variables")
        D = np.column_stack([np.ones(n), Zm])
        bx = np.linalg.lstsq(D, x, rcond=None)[0]
        by = np.linalg.lstsq(D, y, rcond=None)[0]
        x = x - D @ bx
        y = y - D @ by
    sx, sy = float(np.std(x)), float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0, 1.0
    r = float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))
    r = float(np.clip(r, -0.999999, 0.999999))
    dof = n - k - 3
    z = np.sqrt(max(dof, 1)) * np.arctanh(r)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return r, p


@dataclass
class CausalGraph:
    """Discovered causal graph: undirected skeleton edges plus directed arrows."""

    nodes: List[str]
    skeleton: Set[FrozenSet[str]] = field(default_factory=set)
    directed: Set[Tuple[str, str]] = field(default_factory=set)
    sepset: Dict[FrozenSet[str], Tuple[str, ...]] = field(default_factory=dict)

    def neighbors(self, node: str) -> Set[str]:
        out: Set[str] = set()
        for e in self.skeleton:
            if node in e:
                out |= set(e) - {node}
        return out

    def undirected_edges(self) -> List[Tuple[str, str]]:
        out = []
        for e in self.skeleton:
            a, b = tuple(sorted(e))
            if (a, b) not in self.directed and (b, a) not in self.directed:
                out.append((a, b))
        return sorted(out)

    def is_adjacent(self, a: str, b: str) -> bool:
        return frozenset((a, b)) in self.skeleton

    def is_directed(self, a: str, b: str) -> bool:
        return (a, b) in self.directed

    def edge_list(self) -> List[Tuple[str, str, str]]:
        """All edges as ``(a, b, mark)`` with mark ``'-->'`` or ``'---'``."""
        edges = [(a, b, "-->") for a, b in sorted(self.directed)]
        edges += [(a, b, "---") for a, b in self.undirected_edges()]
        return edges

    def to_networkx(self):
        """Return a ``networkx.DiGraph`` (undirected edges get a ``dir='-'`` attribute)."""
        import networkx as nx

        g = nx.DiGraph()
        g.add_nodes_from(self.nodes)
        for a, b in sorted(self.directed):
            g.add_edge(a, b)
        for a, b in self.undirected_edges():
            g.add_edge(a, b, dir="-")
            g.add_edge(b, a, dir="-")
        return g

    def summary(self) -> str:
        return (
            f"CausalGraph(nodes={len(self.nodes)}, directed={len(self.directed)}, "
            f"undirected={len(self.undirected_edges())})\n"
            + "\n".join(f"  {a} {mark} {b}" for a, b, mark in self.edge_list())
        )


def pc_algorithm(
    data: Any,
    alpha: float = 0.05,
    max_cond_size: int = 2,
    columns: Optional[Sequence[str]] = None,
    stable: bool = True,
) -> CausalGraph:
    """Run the PC algorithm with Fisher-z partial correlation tests.

    Parameters
    ----------
    data : array-like ``(n, p)`` or DataFrame
    alpha : significance level of the conditional independence tests
    max_cond_size : maximum conditioning-set size examined when pruning edges
    columns : optional variable names
    stable : whether to decide edge removals against the adjacency sets frozen at the
        start of each conditioning-size level (order-independent within a level)
    """
    if hasattr(data, "columns") and columns is None:
        columns = list(data.columns)
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 10:
        raise ValueError("data must be a 2-D array with at least 10 rows")
    n, p = arr.shape
    if max_cond_size < 0:
        raise ValueError("max_cond_size must be non-negative")
    nodes = list(columns) if columns is not None else [f"x{j}" for j in range(p)]
    if len(nodes) != p:
        raise ValueError("columns length mismatch")

    adj: Dict[int, Set[int]] = {i: set(range(p)) - {i} for i in range(p)}
    sepset: Dict[FrozenSet[int], Tuple[int, ...]] = {}
    for k in range(0, min(max_cond_size, p - 2) + 1):
        adj_frozen = {i: set(adj[i]) for i in range(p)} if stable else adj
        for i in range(p):
            for j in sorted(adj[i]):
                if j <= i:
                    continue
                if j not in adj[i]:
                    continue
                cand = sorted(adj_frozen[i] - {j})
                if len(cand) < k:
                    continue
                removed = False
                for S in combinations(cand, k):
                    if not S:
                        r, pval = partial_correlation(arr[:, i], arr[:, j], None)
                    else:
                        r, pval = partial_correlation(arr[:, i], arr[:, j], arr[:, list(S)])
                    if pval > alpha:
                        adj[i].discard(j)
                        adj[j].discard(i)
                        sepset[frozenset((i, j))] = tuple(S)
                        removed = True
                        break
                if removed:
                    continue

    skeleton = {frozenset((i, j)) for i in range(p) for j in adj[i] if i < j}
    directed: Set[Tuple[int, int]] = set()

    def has_arrow(a: int, b: int) -> bool:
        return (a, b) in directed

    def get_undirected() -> Set[FrozenSet[int]]:
        return {e for e in skeleton if (tuple(e)[0], tuple(e)[1]) not in directed
                and (tuple(e)[1], tuple(e)[0]) not in directed}

    # --- v-structures: a -> c <- b with a,b non-adjacent and c not in sepset(a,b)
    for c in range(p):
        nbrs = sorted(adj[c])
        for a, b in combinations(nbrs, 2):
            if b in adj[a]:
                continue
            sep = sepset.get(frozenset((a, b)))
            if sep is not None and c in sep:
                continue
            if not ((c, a) in directed or (a, c) in directed):
                directed.add((a, c))
            if not ((c, b) in directed or (b, c) in directed):
                directed.add((b, c))

    def clean_directed() -> None:
        for e in list(skeleton):
            a, b = tuple(e)
            if (a, b) in directed and (b, a) in directed:
                directed.discard((b, a))

    clean_directed()

    # --- Meek rules -----------------------------------------------------------
    changed = True
    while changed:
        changed = False
        undirected = get_undirected()
        # R1: a -> b, b - c, a and c non-adjacent  =>  b -> c
        for (a, b) in list(directed):
            for e in list(undirected):
                if b not in e:
                    continue
                x, y = tuple(e)
                c = y if x == b else x
                if c == a or frozenset((a, c)) in skeleton:
                    continue
                if (b, c) not in directed and (c, b) not in directed:
                    directed.add((b, c))
                    changed = True
        # R2: a - b, a -> c, b -> c  =>  a -> b
        for e in list(get_undirected()):
            a, b = tuple(e)
            for c in range(p):
                if c in (a, b):
                    continue
                if (a, c) in directed and (b, c) in directed:
                    directed.add((a, b))
                    changed = True
                if (b, c) in directed and (a, c) in directed:
                    directed.add((b, a))
                    changed = True
        # R3: a-b, a-c, a-d undirected; c->b, d->b; c,d non-adjacent  =>  a->b
        for e in list(get_undirected()):
            a, b = tuple(e)
            nbrs_a = [c for c in adj[a] if c != b and frozenset((a, c)) in get_undirected()]
            for c, d in combinations(nbrs_a, 2):
                if frozenset((c, d)) in skeleton:
                    continue
                if ((c, b) in directed and (d, b) in directed) or ((d, b) in directed and (c, b) in directed):
                    directed.add((a, b))
                    changed = True
        clean_directed()

    name = {i: nodes[i] for i in range(p)}
    out = CausalGraph(
        nodes=nodes,
        skeleton={frozenset((name[i], name[j])) for i, j in (tuple(e) for e in skeleton)},
        directed={(name[a], name[b]) for a, b in directed},
        sepset={frozenset((name[min(tuple(e))], name[max(tuple(e))])): tuple(name[v] for v in s)
                for e, s in sepset.items()},
    )
    # keep sepset keys consistent with frozenset order used in lookups
    return out


def structural_hamming_distance(true_directed: Sequence[Tuple[str, str]], est: CausalGraph) -> Dict[str, int]:
    """Compare a discovered graph with a known DAG.

    Counts missing edges (in truth, absent from skeleton), extra edges (in skeleton, not
    in truth) and reversed-orientation errors (edge present in both, oriented opposite or
    left undirected while truth directs it). Lower is better; 0 means perfect recovery of
    the DAG (assuming no undirected edges remain).
    """
    truth = {tuple(e) for e in true_directed}
    truth_adj = {frozenset(e) for e in truth}
    est_adj = set(est.skeleton)
    missing = truth_adj - est_adj
    extra = est_adj - truth_adj
    oriented_wrong = 0
    undirected_when_should_direct = 0
    for a, b in truth:
        if frozenset((a, b)) not in est.skeleton:
            continue
        if (b, a) in est.directed:
            oriented_wrong += 1
        elif (a, b) in est.directed:
            continue
        else:
            undirected_when_should_direct += 1
    # arrows that exist in est but not in truth (would be wrong orientation for true adjacency)
    spurious_arrows = sum(1 for (a, b) in est.directed
                          if (a, b) not in truth and frozenset((a, b)) in truth_adj)
    shd = len(missing) + len(extra) + oriented_wrong + undirected_when_should_direct + spurious_arrows
    return {
        "shd": int(shd),
        "missing": len(missing),
        "extra": len(extra),
        "reversed": int(oriented_wrong + spurious_arrows),
        "undirected_truth_edges": int(undirected_when_should_direct),
    }
