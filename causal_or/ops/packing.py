"""Bin packing and cutting stock heuristics with an exact branch-and-bound reference."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class PackingResult:
    bins: List[List[int]]
    loads: List[float]
    capacity: float
    method: str
    lower_bound: int
    optimal: bool = False

    @property
    def n_bins(self) -> int:
        return len(self.bins)

    @property
    def gap(self) -> float:
        if self.lower_bound <= 0:
            return 0.0
        return float((self.n_bins - self.lower_bound) / self.lower_bound)

    def summary(self) -> str:
        return (
            f"{self.method}: {self.n_bins} bins (lower bound {self.lower_bound}, gap {100 * self.gap:.1f}%), "
            f"loads={[round(x, 2) for x in self.loads]}"
        )


def _validate(items: Any, capacity: float) -> np.ndarray:
    a = np.asarray(items, dtype=float).reshape(-1)
    if a.size == 0:
        raise ValueError("items must not be empty")
    if np.any(~np.isfinite(a)) or np.any(a <= 0):
        raise ValueError("item sizes must be finite and positive")
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    if np.any(a > capacity + 1e-12):
        raise ValueError("an item exceeds the bin capacity")
    return a


def bin_packing_lower_bound(items: Any, capacity: float) -> int:
    """Simple lower bound: ``max(ceil(total / capacity), #{items > capacity / 2})``."""
    a = _validate(items, capacity)
    lb_volume = int(math.ceil(float(a.sum()) / capacity - 1e-9))
    lb_big = int(np.sum(a > capacity / 2.0 + 1e-12))
    return max(lb_volume, lb_big, 1)


def _finish(bins: List[List[int]], loads: List[float], items: np.ndarray, capacity: float, method: str,
            optimal: bool = False) -> PackingResult:
    lb = bin_packing_lower_bound(items, capacity)
    order = sorted(range(len(bins)), key=lambda b: -loads[b])
    return PackingResult([bins[b] for b in order], [float(loads[b]) for b in order], float(capacity), method, lb, optimal)


def first_fit_decreasing(items: Any, capacity: float) -> PackingResult:
    """First-fit decreasing (FFD): sort descending, place in the first bin with room."""
    a = _validate(items, capacity)
    order = list(np.argsort(-a, kind="stable"))
    bins: List[List[int]] = []
    loads: List[float] = []
    for idx in order:
        size = float(a[idx])
        placed = False
        for b in range(len(bins)):
            if loads[b] + size <= capacity + 1e-9:
                bins[b].append(int(idx))
                loads[b] += size
                placed = True
                break
        if not placed:
            bins.append([int(idx)])
            loads.append(size)
    return _finish(bins, loads, a, capacity, "first_fit_decreasing")


def best_fit_decreasing(items: Any, capacity: float) -> PackingResult:
    """Best-fit decreasing (BFD): place into the tightest bin that still fits."""
    a = _validate(items, capacity)
    order = list(np.argsort(-a, kind="stable"))
    bins: List[List[int]] = []
    loads: List[float] = []
    for idx in order:
        size = float(a[idx])
        best_b = -1
        best_room = float("inf")
        for b in range(len(bins)):
            room = capacity - loads[b]
            if room + 1e-9 >= size and room < best_room:
                best_room = room
                best_b = b
        if best_b >= 0:
            bins[best_b].append(int(idx))
            loads[best_b] += size
        else:
            bins.append([int(idx)])
            loads.append(size)
    return _finish(bins, loads, a, capacity, "best_fit_decreasing")


def bin_packing_exact(items: Any, capacity: float, max_nodes: int = 500_000) -> PackingResult:
    """Exact bin packing by depth-first branch-and-bound.

    Items are sorted decreasing; each item is tried in every open bin where it fits
    (skipping bins with equal current load to break symmetry) and in a new bin. The
    search is pruned by the incumbent bin count and the lower bound on the remaining
    volume. Intended for up to ~15-18 items; exceeding ``max_nodes`` raises ``RuntimeError``
    with the best solution found so far.
    """
    a = _validate(items, capacity)
    order = [int(i) for i in np.argsort(-a, kind="stable")]
    sizes = [float(a[i]) for i in order]
    n = len(order)
    lb = bin_packing_lower_bound(a, capacity)
    ffd = first_fit_decreasing(a, capacity)
    best_bins_sorted = [sorted(b, key=lambda idx: -a[idx]) for b in ffd.bins]
    best_loads = list(ffd.loads)
    nodes = 0
    bins: List[List[int]] = []
    loads: List[float] = []

    def dfs(k: int) -> None:
        nonlocal best_loads, best_bins_sorted, nodes
        nodes += 1
        if nodes > max_nodes:
            raise RuntimeError(f"bin packing exact search exceeded {max_nodes} nodes")
        if len(bins) >= len(best_loads):
            return
        if k == n:
            best_loads = list(loads)
            best_bins_sorted = [sorted(b, key=lambda idx: -a[idx]) for b in bins]
            return
        size = sizes[order[k]]
        tried_loads = set()
        for b in range(len(bins)):
            if loads[b] + size <= capacity + 1e-9 and round(loads[b], 9) not in tried_loads:
                tried_loads.add(round(loads[b], 9))
                bins[b].append(order[k])
                loads[b] += size
                dfs(k + 1)
                loads[b] -= size
                bins[b].pop()
        if len(bins) + 1 < len(best_loads):
            bins.append([order[k]])
            loads.append(size)
            dfs(k + 1)
            loads.pop()
            bins.pop()

    dfs(0)
    res = PackingResult(
        bins=[sorted(b, key=lambda idx: -a[idx]) for b in best_bins_sorted],
        loads=[float(x) for x in best_loads],
        capacity=float(capacity),
        method="exact-dfs",
        lower_bound=lb,
        optimal=True,
    )
    return res


def cut_stock(lengths: Any, stock_length: float, kerf: float = 0.0) -> Dict[str, Any]:
    """One-dimensional cutting stock via FFD on ``length + kerf`` per piece.

    Returns the number of stock bars, the cutting patterns (original piece indices per
    bar), waste per bar and the total waste. Not exact: use :func:`bin_packing_exact`
    for small instances when optimality matters.
    """
    a = _validate(lengths, stock_length)
    if kerf < 0:
        raise ValueError("kerf must be non-negative")
    effective = a + kerf
    if np.any(effective > stock_length + 1e-12):
        raise ValueError("a piece plus kerf exceeds the stock length")
    res = first_fit_decreasing(effective, stock_length)
    waste = [float(stock_length - res.loads[b]) for b in range(res.n_bins)]
    original_bins = [list(b) for b in res.bins]
    return {
        "n_stock": res.n_bins,
        "patterns": original_bins,
        "bar_usage": res.loads,
        "waste_per_bar": waste,
        "total_waste": float(sum(waste)),
        "utilization": float(a.sum() / (res.n_bins * stock_length)),
        "method": "ffd",
    }
