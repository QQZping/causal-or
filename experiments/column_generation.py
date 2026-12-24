#!/usr/bin/env python3
"""Prototype: cutting stock by column generation.

Master LP (Gilmore-Gomory): minimise the number of stock bars

    min  sum_p x_p
    s.t. sum_p a_ip x_p >= d_i   for every item type i,     x_p >= 0

where pattern `p` cuts `a_ip` copies of item `i`. Instead of enumerating all patterns,
start with one pattern per item type and solve the pricing subproblem with dual values
`y_i`: maximise `sum_i y_i a_i` subject to `sum_i l_i a_i <= L` (an unbounded integer
knapsack solved by DP over integer lengths). Patterns with positive reduced cost
`1 - sum_i y_i a_i` are added until none exists. The final master objective is the LP
lower bound (ceil = lower bound on integer bars); a simple ceiling rounding gives a
feasible integer plan.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_or.ops.packing import first_fit_decreasing  # noqa: E402


def pricing_knapsack(duals, lengths, capacity):
    """Unbounded integer knapsack max sum duals[i]*a_i s.t. sum lengths[i]*a_i <= capacity."""
    cap = int(capacity)
    dp = np.zeros(cap + 1)
    choice = np.full(cap + 1, -1, dtype=int)
    for c in range(1, cap + 1):
        best, best_i = dp[c - 1], -1
        for i, (li, val) in enumerate(zip(lengths, duals)):
            if val <= 1e-12 or li > c:
                continue
            cand = dp[c - li] + val
            if cand > best + 1e-12:
                best, best_i = cand, i
        dp[c] = best
        choice[c] = best_i
    counts = np.zeros(len(lengths), dtype=int)
    c = cap
    while c > 0:
        i = choice[c]
        if i < 0:
            c -= 1
            continue
        counts[i] += 1
        c -= int(lengths[i])
    return float(dp[cap]), counts


def column_generation(lengths, demands, capacity, max_iter=500, tol=1e-8):
    lengths = np.asarray(lengths, dtype=int)
    demands = np.asarray(demands, dtype=float)
    patterns = []
    for i, li in enumerate(lengths):
        if li > capacity:
            raise ValueError("item longer than stock")
        a = np.zeros(len(lengths), dtype=int)
        a[i] = int(capacity // li)
        patterns.append(a)
    history = []
    for it in range(max_iter):
        A = np.array(patterns, dtype=float).T  # types x patterns
        res = linprog(np.ones(A.shape[1]), A_ub=-A, b_ub=-demands, bounds=[(0, None)] * A.shape[1], method="highs")
        if not res.success:
            raise RuntimeError("master LP failed: " + res.message)
        duals = -np.asarray(res.ineqlin.marginals, dtype=float)
        best_val, counts = pricing_knapsack(duals, lengths, capacity)
        reduced = 1.0 - best_val
        history.append((it, float(res.fun), float(best_val)))
        if reduced >= -tol:
            x = res.x
            return {"lp_bound": float(res.fun), "patterns": patterns, "x": x, "duals": duals,
                    "iterations": it + 1, "history": history}
        if any(np.array_equal(counts, p) for p in patterns):
            # degeneracy guard: a duplicate pattern with negative reduced cost would cycle
            return {"lp_bound": float(res.fun), "patterns": patterns, "x": res.x, "duals": duals,
                    "iterations": it + 1, "history": history}
        patterns.append(counts)
    raise RuntimeError("column generation did not converge")


def integer_plan_from_master(res):
    """Simple ceiling rounding of the LP solution -> feasible integer plan."""
    patterns, x = res["patterns"], res["x"]
    bars = []
    for p, xp in zip(patterns, x):
        if xp > 1e-9:
            bars.extend([tuple(np.asarray(p, dtype=int))] * int(math.ceil(xp - 1e-9)))
    counts = np.sum(np.array(bars), axis=0).astype(float)
    return len(bars), counts


def main():
    lengths = [45, 36, 31, 28, 24, 20, 18, 14, 11, 8]
    demands = [12, 15, 18, 20, 25, 22, 30, 35, 40, 45]
    capacity = 100
    res = column_generation(lengths, demands, capacity)
    bars_round, produced = integer_plan_from_master(res)
    expanded = []
    for li, d in zip(lengths, demands):
        expanded.extend([li] * int(d))
    ffd = first_fit_decreasing(expanded, capacity)
    print(f"types={len(lengths)}, total items={len(expanded)}, stock length={capacity}")
    print(f"column generation: {res['iterations']} pricing rounds, {len(res['patterns'])} patterns, "
          f"LP bound = {res['lp_bound']:.3f} -> at least {math.ceil(res['lp_bound'] - 1e-9)} bars")
    print(f"ceiling rounding of master : {bars_round} bars (feasible: {bool(np.all(produced >= demands))})")
    print(f"FFD heuristic              : {ffd.n_bins} bars (lower bound {ffd.lower_bound})")
    print("duals (item types):", np.round(res["duals"], 3).tolist())
    print("last pricing values (dual sum, 1.0 = break-even):", [(i, round(v, 4)) for i, _, v in res["history"][-3:]])


if __name__ == "__main__":
    main()
