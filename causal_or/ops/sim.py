"""Discrete-event simulation: queues, unreliable flow shops and inventory policies."""

from __future__ import annotations

import heapq
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def simulate_queue(
    lam: float,
    mu: float,
    c: int = 1,
    n_customers: int = 5000,
    seed: int = 0,
    warmup: int = 0,
) -> Dict[str, float]:
    """Event-driven FCFS M/M/c simulation.

    Returns customer-average waiting time ``Wq``, system time ``W``, time-average number
    in system ``L`` and in queue ``Lq``, server utilisation and the fraction who wait.
    """
    if lam <= 0 or mu <= 0 or c < 1:
        raise ValueError("lam, mu must be positive and c >= 1")
    if n_customers < 2:
        raise ValueError("n_customers must be >= 2")
    if not (0 <= warmup < n_customers):
        raise ValueError("warmup must lie in [0, n_customers)")
    rng = np.random.default_rng(seed)
    arr = np.empty(n_customers)
    start = np.empty(n_customers)
    depart = np.empty(n_customers)
    t = 0.0
    for i in range(n_customers):
        arr[i] = t
        t += rng.exponential(1.0 / lam)
    depart_heap: List[Tuple[float, int]] = []
    queue: List[int] = []
    busy = 0
    num_system = 0
    num_queue = 0
    area_system = 0.0
    area_queue = 0.0
    last = 0.0
    next_arr = 0
    n_done = 0
    while n_done < n_customers:
        t_arr = arr[next_arr] if next_arr < n_customers else math.inf
        t_dep = depart_heap[0][0] if depart_heap else math.inf
        if t_arr == math.inf and t_dep == math.inf:
            break
        if t_arr <= t_dep:
            now = t_arr
            area_system += num_system * (now - last)
            area_queue += num_queue * (now - last)
            last = now
            i = next_arr
            next_arr += 1
            if busy < c:
                busy += 1
                start[i] = now
                num_system += 1
                heapq.heappush(depart_heap, (now + rng.exponential(1.0 / mu), i))
            else:
                queue.append(i)
                num_queue += 1
                num_system += 1
        else:
            now, i = heapq.heappop(depart_heap)
            area_system += num_system * (now - last)
            area_queue += num_queue * (now - last)
            last = now
            depart[i] = now
            n_done += 1
            num_system -= 1
            busy -= 1
            if queue:
                j = queue.pop(0)
                num_queue -= 1  # the customer is already counted in num_system
                busy += 1
                start[j] = now
                heapq.heappush(depart_heap, (now + rng.exponential(1.0 / mu), j))
    end_time = float(last)
    wait = start - arr
    syst = depart - arr
    sl = slice(warmup, n_customers)
    return {
        "Wq": float(wait[sl].mean()),
        "W": float(syst[sl].mean()),
        "L": float(area_system / end_time),
        "Lq": float(area_queue / end_time),
        "utilisation": float(np.sum(depart - start) / (c * end_time)),
        "p_wait": float(np.mean(wait[sl] > 1e-9)),
        "n_customers": int(n_customers - warmup),
    }


def simulate_flowshop(
    times: Any,
    perm: Optional[Sequence[int]] = None,
    failures: Optional[Sequence[Tuple[float, float]]] = None,
    horizon: float = 10000.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Simulation of a permutation flow shop with optional machine breakdowns.

    Parameters
    ----------
    times : (n_jobs, n_machines) processing times
    perm : job order (default ``range(n_jobs)``)
    failures : optional list of ``(mtbf, mttr)`` per machine. Up-times and repair times are
        exponential; a job in process when a breakdown occurs is interrupted and resumes
        after the repair (preemptive-resume). ``None`` reproduces the deterministic
        recursion of :func:`causal_or.ops.scheduling.flowshop_makespan`.
    """
    T = np.asarray(times, dtype=float)
    if T.ndim != 2:
        raise ValueError("times must be a 2-D matrix")
    n, m = T.shape
    if perm is None:
        perm = list(range(n))
    perm = list(perm)
    if sorted(perm) != list(range(n)):
        raise ValueError("perm must be a permutation of range(n_jobs)")
    rng = np.random.default_rng(seed)
    cal: List[List[Tuple[float, float]]] = []
    if failures is not None:
        if len(failures) != m:
            raise ValueError("failures must have one (mtbf, mttr) pair per machine")
        for mtbf, mttr in failures:
            if mtbf <= 0 or mttr < 0:
                raise ValueError("mtbf must be positive and mttr non-negative")
            intervals = []
            t = rng.exponential(mtbf)
            while t < horizon:
                d = rng.exponential(mttr) if mttr > 0 else 0.0
                intervals.append((t, t + d))
                t = t + d + rng.exponential(mtbf)
            cal.append(intervals)
    else:
        cal = [[] for _ in range(m)]

    def advance(machine: int, start: float, duration: float) -> float:
        """Finish time of ``duration`` units of work starting at ``start`` on ``machine``."""
        cur = start
        remaining = duration
        for b0, b1 in cal[machine]:
            if b1 <= cur:
                continue
            if b0 >= cur + remaining:
                break
            if b0 > cur:
                remaining -= b0 - cur
                cur = b0
            cur = max(cur, b1)
        return cur + remaining

    machine_free = [0.0] * m
    completion = np.zeros(n)
    for j in perm:
        t_ready = 0.0
        for k in range(m):
            st = max(t_ready, machine_free[k])
            en = advance(k, st, float(T[j, k]))
            machine_free[k] = en
            t_ready = en
        completion[j] = t_ready
    makespan = float(max(completion))
    busy = [float(T[:, k].sum()) for k in range(m)]
    return {
        "makespan": makespan,
        "completion": completion,
        "machine_busy": busy,
        "utilisation": [b / makespan if makespan > 0 else 0.0 for b in busy],
        "permutation": perm,
    }


def simulate_inventory_ss(
    s: int,
    S: int,
    demand_sampler: Callable[[np.random.Generator], int],
    n_periods: int = 3000,
    lead_time: int = 0,
    holding_cost: float = 1.0,
    stockout_cost: float = 6.0,
    fixed_order_cost: float = 12.0,
    unit_cost: float = 2.0,
    seed: int = 0,
) -> Dict[str, float]:
    """Periodic-review lost-sales (s, S) simulation with deterministic lead time.

    Inventory position = on hand + pipeline decides ordering: an order raising the
    position to ``S`` is placed whenever the position is at or below ``s``. Demands are
    drawn from ``demand_sampler(rng)``.
    """
    if s >= S:
        raise ValueError("require s < S")
    if n_periods < 10:
        raise ValueError("n_periods must be >= 10")
    if lead_time < 0:
        raise ValueError("lead_time must be non-negative")
    rng = np.random.default_rng(seed)
    on_hand = max(S, 0)
    pipeline: List[Tuple[int, int]] = []
    total_holding = total_stockout = total_ordering = 0.0
    total_demand = total_sales = 0.0
    no_stockout = 0
    inv_area = 0.0
    n_orders = 0
    for t in range(n_periods):
        if pipeline:
            arrived_sum = 0
            remaining: List[Tuple[int, int]] = []
            for at, q in pipeline:
                if at <= t:
                    arrived_sum += q
                else:
                    remaining.append((at, q))
            pipeline = remaining
            on_hand += arrived_sum
        position = on_hand + sum(q for _, q in pipeline)
        if position <= s:
            q = S - position
            total_ordering += fixed_order_cost + unit_cost * q
            n_orders += 1
            pipeline.append((t + lead_time, q))
        d = int(demand_sampler(rng))
        sales = min(on_hand, d)
        lost = d - sales
        on_hand -= sales
        total_holding += holding_cost * on_hand
        total_stockout += stockout_cost * lost
        total_demand += d
        total_sales += sales
        inv_area += on_hand
        if lost == 0:
            no_stockout += 1
    total_cost = total_ordering + total_holding + total_stockout
    return {
        "mean_cost_per_period": float(total_cost / n_periods),
        "holding_per_period": float(total_holding / n_periods),
        "stockout_per_period": float(total_stockout / n_periods),
        "ordering_per_period": float(total_ordering / n_periods),
        "cycle_service_level": float(no_stockout / n_periods),
        "fill_rate": float(total_sales / total_demand) if total_demand > 0 else 1.0,
        "mean_on_hand": float(inv_area / n_periods),
        "mean_order_size": float((total_ordering - fixed_order_cost * n_orders) / unit_cost / max(n_orders, 1)),
        "n_orders": int(n_orders),
    }
