"""Deterministic and heuristic scheduling: single machine, flow shop and job shop."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Schedule = List[int]


# ---------------------------------------------------------------------------
# Single machine
# ---------------------------------------------------------------------------
def completion_times(order: Sequence[int], p: Sequence[float]) -> np.ndarray:
    """Completion time of each job ``j`` in the sequence ``order``."""
    p = np.asarray(p, dtype=float)
    out = np.zeros(p.size, dtype=float)
    t = 0.0
    for j in order:
        t += p[j]
        out[j] = t
    return out


def spt(p: Sequence[float]) -> Schedule:
    """Shortest processing time: minimises mean flow time / total completion time."""
    return [int(i) for i in np.argsort(np.asarray(p, dtype=float), kind="stable")]


def wspt(p: Sequence[float], w: Sequence[float]) -> Schedule:
    """Weighted shortest processing time (Smith's rule): minimises weighted completion time."""
    p = np.asarray(p, dtype=float)
    w = np.asarray(w, dtype=float)
    ratio = p / np.maximum(w, 1e-12)
    return [int(i) for i in np.argsort(ratio, kind="stable")]


def edd(d: Sequence[float]) -> Schedule:
    """Earliest due date: minimises maximum lateness ``Lmax``."""
    return [int(i) for i in np.argsort(np.asarray(d, dtype=float), kind="stable")]


def moore_hodgson(p: Sequence[float], d: Sequence[float]) -> Tuple[Schedule, int, List[int]]:
    """Moore-Hodgson algorithm for ``1 || sum U_j`` (minimise number of tardy jobs).

    Returns ``(order, n_tardy, tardy_jobs)`` where ``order`` lists on-time jobs first
    (EDD order) followed by the tardy jobs.
    """
    p = np.asarray(p, dtype=float)
    d = np.asarray(d, dtype=float)
    if p.shape != d.shape:
        raise ValueError("p and d must have the same length")
    idx = np.argsort(d, kind="stable")
    on_time: List[int] = []
    total = 0.0
    for j in idx:
        on_time.append(int(j))
        total += p[j]
        if total > d[j] + 1e-12:
            # drop the longest job seen so far
            longest = max(on_time, key=lambda k: p[k])
            on_time.remove(longest)
            total -= p[longest]
    on_time_set = set(on_time)
    tardy = [int(j) for j in idx if int(j) not in on_time_set]
    order = on_time + tardy
    return order, len(tardy), tardy


def single_machine_metrics(order: Sequence[int], p: Sequence[float], d: Optional[Sequence[float]] = None,
                           w: Optional[Sequence[float]] = None) -> Dict[str, float]:
    """Summary metrics for a single-machine sequence."""
    p = np.asarray(p, dtype=float)
    C = completion_times(order, p)
    out = {
        "makespan": float(C.max()),
        "total_completion": float(C.sum()),
        "mean_completion": float(C.mean()),
    }
    if w is not None:
        w = np.asarray(w, dtype=float)
        out["total_weighted_completion"] = float((w * C).sum())
    if d is not None:
        d = np.asarray(d, dtype=float)
        L = C - d
        T = np.maximum(L, 0.0)
        out["lmax"] = float(L.max())
        out["total_tardiness"] = float(T.sum())
        out["n_tardy"] = float(np.sum(T > 1e-9))
    return out


def lpt(p: Sequence[float], m: int) -> Tuple[List[List[int]], float]:
    """Longest processing time list scheduling on ``m`` identical parallel machines.

    Returns ``(assignment, makespan)`` where ``assignment[i]`` is the list of jobs on
    machine ``i``.
    """
    if m < 1:
        raise ValueError("m must be >= 1")
    p = np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    loads = np.zeros(m)
    assignment: List[List[int]] = [[] for _ in range(m)]
    for j in order:
        k = int(np.argmin(loads))
        assignment[k].append(int(j))
        loads[k] += p[j]
    return assignment, float(loads.max())


# ---------------------------------------------------------------------------
# Flow shop
# ---------------------------------------------------------------------------
def flowshop_makespan(perm: Sequence[int], times) -> Tuple[float, np.ndarray]:
    """Makespan of a permutation flow shop.

    Parameters
    ----------
    perm : job sequence
    times : array (n_jobs, n_machines) of processing times

    Returns ``(makespan, C)`` where ``C[i, m]`` is the completion time of the job in
    position ``i`` on machine ``m``.
    """
    T = np.asarray(times, dtype=float)
    if T.ndim != 2:
        raise ValueError("times must be a 2-D (jobs x machines) matrix")
    n, m = T.shape
    perm = list(perm)
    if len(perm) == 0 or len(set(perm)) != len(perm) or any((j < 0 or j >= n) for j in perm):
        raise ValueError("perm must contain distinct valid job indices")
    C = np.zeros((len(perm), m))
    for i, j in enumerate(perm):
        for k in range(m):
            prev_job = C[i - 1, k] if i > 0 else 0.0
            prev_mach = C[i, k - 1] if k > 0 else 0.0
            C[i, k] = max(prev_job, prev_mach) + T[j, k]
    return float(C[-1, -1]), C


def johnson(times_2m) -> Schedule:
    """Johnson's rule: optimal two-machine flow-shop permutation."""
    T = np.asarray(times_2m, dtype=float)
    if T.ndim != 2 or T.shape[1] != 2:
        raise ValueError("Johnson's rule requires an (n_jobs, 2) matrix")
    p1 = T[:, 0].tolist()
    p2 = T[:, 1].tolist()
    front: List[int] = []
    back: List[int] = []
    remaining = set(range(len(p1)))
    while remaining:
        best_j = min(remaining, key=lambda j: (min(p1[j], p2[j]), j))
        if p1[best_j] <= p2[best_j]:
            front.append(best_j)
        else:
            back.append(best_j)
        remaining.remove(best_j)
    return front + back[::-1]


def neh(times) -> Tuple[Schedule, float]:
    """NEH heuristic for the permutation flow shop ``Fm || Cmax``."""
    T = np.asarray(times, dtype=float)
    n = T.shape[0]
    order = [int(j) for j in np.argsort(-T.sum(axis=1), kind="stable")]
    seq: Schedule = [order[0]]
    best = flowshop_makespan(seq, T)[0]
    for job in order[1:]:
        best_ms = math.inf
        best_pos = 0
        for pos in range(len(seq) + 1):
            cand = seq[:pos] + [job] + seq[pos:]
            ms, _ = flowshop_makespan(cand, T)
            if ms < best_ms - 1e-12:
                best_ms = ms
                best_pos = pos
        seq = seq[:best_pos] + [job] + seq[best_pos:]
        best = best_ms
    return seq, float(best)


def flowshop_lower_bound(times) -> float:
    """Simple machine-based lower bound on the flow-shop makespan."""
    T = np.asarray(times, dtype=float)
    n, m = T.shape
    lb = 0.0
    total_all = T.sum()
    for k in range(m):
        load_k = T[:, k].sum()
        min_before = min(T[j, :k].sum() for j in range(n))
        min_after = min(T[j, k + 1:].sum() for j in range(n)) if k + 1 < m else 0.0
        lb = max(lb, load_k + min_before + min_after)
    return float(max(lb, T.sum(axis=1).max(), total_all / m))


# ---------------------------------------------------------------------------
# Job shop
# ---------------------------------------------------------------------------
#: Fisher-Thompson 6x6 benchmark instance (optimal makespan 55).
FT06: List[List[Tuple[int, int]]] = [
    [(2, 1), (0, 3), (1, 6), (3, 7), (5, 3), (4, 6)],
    [(1, 8), (2, 5), (4, 10), (5, 10), (0, 10), (3, 4)],
    [(2, 5), (3, 4), (5, 8), (0, 9), (1, 1), (4, 7)],
    [(1, 5), (0, 5), (2, 5), (3, 3), (4, 8), (5, 9)],
    [(2, 9), (1, 3), (4, 5), (5, 4), (0, 3), (3, 1)],
    [(1, 3), (3, 3), (5, 9), (0, 10), (4, 4), (2, 1)],
]
FT06_OPTIMUM = 55


def validate_job_shop(instance: Sequence[Sequence[Tuple[int, int]]]) -> None:
    if len(instance) == 0:
        raise ValueError("job shop instance is empty")
    for j, job in enumerate(instance):
        if len(job) == 0:
            raise ValueError(f"job {j} has no operations")
        seen = set()
        for m, dur in job:
            if m in seen:
                raise ValueError(f"job {j} visits machine {m} more than once")
            seen.add(m)
            if dur < 0:
                raise ValueError("processing times must be non-negative")


def list_to_base(instance) -> List[int]:
    """Base job-id sequence ``[0,0,...,1,1,...]`` used as the SA starting point."""
    return [j for j, job in enumerate(instance) for _ in job]


def decode_job_sequence(instance, seq: Sequence[int]) -> Tuple[float, Dict[Tuple[int, int], float]]:
    """Serial schedule generation (semi-active) from a job-id priority sequence.

    ``seq`` must contain job ``j`` exactly ``len(instance[j])`` times. Each occurrence
    schedules the next unscheduled operation of that job at the earliest time at which
    both the job and the required machine are free. Returns ``(makespan, starts)``.
    """
    n_jobs = len(instance)
    counts = [0] * n_jobs
    for j in seq:
        if j < 0 or j >= n_jobs:
            raise ValueError(f"invalid job id {j}")
        counts[j] += 1
    for j in range(n_jobs):
        if counts[j] != len(instance[j]):
            raise ValueError(f"sequence must contain job {j} exactly {len(instance[j])} times")
    next_op = [0] * n_jobs
    job_ready = [0.0] * n_jobs
    machine_ready: Dict[int, float] = {}
    starts: Dict[Tuple[int, int], float] = {}
    for j in seq:
        k = next_op[j]
        m, dur = instance[j][k]
        st = max(job_ready[j], machine_ready.get(m, 0.0))
        en = st + dur
        starts[(j, k)] = st
        job_ready[j] = en
        machine_ready[m] = en
        next_op[j] += 1
    return float(max(job_ready)), starts


def job_shop_makespan(instance, seq: Sequence[int]) -> float:
    return decode_job_sequence(instance, seq)[0]


@dataclass
class JobShopResult:
    sequence: List[int]
    makespan: float
    history: List[float] = field(default_factory=list)
    iterations: int = 0


def simulated_annealing_job_shop(
    instance,
    n_iter: int = 30000,
    seed: int = 0,
    t0: Optional[float] = None,
    t_end: Optional[float] = None,
    restarts: int = 1,
) -> JobShopResult:
    """Simulated annealing over job-id sequences for the job shop makespan objective.

    Neighbourhood: move a randomly chosen occurrence of a job to a random position
    (insertion), which preserves the multiset of job ids. Temperature decays
    geometrically from ``t0`` to ``t_end``; defaults are 5% and 0.1% of the initial
    makespan.
    """
    validate_job_shop(instance)
    rng = np.random.default_rng(seed)
    base = list_to_base(instance)
    best_seq = list(base)
    best_ms = job_shop_makespan(instance, base)
    history: List[float] = [best_ms]
    total_iter = 0
    L = len(base)
    if L <= 1:
        return JobShopResult(best_seq, best_ms, history, 0)
    for r in range(max(1, restarts)):
        if r == 0:
            cur = list(base)
            # random shuffle improves start diversity
            rng.shuffle(cur)
        else:
            cur = list(best_seq)
            # perturb best solution
            for _ in range(max(2, L // 6)):
                i, j = rng.integers(0, L, size=2)
                cur.insert(int(j), cur.pop(int(i)))
        cur_ms = job_shop_makespan(instance, cur)
        T0 = t0 if t0 is not None else max(0.05 * cur_ms, 1.0)
        Tf = t_end if t_end is not None else max(0.001 * cur_ms, 1e-3)
        decay = (Tf / T0) ** (1.0 / max(n_iter, 1))
        T = T0
        for it in range(n_iter):
            i, j = rng.integers(0, L, size=2)
            cand = list(cur)
            job = cand.pop(int(i))
            cand.insert(int(j), job)
            cand_ms = job_shop_makespan(instance, cand)
            delta = cand_ms - cur_ms
            if delta <= 0 or rng.uniform() < math.exp(-delta / max(T, 1e-12)):
                cur, cur_ms = cand, cand_ms
                if cur_ms < best_ms - 1e-9:
                    best_ms = cur_ms
                    best_seq = list(cur)
                    history.append(best_ms)
            T *= decay
            total_iter += 1
    return JobShopResult(best_seq, float(best_ms), history, total_iter)


def giffler_thompson(instance, rule: str = "mwkr") -> JobShopResult:
    """Active schedule construction with a dispatching rule (MWKR / SPT / LPT / FCFS).

    A deterministic baseline that the metaheuristic is benchmarked against.
    """
    validate_job_shop(instance)
    n_jobs = len(instance)
    work_remaining = [sum(d for _, d in job) for job in instance]
    next_op = [0] * n_jobs
    job_ready = [0.0] * n_jobs
    machine_ready: Dict[int, float] = {}
    seq: List[int] = []
    while any(next_op[j] < len(instance[j]) for j in range(n_jobs)):
        # candidate operations: next op of each unfinished job
        cands = []
        for j in range(n_jobs):
            if next_op[j] < len(instance[j]):
                m, dur = instance[j][next_op[j]]
                est = max(job_ready[j], machine_ready.get(m, 0.0))
                cands.append((j, m, dur, est))
        # operation with earliest completion time sets the machine m*
        j_star, m_star, dur_star, est_star = min(cands, key=lambda c: (c[3] + c[2], c[0]))
        conflict = [c for c in cands if c[1] == m_star and c[3] < est_star + dur_star - 1e-12]
        if rule == "mwkr":
            j_pick = max(conflict, key=lambda c: (work_remaining[c[0]], -c[0]))[0]
        elif rule == "spt":
            j_pick = min(conflict, key=lambda c: (c[2], c[0]))[0]
        elif rule == "lpt":
            j_pick = max(conflict, key=lambda c: (c[2], -c[0]))[0]
        else:  # fcfs
            j_pick = min(conflict, key=lambda c: c[0])[0]
        j = j_pick
        m, dur = instance[j][next_op[j]]
        st = max(job_ready[j], machine_ready.get(m, 0.0))
        en = st + dur
        job_ready[j] = en
        machine_ready[m] = en
        work_remaining[j] -= dur
        next_op[j] += 1
        seq.append(j)
    ms = job_shop_makespan(instance, seq)
    return JobShopResult(seq, ms, [ms], 0)


def random_job_shop_instance(n_jobs: int = 6, n_machines: int = 6, seed: int = 0,
                             low: int = 1, high: int = 10) -> List[List[Tuple[int, int]]]:
    """Random job shop instance where each job visits every machine exactly once."""
    rng = np.random.default_rng(seed)
    inst = []
    for _ in range(n_jobs):
        route = rng.permutation(n_machines)
        inst.append([(int(m), int(rng.integers(low, high + 1))) for m in route])
    return inst
