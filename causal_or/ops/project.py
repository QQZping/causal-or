"""Project scheduling: CPM, PERT three-point estimates and time-cost crashing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

from .lp import solve_lp

Activity = Union[Tuple[float, Sequence[str]], Mapping[str, Any]]


def _normalize_activities(activities: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    if not isinstance(activities, Mapping) or len(activities) == 0:
        raise ValueError("activities must be a non-empty mapping id -> spec")
    out: Dict[str, Dict[str, Any]] = {}
    for aid, spec in activities.items():
        if isinstance(spec, Mapping):
            info = dict(spec)
        elif isinstance(spec, (tuple, list)) and len(spec) == 2:
            info = {"duration": spec[0], "predecessors": list(spec[1])}
        else:
            raise ValueError(f"activity '{aid}' must be a mapping or (duration, predecessors) tuple")
        dur = info.get("duration")
        if dur is None or float(dur) < 0:
            raise ValueError(f"activity '{aid}' needs a non-negative duration")
        info["duration"] = float(dur)
        info["predecessors"] = list(info.get("predecessors", []))
        out[str(aid)] = info
    for aid, info in out.items():
        for p in info["predecessors"]:
            if p not in out:
                raise ValueError(f"activity '{aid}' has unknown predecessor '{p}'")
    return out


def _topological_order(acts: Dict[str, Dict[str, Any]]) -> List[str]:
    indeg = {a: 0 for a in acts}
    successors: Dict[str, List[str]] = {a: [] for a in acts}
    for a, info in acts.items():
        for p in info["predecessors"]:
            indeg[a] += 1
            successors[p].append(a)
    ready = sorted([a for a, d in indeg.items() if d == 0])
    order: List[str] = []
    while ready:
        a = ready.pop(0)
        order.append(a)
        for b in sorted(successors[a]):
            indeg[b] -= 1
            if indeg[b] == 0:
                ready.append(b)
                ready.sort()
    if len(order) != len(acts):
        raise ValueError("precedence network contains a cycle")
    return order


@dataclass
class ProjectResult:
    duration: float
    earliest_start: Dict[str, float]
    earliest_finish: Dict[str, float]
    latest_start: Dict[str, float]
    latest_finish: Dict[str, float]
    total_float: Dict[str, float]
    free_float: Dict[str, float]
    critical: List[str]
    order: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"CPM: project duration {self.duration:.2f}, critical activities {self.critical}"]
        for a in self.critical:
            lines.append(f"  {a:>6s}: ES={self.earliest_start[a]:.1f} EF={self.earliest_finish[a]:.1f} "
                         f"LS={self.latest_start[a]:.1f} LF={self.latest_finish[a]:.1f}")
        return "\n".join(lines)


def cpm(activities: Mapping[str, Any]) -> ProjectResult:
    """Critical path method on an activity-on-node network.

    Forward pass: ``ES = max(EF of predecessors)``, ``EF = ES + d``. Backward pass from
    the project duration ``T = max EF``: ``LF = min(LS of successors)`` (or ``T`` for
    activities without successors), ``LS = LF - d``. Total float is ``LS - ES`` and free
    float is ``min(ES of successors) - EF``; critical activities have zero total float.
    """
    acts = _normalize_activities(activities)
    order = _topological_order(acts)
    successors: Dict[str, List[str]] = {a: [] for a in acts}
    for a, info in acts.items():
        for p in info["predecessors"]:
            successors[p].append(a)
    ES, EF = {}, {}
    for a in order:
        preds = acts[a]["predecessors"]
        ES[a] = max((EF[p] for p in preds), default=0.0)
        EF[a] = ES[a] + acts[a]["duration"]
    T = max(EF.values())
    LS, LF = {}, {}
    for a in reversed(order):
        succ = successors[a]
        LF[a] = min((LS[s] for s in succ), default=T)
        LS[a] = LF[a] - acts[a]["duration"]
    total_float = {a: LS[a] - ES[a] for a in acts}
    free_float = {a: (min((ES[s] for s in successors[a]), default=T) - EF[a]) for a in acts}
    critical = [a for a in order if abs(total_float[a]) < 1e-9]
    return ProjectResult(float(T), ES, EF, LS, LF, total_float, free_float, critical, order)


def pert_estimate(activities: Mapping[str, Any], deadline: Optional[float] = None) -> Dict[str, Any]:
    """Three-point PERT analysis.

    Each activity provides ``optimistic``, ``most_likely`` and ``pessimistic`` durations.
    Expected duration is ``(o + 4m + p) / 6`` with variance ``((p - o)/6)^2``; the project
    duration is the critical path length using expected durations and its variance is the
    sum of critical-activity variances. If ``deadline`` is given, the normal-approximation
    probability of finishing on time is returned.
    """
    if not isinstance(activities, Mapping) or not activities:
        raise ValueError("activities must be a non-empty mapping")
    expected: Dict[str, Any] = {}
    variance: Dict[str, float] = {}
    for aid, spec in activities.items():
        if not isinstance(spec, Mapping):
            raise ValueError("PERT activities must be mappings with three-point estimates")
        for key in ("optimistic", "most_likely", "pessimistic"):
            if key not in spec:
                raise ValueError(f"activity '{aid}' is missing '{key}'")
        o, m, p = float(spec["optimistic"]), float(spec["most_likely"]), float(spec["pessimistic"])
        if not (0 <= o <= m <= p):
            raise ValueError(f"activity '{aid}' must satisfy 0 <= optimistic <= most_likely <= pessimistic")
        te = (o + 4.0 * m + p) / 6.0
        expected[str(aid)] = {"duration": te, "predecessors": list(spec.get("predecessors", []))}
        variance[str(aid)] = ((p - o) / 6.0) ** 2
    res = cpm(expected)
    project_var = float(sum(variance[a] for a in res.critical))
    out: Dict[str, Any] = {
        "expected_duration": res.duration,
        "variance": project_var,
        "std_dev": math.sqrt(project_var),
        "critical": res.critical,
        "activity_expected": {str(a): float(v["duration"]) for a, v in expected.items()},
        "activity_variance": variance,
    }
    if deadline is not None:
        if project_var <= 0:
            out["probability_on_time"] = 1.0 if deadline >= res.duration else 0.0
        else:
            out["probability_on_time"] = float(stats.norm.cdf((deadline - res.duration) / math.sqrt(project_var)))
    return out


@dataclass
class CrashingResult:
    status: str
    target_duration: float
    achieved_duration: float
    original_duration: float
    total_cost: float
    crash: Dict[str, float]
    message: str = ""

    def summary(self) -> str:
        crashed = {k: round(v, 3) for k, v in self.crash.items() if v > 1e-8}
        return (
            f"Crashing ({self.status}): {self.original_duration:.2f} -> {self.achieved_duration:.2f} "
            f"(target {self.target_duration:.2f}), cost {self.total_cost:.2f}, crashed={crashed}"
        )


def crash_project(
    activities: Mapping[str, Any],
    crash_limits: Mapping[str, Tuple[float, float]],
    target_duration: float,
) -> CrashingResult:
    """Minimum-cost schedule crashing via linear programming.

    ``crash_limits[aid] = (max_crash, cost_per_unit)``. Decision variables are activity
    start times ``s_i >= 0`` and crash amounts ``0 <= x_i <= max_crash_i``; the LP is

    ```
    min  sum_i c_i x_i
    s.t. s_i >= s_p + (d_p - x_p)        for every precedence p -> i
         s_i + (d_i - x_i) <= target     for every activity i
    ```

    solved with the package simplex. Infeasible targets (below the fully crashed
    critical path) return ``status="infeasible"``.
    """
    acts = _normalize_activities(activities)
    if target_duration < 0:
        raise ValueError("target_duration must be non-negative")
    ids = list(acts.keys())
    index = {a: i for i, a in enumerate(ids)}
    n = len(ids)
    crash_cap = np.zeros(n)
    crash_cost = np.zeros(n)
    for aid in ids:
        if aid in crash_limits:
            cap, cost = crash_limits[aid]
            if cap < 0 or cost < 0:
                raise ValueError("crash limits must be non-negative")
            if cap > acts[aid]["duration"] + 1e-12:
                raise ValueError(f"max crash for '{aid}' exceeds its duration")
            crash_cap[index[aid]] = float(cap)
            crash_cost[index[aid]] = float(cost)
    # variables: [s_0..s_{n-1}, x_0..x_{n-1}]
    c = np.zeros(2 * n)
    c[n:] = crash_cost
    rows: List[np.ndarray] = []
    rhs: List[float] = []

    def add_row(coeffs: Dict[int, float], bound: float) -> None:
        row = np.zeros(2 * n)
        for j, v in coeffs.items():
            row[j] = v
        rows.append(row)
        rhs.append(bound)

    for aid in ids:
        i = index[aid]
        for p in acts[aid]["predecessors"]:
            j = index[p]
            # s_p - s_i - x_p <= -d_p
            add_row({j: 1.0, i: -1.0, n + j: -1.0}, -acts[p]["duration"])
        # s_i - x_i <= target - d_i
        add_row({i: 1.0, n + i: -1.0}, target_duration - acts[aid]["duration"])
    for i in range(n):
        if crash_cap[i] > 0:
            add_row({n + i: 1.0}, crash_cap[i])
    res = solve_lp(c, np.asarray(rows), np.asarray(rhs), maximize=False)
    original = cpm(acts).duration
    if res.status != "optimal":
        return CrashingResult("infeasible" if res.status == "infeasible" else res.status,
                              float(target_duration), float("nan"), float(original), float("nan"), {},
                              res.message or "target duration cannot be reached with the given crash limits")
    x = res.x[n:]
    crash = {aid: float(x[index[aid]]) for aid in ids}
    new_acts = {aid: {"duration": max(acts[aid]["duration"] - crash[aid], 0.0),
                      "predecessors": acts[aid]["predecessors"]} for aid in ids}
    achieved = cpm(new_acts).duration
    return CrashingResult("optimal", float(target_duration), float(achieved), float(original),
                          float(res.objective), crash)
