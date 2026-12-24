"""Staggered difference-in-differences: Callaway-Sant'Anna group-time ATT(g, t)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


@dataclass
class StaggeredResult:
    groups: List[int]
    att_gt: List[Dict[str, float]]
    overall_att: float
    overall_se: float
    overall_ci: Tuple[float, float]
    event_study: List[Dict[str, float]]
    alpha: float
    n_units: int
    n_boot: int
    n_boot_valid: int
    min_period: int = 0

    def summary(self) -> str:
        lines = [
            f"Callaway-Sant'Anna staggered DiD ({self.n_units} units, cohorts {self.groups})",
            f"  overall ATT = {self.overall_att:.4f} (bootstrap SE {self.overall_se:.4f}, "
            f"{100 * (1 - self.alpha):.0f}% CI [{self.overall_ci[0]:.4f}, {self.overall_ci[1]:.4f}])",
            "  group-time ATT(g, t):",
        ]
        for row in self.att_gt:
            lines.append(f"    g={int(row['group']):>2d} t={int(row['time']):>2d}: {row['att']: .4f} (SE {row['se']:.4f})")
        lines.append("  event study (relative period -> ATT):")
        for row in self.event_study:
            lines.append(f"    k={int(row['rel_time']):>3d}: {row['att']: .4f} (SE {row['se']:.4f})")
        return "\n".join(lines)


def _weighted_event(atts: np.ndarray, cells: List[Dict[str, Any]], w: Dict[int, float]) -> Tuple[float, Dict[int, float]]:
    """Aggregate cell ATTs into the overall ATT and event-study averages."""
    by_group: Dict[int, List[float]] = {}
    rel_num: Dict[int, float] = {}
    rel_den: Dict[int, float] = {}
    for a, cell in zip(atts, cells):
        g = cell["g"]
        by_group.setdefault(g, []).append(float(a))
        rel = cell["rel"]
        rel_num[rel] = rel_num.get(rel, 0.0) + w[g] * float(a)
        rel_den[rel] = rel_den.get(rel, 0.0) + w[g]
    overall = 0.0
    total_w = 0.0
    for g, vals in by_group.items():
        overall += w[g] * float(np.mean(vals))
        total_w += w[g]
    overall = overall / total_w if total_w > 0 else float("nan")
    event = {rel: rel_num[rel] / rel_den[rel] for rel in rel_num if rel_den[rel] > 0}
    return overall, event


class CallawaySantAnna:
    """Unconditional Callaway-Sant'Anna estimator for staggered adoption panels.

    Units are first treated at cohort time ``g`` (``first_treat = inf`` for never
    treated). For every cohort ``g`` and post period ``t >= g`` the group-time effect is

    ```
    ATT(g, t) = E[ Y_t - Y_{g-1} | G = g ] - E[ Y_t - Y_{g-1} | not yet treated at t ]
    ```

    using the not-yet-treated units (including never-treated) as controls. Compared with
    static TWFE this remains consistent under heterogeneous, dynamic treatment effects
    (no negative-weight problem). The overall ATT averages cohort-specific post-period
    effects with cohort-size weights; event-study effects average ATT(g, g + k) over
    cohorts at each relative period ``k``. Standard errors for cells are analytic
    two-sample; overall and event-study SEs come from a cluster bootstrap over units.
    """

    def __init__(self, alpha: float = 0.05, n_boot: int = 100, seed: int = 0, min_units: int = 3):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if n_boot < 10:
            raise ValueError("n_boot must be >= 10")
        if min_units < 2:
            raise ValueError("min_units must be >= 2")
        self.alpha = float(alpha)
        self.n_boot = int(n_boot)
        self.seed = int(seed)
        self.min_units = int(min_units)

    # ------------------------------------------------------------------
    def _prepare(self, y, unit, time, first_treat):
        y = np.asarray(y, dtype=float).reshape(-1)
        unit = np.asarray(unit).reshape(-1)
        time = np.asarray(time, dtype=float).reshape(-1)
        n = y.size
        if not (unit.size == n and time.size == n):
            raise ValueError("y, unit and time must have the same length")
        if not (np.all(np.isfinite(y)) and np.all(np.isfinite(time))):
            raise ValueError("y and time must be finite")
        units, inv = np.unique(unit, return_inverse=True)
        times = np.unique(time)
        nu, nt = units.size, times.size
        if nu < 4 or nt < 3:
            raise ValueError("need at least 4 units and 3 periods")
        ft_in = np.asarray(first_treat, dtype=float).reshape(-1)
        if ft_in.size == n:
            # per-observation column: must be constant within each unit
            ft = np.empty(nu)
            for pos, val in enumerate(ft_in):
                ft[inv[pos]] = val
            # verify constancy
            check = ft[inv]
            if not np.allclose(check, ft_in, equal_nan=True):
                raise ValueError("first_treat must be constant within each unit")
        elif ft_in.size == nu:
            ft = ft_in.copy()
        else:
            raise ValueError("first_treat must have one entry per unit or one per observation")
        if np.any(np.isnan(ft)):
            raise ValueError("use np.inf (not NaN) for never-treated units")
        # balanced panel required for the simple difference estimator
        Y = np.full((nu, nt), np.nan)
        t_index = {float(t): j for j, t in enumerate(times)}
        Y[inv, [t_index[float(v)] for v in time]] = y
        if np.isnan(Y).any():
            raise ValueError("panel must be balanced: every unit observed in every period")
        # finite cohorts must be inside the observed periods and leave a pre-period
        finite = np.isfinite(ft)
        if np.any(finite & (ft <= times[0])):
            raise ValueError("treated cohorts need at least one pre-treatment period")
        return Y, ft, times, units

    def fit(self, y: Any, unit: Any, time: Any, first_treat: Any) -> "CallawaySantAnna":
        Y, ft, times, units = self._prepare(y, unit, time, first_treat)
        nu, nt = Y.shape
        cohorts = sorted({int(g) for g in ft[np.isfinite(ft)]})
        if not cohorts:
            raise ValueError("no treated cohort found in first_treat")
        # cells: (cohort g, post period index p)
        cells: List[Dict[str, Any]] = []
        for g in cohorts:
            pre_positions = [j for j, tv in enumerate(times) if tv < g]
            base = pre_positions[-1]
            treated = ft == g
            nt_g = int(treated.sum())
            if nt_g < self.min_units:
                raise ValueError(f"cohort {g} has only {nt_g} units (< min_units={self.min_units})")
            for p, tv in enumerate(times):
                if tv < g:
                    continue
                control = ft > tv  # not yet treated at time tv (includes never-treated)
                nc = int(control.sum())
                if nc < self.min_units:
                    continue
                dy_t = Y[treated, p] - Y[treated, base]
                dy_c = Y[control, p] - Y[control, base]
                att = float(dy_t.mean() - dy_c.mean())
                se = float(np.sqrt(dy_t.var(ddof=1) / dy_t.size + dy_c.var(ddof=1) / dy_c.size))
                cells.append({"g": int(g), "t": int(tv), "pos": p, "base": base, "rel": int(round(tv - g)),
                              "att": att, "se": se, "n_treated": nt_g, "n_control": nc})
        if not cells:
            raise ValueError("no valid (cohort, period) cells: need not-yet-treated controls after treatment")
        counts = {g: int((ft == g).sum()) for g in cohorts}
        total = float(sum(counts.values()))
        w = {g: counts[g] / total for g in cohorts}
        atts = np.array([c["att"] for c in cells])
        overall, event = _weighted_event(atts, cells, w)

        # cluster bootstrap over units
        meta = [(c["g"], c["t"], c["pos"], c["base"]) for c in cells]
        rng = np.random.default_rng(self.seed)
        boots_overall: List[float] = []
        boots_event: Dict[int, List[float]] = {}
        for _ in range(self.n_boot):
            idx = rng.integers(0, nu, size=nu)
            Yb = Y[idx]
            ftb = ft[idx]
            att_b = []
            ok = True
            for (g, tv, p, base) in meta:
                tr = ftb == g
                co = ftb > tv
                if tr.sum() < 2 or co.sum() < 2:
                    ok = False
                    break
                att_b.append(float((Yb[tr, p] - Yb[tr, base]).mean() - (Yb[co, p] - Yb[co, base]).mean()))
            if not ok:
                continue
            cb = {g: int((ftb == g).sum()) for g in cohorts}
            tb = float(sum(cb.values()))
            if tb <= 0 or any(cb[g] == 0 for g in cohorts):
                continue
            wb = {g: cb[g] / tb for g in cohorts}
            ob, ev = _weighted_event(np.array(att_b), cells, wb)
            boots_overall.append(ob)
            for rel, val in ev.items():
                boots_event.setdefault(rel, []).append(val)
        n_valid = len(boots_overall)
        if n_valid >= 2:
            se_overall = float(np.std(boots_overall, ddof=1))
        else:
            # fallback: conservative combination of cell SEs with weights
            se_overall = float(np.sqrt(sum((w[c["g"]] * c["se"]) ** 2 for c in cells)))
        z = float(stats.norm.ppf(1 - self.alpha / 2))
        event_rows = []
        for rel in sorted(event):
            draws = boots_event.get(rel, [])
            se_rel = float(np.std(draws, ddof=1)) if len(draws) >= 2 else float("nan")
            event_rows.append({"rel_time": int(rel), "att": float(event[rel]), "se": se_rel})
        estimated_groups = sorted({c["g"] for c in cells})
        self.result_ = StaggeredResult(
            groups=estimated_groups,
            att_gt=[
                {"group": float(c["g"]), "time": float(c["t"]), "rel": float(c["rel"]), "att": float(c["att"]),
                 "se": float(c["se"]), "n_treated": float(c["n_treated"]), "n_control": float(c["n_control"])}
                for c in cells
            ],
            overall_att=float(overall), overall_se=float(se_overall),
            overall_ci=(float(overall - z * se_overall), float(overall + z * se_overall)),
            event_study=event_rows, alpha=self.alpha, n_units=int(nu), n_boot=self.n_boot,
            n_boot_valid=int(n_valid), min_period=int(times.min()),
        )
        return self

    def estimate(self) -> StaggeredResult:
        if not hasattr(self, "result_"):
            raise RuntimeError("call fit() before estimate()")
        return self.result_

    def summary(self) -> str:
        return self.estimate().summary()
