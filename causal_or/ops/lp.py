"""Linear programming: a two-phase simplex solver written from scratch.

The solver handles ``max c'x`` (or ``min``) subject to a mix of ``<=``, ``>=`` and ``=``
constraints with ``x >= 0``. Phase I finds a basic feasible solution with artificial
variables; phase II optimises the user objective. Dual prices (shadow prices) for the
inequality rows are extracted from the final tableau.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

_TOL = 1e-9


@dataclass
class LPResult:
    """Outcome of a linear programme.

    Attributes
    ----------
    status : {"optimal", "infeasible", "unbounded", "iteration_limit"}
    x : ndarray or None
        Optimal decision variables.
    objective : float or None
        Optimal objective value in the user's sense (max or min).
    duals : ndarray or None
        Shadow prices for the inequality rows in the order given (``A_ub`` then ``A_eq``;
        convention: ``dual_i = d(objective)/d(b_i)`` for maximisation problems, and the
        mixed-sign derivative for minimisation problems).
    iterations : int
        Number of simplex pivots performed (both phases).
    """

    status: str
    x: Optional[np.ndarray]
    objective: Optional[float]
    duals: Optional[np.ndarray]
    iterations: int
    message: str = ""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        obj = "None" if self.objective is None else f"{self.objective:.6g}"
        return f"LPResult(status='{self.status}', objective={obj}, iterations={self.iterations})"


class _Tableau:
    """Dense simplex tableau with a basis and a cost row derived on demand."""

    def __init__(self, T: np.ndarray, basis: List[int], c: np.ndarray):
        self.T = T
        self.basis = list(basis)
        self.c = c
        self.m = T.shape[0]
        self.N = T.shape[1] - 1
        self.iters = 0
        self.used_fallback = False

    def reduced_costs(self) -> np.ndarray:
        cB = self.c[self.basis]
        return self.c - cB @ self.T[:, : self.N]

    def pivot(self, row: int, col: int) -> None:
        piv = self.T[row, col]
        self.T[row] = self.T[row] / piv
        for i in range(self.m):
            if i != row and self.T[i, col] != 0.0:
                self.T[i] -= self.T[i, col] * self.T[row]
        self.basis[row] = col

    def objective(self) -> float:
        cB = self.c[self.basis]
        return float(cB @ self.T[:, -1])

    def run(self, bland: bool = False, tol: float = _TOL, max_iter: int = 500) -> str:
        """Run the primal simplex method; returns ``optimal``, ``unbounded`` or ``iteration_limit``.

        When ``bland`` is False (Dantzig's most-negative reduced-cost rule) the solver
        watches for long runs of degenerate pivots and switches to Bland's smallest-index
        rule automatically, which guarantees termination on cycling instances such as
        Beale's example.
        """
        it = 0
        use_bland = bland
        degenerate_streak = 0
        while it < max_iter:
            r = self.reduced_costs()
            neg = np.flatnonzero(r < -tol)
            if neg.size == 0:
                return "optimal"
            if use_bland:
                entering = int(neg[0])
            else:
                entering = int(neg[int(np.argmin(r[neg]))])
            col = self.T[:, entering]
            pos = np.flatnonzero(col > tol)
            if pos.size == 0:
                return "unbounded"
            ratios = self.T[pos, -1] / col[pos]
            best = float(np.min(ratios))
            candidates = pos[ratios <= best + tol]
            if use_bland:
                # among ties pick the row whose basic variable has the smallest index
                leaving_row = int(min(candidates, key=lambda i: self.basis[i]))
            else:
                leaving_row = int(candidates[0])
            step_len = float(self.T[leaving_row, -1])
            self.pivot(leaving_row, entering)
            it += 1
            self.iters += 1
            # stall detection: a pivot on a zero rhs is degenerate (objective unchanged)
            if step_len <= tol:
                degenerate_streak += 1
            else:
                degenerate_streak = 0
            if not use_bland and degenerate_streak >= 20:
                use_bland = True
                self.used_fallback = True
                degenerate_streak = 0
        return "iteration_limit"


@dataclass
class _Row:
    kind: str  # '<=' or '>=' or '='
    flipped: bool
    slack_col: Optional[int]
    art_col: Optional[int]
    rhs: float
    sigma: float = 0.0  # +1 slack column, -1 surplus column, 0 none


def _to_dense(A: Any, n: int) -> np.ndarray:
    if A is None:
        return np.zeros((0, n))
    arr = np.asarray(A, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != n:
        raise ValueError(f"constraint matrix has {arr.shape[1]} columns, expected {n}")
    return arr


def solve_lp(
    c: Sequence[float],
    A_ub: Any = None,
    b_ub: Any = None,
    A_eq: Any = None,
    b_eq: Any = None,
    maximize: bool = True,
    bland: bool = False,
    max_iter: int = 500,
    tol: float = _TOL,
) -> LPResult:
    """Solve a linear programme with the two-phase simplex method.

    Parameters
    ----------
    c : array_like
        Objective coefficients (length ``n``).
    A_ub, b_ub : array_like, optional
        Inequality constraints ``A_ub x <= b_ub``.
    A_eq, b_eq : array_like, optional
        Equality constraints ``A_eq x = b_eq``.
    maximize : bool
        Whether to maximise (default) or minimise ``c'x``.
    bland : bool
        Use Bland's smallest-index rule, which prevents cycling on degenerate LPs at the
        cost of more pivots on average.
    max_iter : int
        Pivot budget per phase. Exceeding it returns ``status="iteration_limit"``.
    """
    c = np.asarray(c, dtype=float).reshape(-1)
    n = c.size
    if n == 0:
        raise ValueError("objective vector is empty")
    A_ub_d = _to_dense(A_ub, n)
    A_eq_d = _to_dense(A_eq, n)
    m_ub, m_eq = A_ub_d.shape[0], A_eq_d.shape[0]
    if m_ub and b_ub is None:
        raise ValueError("A_ub given without b_ub")
    if m_eq and b_eq is None:
        raise ValueError("A_eq given without b_eq")
    b_ub_d = np.zeros(0) if b_ub is None else np.asarray(b_ub, dtype=float).reshape(-1)
    b_eq_d = np.zeros(0) if b_eq is None else np.asarray(b_eq, dtype=float).reshape(-1)
    if b_ub_d.size != m_ub or b_eq_d.size != m_eq:
        raise ValueError("constraint matrix / rhs length mismatch")
    if not (np.all(np.isfinite(A_ub_d)) and np.all(np.isfinite(A_eq_d)) and np.all(np.isfinite(c))):
        raise ValueError("LP data must be finite")

    # --- build standard form -------------------------------------------------
    # columns: [x (n) | one slack/surplus per inequality | artificials]
    n_ineq = m_ub + m_eq
    n_art_max = n_ineq
    N = n + n_ineq + n_art_max
    rows: List[_Row] = []
    M = np.zeros((n_ineq, N), dtype=float)
    rhs = np.zeros(n_ineq, dtype=float)
    basis: List[int] = []
    r = 0
    for i in range(m_ub):
        a, b = A_ub_d[i].copy(), float(b_ub_d[i])
        kind = "<="
        flipped = False
        if b < 0:
            a, b, flipped = -a, -b, True
            kind = ">="
        M[r, :n] = a
        rhs[r] = b
        # by convention a slack/surplus column is reserved for every inequality row
        col = n + i
        if kind == "<=":
            M[r, col] = 1.0
            basis.append(col)
            rows.append(_Row("<=", flipped, col, None, b, sigma=1.0))
        else:
            M[r, col] = -1.0
            art = n + n_ineq + r
            M[r, art] = 1.0
            basis.append(art)
            rows.append(_Row(">=", flipped, col, art, b, sigma=-1.0))
        r += 1
    for i in range(m_eq):
        a, b = A_eq_d[i].copy(), float(b_eq_d[i])
        if b < 0:
            a, b = -a, -b
        M[r, :n] = a
        art = n + n_ineq + r
        M[r, art] = 1.0
        rhs[r] = b
        basis.append(art)
        rows.append(_Row("=", False, None, art, b, sigma=0.0))
        r += 1

    if n_ineq == 0:
        # unconstrained: optimal if bounded in the requested sense
        if np.any((c > tol) if maximize else (c < -tol)):
            return LPResult("unbounded", None, None, None, 0, "objective unbounded without constraints")
        return LPResult("optimal", np.zeros(n), 0.0, np.zeros(0), 0, "")

    T = np.column_stack([M, rhs])
    total_iter = 0

    # --- phase I ---------------------------------------------------------------
    art_cols = [col.art_col for col in rows if col.art_col is not None]
    c1 = np.zeros(N, dtype=float)
    for col in art_cols:
        c1[col] = 1.0  # minimise sum of artificial variables
    tab = _Tableau(T.copy(), basis, c1)
    status = tab.run(bland=bland, tol=tol, max_iter=max_iter)
    if status == "iteration_limit":
        return LPResult("iteration_limit", None, None, None, tab.iters, "phase I pivot budget exhausted")
    total_iter += tab.iters
    obj1 = tab.objective()
    if obj1 > 1e-7:
        return LPResult("infeasible", None, None, None, total_iter, f"phase I residual {obj1:.3e}")

    # --- drive artificials out of the basis ------------------------------------
    drop_rows: List[int] = []
    art_set = set(art_cols)
    for i in range(tab.m):
        if tab.basis[i] in art_set:
            # find any non-artificial column with a non-zero entry in this row
            candidates = [
                j
                for j in range(N)
                if j not in art_set and j not in tab.basis and abs(tab.T[i, j]) > tol
            ]
            if candidates:
                j = candidates[0]
                tab.pivot(i, j)
                tab.iters += 1
            else:
                # redundant constraint: value equals the artificial variable which is 0
                if abs(tab.T[i, -1]) > 1e-7:
                    return LPResult("infeasible", None, None, None, total_iter, "inconsistent equality constraints")
                drop_rows.append(i)
    if drop_rows:
        keep = [i for i in range(tab.m) if i not in drop_rows]
        tab.T = tab.T[keep]
        tab.basis = [tab.basis[i] for i in keep]
        tab.m = tab.T.shape[0]

    # --- phase II ----------------------------------------------------------------
    keep_cols = [j for j in range(N) if j not in art_set]
    # map old columns -> new positions, and remap basis indices
    remap = {old: new for new, old in enumerate(keep_cols)}
    T2 = np.column_stack([tab.T[:, keep_cols], tab.T[:, -1]])
    basis2 = [remap[b] for b in tab.basis]
    c2 = np.zeros(len(keep_cols), dtype=float)
    for j in range(n):
        c2[j] = -c[j] if maximize else c[j]
    # map row metadata columns to new positions
    rows2: List[_Row] = []
    for row in rows:
        rows2.append(
            _Row(
                kind=row.kind,
                flipped=row.flipped,
                slack_col=None if row.slack_col is None else remap[row.slack_col],
                art_col=None,
                rhs=row.rhs,
                sigma=row.sigma,
            )
        )

    tab2 = _Tableau(T2, basis2, c2)
    status2 = tab2.run(bland=bland, tol=tol, max_iter=max_iter)
    total_iter += tab2.iters
    if status2 == "unbounded":
        return LPResult("unbounded", None, None, None, total_iter, "objective unbounded below/above")
    if status2 == "iteration_limit":
        return LPResult("iteration_limit", None, None, None, total_iter, "phase II pivot budget exhausted")

    sol = np.zeros(len(keep_cols), dtype=float)
    for i, b in enumerate(tab2.basis):
        sol[b] = tab2.T[i, -1]
    x = sol[:n]
    x = np.where(np.abs(x) < 1e-12, 0.0, x)
    objective = float(c @ x)
    # duals: y_k = c_B' B^{-1} e_k for the slack/surplus column of inequality row k
    cB = c2[tab2.basis]
    duals = np.zeros(m_ub + m_eq, dtype=float)
    sense_sign = -1.0 if maximize else 1.0
    for k in range(m_ub):
        row = rows2[k]
        if row.slack_col is None or row.sigma == 0.0:
            continue
        y_tab = float(cB @ tab2.T[:, row.slack_col])
        flip_sign = -1.0 if row.flipped else 1.0
        # b' = flip_sign * b, and column = sigma * B^{-1} e_k; c2 = -c under maximise
        duals[k] = sense_sign * flip_sign * row.sigma * y_tab
    # equality-row duals are not reported (they would require the artificial columns)
    return LPResult("optimal", x, objective, duals, total_iter, "")
