"""Design and analysis of experiments: factorial, fractional factorial and response surface."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from ..causal.outcome import ols_fit


@dataclass
class Design:
    name: str
    factors: List[str]
    matrix: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.name}: {self.matrix.shape[0]} runs, {len(self.factors)} factors {self.factors}, "
            f"meta={ {k: v for k, v in self.meta.items() if isinstance(v, (int, float, str))} }"
        )

    def as_dataframe(self):
        import pandas as pd

        return pd.DataFrame(self.matrix, columns=self.factors)


@dataclass
class DOEResult:
    names: List[str]
    coef: np.ndarray
    se: np.ndarray
    t_value: np.ndarray
    p_value: np.ndarray
    effects: Optional[np.ndarray]
    r2: float
    n: int
    df_resid: int
    method: str
    alpha: float = 0.05

    def active_terms(self, alpha: Optional[float] = None) -> List[str]:
        level = self.alpha if alpha is None else alpha
        return [name for name, p in zip(self.names, self.p_value) if name != "intercept" and p < level]

    def summary(self) -> str:
        lines = [f"{self.method} OLS (n={self.n}, df_resid={self.df_resid}, R2={self.r2:.4f})"]
        for i, name in enumerate(self.names):
            eff = f"  effect={self.effects[i]: .4f}" if self.effects is not None and not np.isnan(self.effects[i]) else ""
            lines.append(f"  {name:>10s}: {self.coef[i]: .4f} (SE {self.se[i]:.4f}, t {self.t_value[i]: .2f}, "
                         f"p {self.p_value[i]:.4g}){eff}")
        return "\n".join(lines)


def _names_from(factors: Any, prefix: str = "x") -> List[str]:
    if isinstance(factors, (int, np.integer)):
        if factors < 1:
            raise ValueError("number of factors must be >= 1")
        return [f"{prefix}{i + 1}" for i in range(int(factors))]
    names = [str(f) for f in factors]
    if not names or len(set(names)) != len(names):
        raise ValueError("factor names must be non-empty and unique")
    return names


def full_factorial(factors: Any, randomize: bool = False, seed: int = 0) -> Design:
    """Full two-level factorial design with coded levels in ``{-1, +1}``."""
    names = _names_from(factors)
    k = len(names)
    if k > 12:
        raise ValueError("full factorial restricted to at most 12 factors")
    rows = list(itertools.product([-1.0, 1.0], repeat=k))
    M = np.array(rows, dtype=float)
    order = np.arange(M.shape[0])
    if randomize:
        order = np.random.default_rng(seed).permutation(M.shape[0])
        M = M[order]
    return Design("full_factorial", names, M, {"k": k, "n_runs": int(M.shape[0]), "randomized": bool(randomize)})


def _mask_to_word(mask: int, factors: Sequence[str]) -> str:
    return "".join(factors[i] for i in range(len(factors)) if mask >> i & 1)


def _subgroup_words(generators: Sequence[str], factors: Sequence[str]) -> List[Tuple[int, int]]:
    """All non-identity words in the defining contrast subgroup as ``(mask, length)``."""
    idx = {f: i for i, f in enumerate(factors)}
    base_masks = []
    for w in generators:
        m = 0
        for ch in w:
            if ch not in idx:
                raise ValueError(f"unknown factor '{ch}' in defining word '{w}'")
            m ^= 1 << idx[ch]
        base_masks.append(m)
    subgroup = {}
    g = len(base_masks)
    for combo in range(1, 1 << g):
        m = 0
        for j in range(g):
            if combo >> j & 1:
                m ^= base_masks[j]
        if m != 0:
            subgroup.setdefault(m, bin(m).count("1"))
    return sorted(subgroup.items(), key=lambda kv: (kv[1], kv[0]))


def fractional_factorial(
    base_factors: Any,
    defining_words: Sequence[str],
    randomize: bool = False,
    seed: int = 0,
) -> Design:
    """Two-level fractional factorial ``2^(k-p)`` from generator words.

    ``base_factors`` are the fully crossed factors (names or count). Each defining word
    like ``"ABCDE"`` introduces exactly one new factor ``E = A B C D`` and contributes the
    defining relation ``I = ABCDE``. Spelling ``E = A B C D`` as ``"ABCDE"`` is standard
    notation; the word must contain exactly one letter not yet defined and every other
    letter must already exist. Resolution is the length of the shortest word in the
    defining contrast subgroup.
    """
    names = _names_from(base_factors)
    if any(len(f) != 1 or not f.isupper() or not f.isalpha() for f in names):
        raise ValueError("fractional factorial factor names must be single uppercase letters")
    words = [str(w).strip().upper() for w in defining_words]
    if not words:
        raise ValueError("need at least one defining word")
    known = list(names)
    for w in words:
        if len(w) < 2 or len(set(w)) != len(w) or not w.isalpha():
            raise ValueError(f"invalid defining word '{w}'")
        new = [ch for ch in w if ch not in known]
        if len(new) != 1:
            raise ValueError(f"defining word '{w}' must introduce exactly one new factor")
        if any((ch not in known and ch != new[0]) for ch in w):
            raise ValueError(f"word '{w}' refers to undefined factors")
        known.append(new[0])
    all_factors = known
    k_total = len(all_factors)
    if k_total > 12:
        raise ValueError("too many factors for a full base")
    base = full_factorial(names).matrix
    columns = {name: base[:, j] for j, name in enumerate(names)}
    matrix_cols = [columns[name] for name in names]
    for w in words:
        new = [ch for ch in w if ch not in columns]
        new_letter = new[0]
        prod = np.ones(base.shape[0])
        for ch in w:
            if ch == new_letter:
                continue
            prod = prod * columns[ch]
        columns[new_letter] = prod
        matrix_cols.append(prod)
    M = np.column_stack(matrix_cols)
    order = np.arange(M.shape[0])
    if randomize:
        order = np.random.default_rng(seed).permutation(M.shape[0])
        M = M[order]
    subgroup = _subgroup_words(words, all_factors)
    resolution = min(length for _, length in subgroup) if subgroup else k_total
    return Design(
        "fractional_factorial",
        all_factors,
        M,
        {
            "k": k_total,
            "p": len(words),
            "n_runs": int(M.shape[0]),
            "defining_relation": ["I = " + w for w in words],
            "generators": list(words),
            "resolution": int(resolution),
            "randomized": bool(randomize),
        },
    )


def alias_structure(design: Design) -> Dict[str, List[str]]:
    """Aliases of the main effects implied by the defining contrast subgroup.

    For each factor, the alias of its main effect is the product of that factor with
    every defining word that contains it. The returned lists do not include the main
    effect itself.
    """
    factors = design.factors
    generators = design.meta.get("generators", [])
    if not generators:
        return {f: [] for f in factors}
    idx = {f: i for i, f in enumerate(factors)}
    subgroup = _subgroup_words(generators, factors)
    out: Dict[str, List[str]] = {}
    for f in factors:
        i = idx[f]
        aliases = []
        for mask, _ in subgroup:
            if mask >> i & 1:
                word = _mask_to_word(mask ^ (1 << i), factors)
                if word:
                    aliases.append(word)
        out[f] = sorted(aliases)
    return out


def central_composite_design(
    k: int,
    alpha: Any = "rotatable",
    n_center: int = 4,
    randomize: bool = False,
    seed: int = 0,
) -> Design:
    """Central composite design (CCD) in coded units for ``k`` factors.

    Parts: ``2^k`` factorial points at ``+-1``, ``2k`` axial (star) points at
    ``+-alpha`` on each axis, and ``n_center`` centre points. ``alpha="rotatable"`` gives
    ``(2^k)^(1/4)``; ``alpha="face"`` gives ``alpha = 1`` (face-centred CCD); a positive
    number is used directly.
    """
    k = int(k)
    if k < 2 or k > 8:
        raise ValueError("CCD expects between 2 and 8 factors")
    if n_center < 1:
        raise ValueError("need at least one centre point")
    if isinstance(alpha, str):
        if alpha == "rotatable":
            a = float((2 ** k) ** 0.25)
        elif alpha == "face":
            a = 1.0
        else:
            raise ValueError("alpha must be 'rotatable', 'face' or a positive number")
    else:
        a = float(alpha)
        if a <= 0:
            raise ValueError("alpha must be positive")
    names = [f"x{i + 1}" for i in range(k)]
    fact = full_factorial(names).matrix
    axial = np.zeros((2 * k, k))
    for i in range(k):
        axial[2 * i, i] = a
        axial[2 * i + 1, i] = -a
    center = np.zeros((n_center, k))
    M = np.vstack([fact, axial, center])
    parts = ["factorial"] * fact.shape[0] + ["axial"] * axial.shape[0] + ["center"] * center.shape[0]
    order = np.arange(M.shape[0])
    if randomize:
        perm = np.random.default_rng(seed).permutation(M.shape[0])
        M = M[perm]
        parts = [parts[j] for j in perm]
    return Design(
        "central_composite",
        names,
        M,
        {"k": k, "alpha": a, "n_factorial": fact.shape[0], "n_axial": axial.shape[0],
         "n_center": n_center, "n_runs": int(M.shape[0]), "parts": parts},
    )


def _fit_terms(D: np.ndarray, names: List[str], y: np.ndarray, alpha: float, method: str,
               effects: Optional[np.ndarray]) -> DOEResult:
    fit = ols_fit(D, y, robust=False, add_const=False)
    df_resid = fit.n - fit.k
    if df_resid < 1:
        raise ValueError("not enough runs for the model degrees of freedom")
    tvals = fit.coef / fit.se
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df_resid)
    return DOEResult(names=names, coef=fit.coef, se=fit.se, t_value=tvals, p_value=pvals,
                     effects=effects, r2=fit.r2, n=fit.n, df_resid=df_resid, method=method, alpha=alpha)


def analyze_factorial(design: Design, y: Any, interactions: bool = True, alpha: float = 0.05) -> DOEResult:
    """OLS analysis of a two-level factorial: main effects, two-factor interactions, effects."""
    M = np.asarray(design.matrix, dtype=float)
    yv = np.asarray(y, dtype=float).reshape(-1)
    if yv.size != M.shape[0]:
        raise ValueError("response length must equal the number of runs")
    if np.any(~np.isfinite(yv)):
        raise ValueError("response must be finite")
    k = M.shape[1]
    cols = [np.ones(M.shape[0])]
    names = ["intercept"]
    for j, f in enumerate(design.factors):
        cols.append(M[:, j])
        names.append(f)
    if interactions:
        for a in range(k):
            for b in range(a + 1, k):
                cols.append(M[:, a] * M[:, b])
                names.append(f"{design.factors[a]}*{design.factors[b]}")
    D = np.column_stack(cols)
    res = _fit_terms(D, names, yv, alpha, "two-level factorial", None)
    effects = np.full(len(names), np.nan)
    effects[1:] = 2.0 * res.coef[1:]  # coded -1 -> +1 change
    res.effects = effects
    return res


def response_surface(design: Design, y: Any, alpha: float = 0.05) -> DOEResult:
    """Full quadratic response-surface model: intercept, linear, two-way, squared terms."""
    M = np.asarray(design.matrix, dtype=float)
    yv = np.asarray(y, dtype=float).reshape(-1)
    if yv.size != M.shape[0]:
        raise ValueError("response length must equal the number of runs")
    if np.any(~np.isfinite(yv)):
        raise ValueError("response must be finite")
    k = M.shape[1]
    cols = [np.ones(M.shape[0])]
    names = ["intercept"]
    for j, f in enumerate(design.factors):
        cols.append(M[:, j])
        names.append(f)
    for a in range(k):
        for b in range(a + 1, k):
            cols.append(M[:, a] * M[:, b])
            names.append(f"{design.factors[a]}*{design.factors[b]}")
    for j, f in enumerate(design.factors):
        cols.append(M[:, j] ** 2)
        names.append(f"^2:{f}")
    D = np.column_stack(cols)
    return _fit_terms(D, names, yv, alpha, "response surface", None)
