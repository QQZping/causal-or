"""Refutation tests: try to break an estimate before trusting it.

Each test takes an *estimator factory* (a zero-argument callable returning a fresh
unfitted estimator with a ``fit(X, T, y)`` / ``estimate()`` interface) so that the
original estimate is re-computed under a perturbation of the data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

import numpy as np


@dataclass
class RefutationResult:
    name: str
    passed: bool
    estimate_original: float
    estimate_refuted: float
    p_value: float = float("nan")
    alpha: float = 0.05
    detail: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] {self.name}: original={self.estimate_original:.4f}, "
            f"refuted={self.estimate_refuted:.4f}, p={self.p_value:.4g}"
        )


def _fit(factory: Callable[[], Any], X, T, y) -> float:
    return float(factory().fit(X, T, y).estimate().estimate)


def _check_inputs(X, T, y):
    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if not (X.shape[0] == T.size == y.size):
        raise ValueError("X, T and y must align")
    return X, T, y


def refute_placebo_treatment(
    factory: Callable[[], Any],
    X: Any,
    T: Any,
    y: Any,
    n_perm: int = 20,
    seed: int = 0,
    alpha: float = 0.05,
) -> RefutationResult:
    """Permute treatment labels: the effect on the placebo treatment should be null.

    ``p_value = (1 + #{|perm estimate| >= |original|}) / (1 + n_perm)`` (two-sided
    permutation p-value). Passing requires ``p_value > alpha``.
    """
    X, T, y = _check_inputs(X, T, y)
    if n_perm < 1:
        raise ValueError("n_perm must be >= 1")
    orig = _fit(factory, X, T, y)
    rng = np.random.default_rng(seed)
    ests = [_fit(factory, X, rng.permutation(T), y) for _ in range(n_perm)]
    ests_arr = np.asarray(ests)
    p = float((1 + np.sum(np.abs(ests_arr) >= abs(orig))) / (1 + n_perm))
    return RefutationResult(
        name="placebo_treatment",
        passed=bool(p > alpha),
        estimate_original=orig,
        estimate_refuted=float(ests_arr.mean()),
        p_value=p,
        alpha=alpha,
        detail={"perm_sd": float(ests_arr.std(ddof=1)) if n_perm > 1 else 0.0, "n_perm": n_perm},
    )


def refute_placebo_outcome(
    factory: Callable[[], Any],
    X: Any,
    T: Any,
    y: Any,
    n_perm: int = 20,
    seed: int = 0,
    alpha: float = 0.05,
) -> RefutationResult:
    """Permute the outcome: treatment should have no effect on a shuffled outcome."""
    X, T, y = _check_inputs(X, T, y)
    if n_perm < 1:
        raise ValueError("n_perm must be >= 1")
    orig = _fit(factory, X, T, y)
    rng = np.random.default_rng(seed)
    ests = [_fit(factory, X, T, rng.permutation(y)) for _ in range(n_perm)]
    ests_arr = np.asarray(ests)
    p = float((1 + np.sum(np.abs(ests_arr) >= abs(orig))) / (1 + n_perm))
    return RefutationResult(
        name="placebo_outcome",
        passed=bool(p > alpha),
        estimate_original=orig,
        estimate_refuted=float(ests_arr.mean()),
        p_value=p,
        alpha=alpha,
        detail={"perm_sd": float(ests_arr.std(ddof=1)) if n_perm > 1 else 0.0, "n_perm": n_perm},
    )


def refute_random_confounder(
    factory: Callable[[], Any],
    X: Any,
    T: Any,
    y: Any,
    n_sim: int = 10,
    seed: int = 0,
    tolerance: float = 0.35,
    pass_fraction: float = 0.8,
) -> RefutationResult:
    """Add an irrelevant random covariate: a robust estimate should barely move.

    Each simulation appends an independent standard-normal column to ``X`` and refits.
    Passing requires the mean absolute relative change to stay under ``tolerance`` and
    at least ``pass_fraction`` of the draws to do so.
    """
    X, T, y = _check_inputs(X, T, y)
    if n_sim < 1:
        raise ValueError("n_sim must be >= 1")
    orig = _fit(factory, X, T, y)
    rng = np.random.default_rng(seed)
    draws = []
    rel = []
    for _ in range(n_sim):
        z = rng.normal(size=(X.shape[0], 1))
        Xa = np.column_stack([X, z])
        est = _fit(factory, Xa, T, y)
        draws.append(est)
        scale = max(abs(orig), 1e-9)
        rel.append(abs(est - orig) / scale)
    rel_arr = np.asarray(rel)
    mean_rel = float(rel_arr.mean())
    frac_ok = float(np.mean(rel_arr <= tolerance))
    passed = bool(mean_rel <= tolerance and frac_ok >= pass_fraction)
    return RefutationResult(
        name="random_confounder",
        passed=passed,
        estimate_original=orig,
        estimate_refuted=float(np.mean(draws)),
        alpha=tolerance,
        detail={"mean_rel_change": mean_rel, "max_rel_change": float(rel_arr.max()),
                "fraction_within_tolerance": frac_ok, "n_sim": n_sim},
    )


def refute_subset(
    factory: Callable[[], Any],
    X: Any,
    T: Any,
    y: Any,
    fraction: float = 0.8,
    n_rep: int = 10,
    seed: int = 0,
    tolerance: float = 0.35,
    pass_fraction: float = 0.8,
) -> RefutationResult:
    """Re-estimate on random subsets: sign and magnitude should be stable."""
    X, T, y = _check_inputs(X, T, y)
    if not (0.2 <= fraction < 1.0):
        raise ValueError("fraction must lie in [0.2, 1)")
    if n_rep < 1:
        raise ValueError("n_rep must be >= 1")
    orig = _fit(factory, X, T, y)
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    m = int(round(fraction * n))
    ests = []
    for _ in range(n_rep):
        idx = rng.choice(n, size=m, replace=False)
        ests.append(_fit(factory, X[idx], T[idx], y[idx]))
    ests_arr = np.asarray(ests)
    same_sign = np.sign(ests_arr) == np.sign(orig)
    scale = max(abs(orig), 1e-9)
    within = np.abs(ests_arr - orig) / scale <= tolerance
    frac_ok = float(np.mean(same_sign & within))
    passed = bool(np.all(same_sign) and frac_ok >= pass_fraction)
    return RefutationResult(
        name="subset_stability",
        passed=passed,
        estimate_original=orig,
        estimate_refuted=float(ests_arr.mean()),
        alpha=tolerance,
        detail={"min": float(ests_arr.min()), "max": float(ests_arr.max()),
                "fraction_within_tolerance": frac_ok, "n_rep": n_rep, "fraction": float(fraction)},
    )


def run_refutations(
    factory: Callable[[], Any],
    X: Any,
    T: Any,
    y: Any,
    n_perm: int = 20,
    n_rep: int = 8,
    seed: int = 0,
    alpha: float = 0.05,
    tolerance: float = 0.35,
) -> List[RefutationResult]:
    """Run the full refutation battery and return results in a stable order."""
    return [
        refute_placebo_treatment(factory, X, T, y, n_perm=n_perm, seed=seed, alpha=alpha),
        refute_placebo_outcome(factory, X, T, y, n_perm=n_perm, seed=seed + 1, alpha=alpha),
        refute_random_confounder(factory, X, T, y, n_sim=n_rep, seed=seed + 2, tolerance=tolerance),
        refute_subset(factory, X, T, y, fraction=0.8, n_rep=n_rep, seed=seed + 3, tolerance=tolerance),
    ]


def summarize_refutations(results: List[RefutationResult]) -> str:
    """Human-readable report of a refutation battery."""
    lines = ["Refutation report"]
    for r in results:
        lines.append("  " + r.summary())
    n_pass = sum(1 for r in results if r.passed)
    lines.append(f"  {n_pass}/{len(results)} checks passed")
    return "\n".join(lines)
