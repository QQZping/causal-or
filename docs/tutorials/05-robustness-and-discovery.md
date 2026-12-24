# Tutorial 5 — Robustness: balance, sensitivity, refutation and discovery

Any estimate from observational data rests on untestable assumptions. This tutorial shows
the diagnostic toolkit that makes those assumptions visible.

## 1. Covariate balance after weighting

```python
from causal_or.datasets import load
from causal_or.causal import IPWEstimator, smd_table, weighted_smd_table

ds = load("factory_energy", n=4000, seed=0)
X, T, y = ds.as_arrays()
names = ds.covariates

raw = smd_table(X, T, names=names)
ipw = IPWEstimator(trim=0.01).fit(X, T, y)
w = (T * ipw.weights_treated_ + (1 - T) * ipw.weights_control_)
adj = weighted_smd_table(X, T, w, names=names)

for a, b in zip(raw, adj):
    print(f"{a['covariate']:14s} raw SMD {a['smd']:+.3f} -> weighted {b['smd']:+.3f}")
```

The confounders (`load`, `machine_age`) are imbalanced before weighting and within ±0.1
after. `overlap_histogram(ipw.propensity_, T)` gives the data for an overlap plot (see
the `.ipynb`-free recipe in the function docstring).

## 2. Sensitivity to unmeasured confounding

Even after balancing observed covariates, an unmeasured confounder could explain the
effect. Two complementary tools:

```python
from causal_or.causal import e_value_standardized, e_value_rr, rosenbaum_bounds
import numpy as np

# E-value on the standardised difference scale (uses RR ~ exp(0.91 d))
est = ipw.estimate()
print("E-value point:", e_value_standardized(est.estimate / np.std(y), se=est.se / np.std(y)))

# E-value on the risk-ratio scale directly
print("E-value RR=2:", e_value_rr(2.0))          # 2 + sqrt(2) = 3.414

# Rosenbaum-style bound for matched pairs (sign test)
rng = np.random.default_rng(0)
pair_diffs = rng.normal(1.2, 1.0, 50)
res = rosenbaum_bounds(pair_diffs, gammas=[1.0, 1.2, 1.5, 2.0, 2.5])
print(res.summary())
```

Interpretation: an E-value of `E` means an unmeasured confounder would need associations
of at least strength `E` with both treatment and outcome (on the risk-ratio scale, beyond
the measured covariates) to explain away the effect. `gamma_critical` is the largest
hidden-bias odds ratio under which the matched-pair sign test remains significant.

`minimum_detectable_bias(effect, se)` gives the smallest additive bias that would push
the estimate to the edge of significance.

## 3. Refutation battery in depth

```python
from causal_or.causal import (
    AIPWEstimator, refute_placebo_treatment, refute_placebo_outcome,
    refute_random_confounder, refute_subset, summarize_refutations,
)

factory = lambda: AIPWEstimator(estimand="ATE")
res = [
    refute_placebo_treatment(factory, X, T, y, n_perm=20, seed=0),
    refute_placebo_outcome(factory, X, T, y, n_perm=20, seed=1),
    refute_random_confounder(factory, X, T, y, n_sim=10, seed=2, tolerance=0.35),
    refute_subset(factory, X, T, y, fraction=0.8, n_rep=10, seed=3, tolerance=0.35),
]
print(summarize_refutations(res))
```

What each test means:

| Test | Null hypothesis it probes | A failure suggests |
| --- | --- | --- |
| `placebo_treatment` | permuted treatment has no effect | leakage, overfitting of the estimator, Type I error |
| `placebo_outcome` | shuffled outcome is unrelated to treatment | spurious association, coding bug |
| `random_confounder` | irrelevant covariate does not move the estimate | unstable / high-variance estimator |
| `subset_stability` | random 80% subsets agree | estimate driven by a few influential points |

Try the battery on `naive_difference` by wrapping it in a small class — the placebo tests
will fail, because the naive estimator confuses confounding with effect.

## 4. Causal structure discovery

When you do not know which covariates to adjust for, the PC algorithm proposes a graph
from observational data (linear-Gaussian, no hidden confounders).

```python
import numpy as np
from causal_or.causal import pc_algorithm, structural_hamming_distance, partial_correlation

rng = np.random.default_rng(0)
n = 5000
x0 = rng.normal(size=n)
x1 = 0.8 * x0 + rng.normal(size=n)
x2 = 0.6 * x0 + rng.normal(size=n)
x3 = 0.7 * x1 + 0.5 * x2 + rng.normal(size=n)
x4 = 0.9 * x3 + rng.normal(size=n)
data = np.column_stack([x0, x1, x2, x3, x4])

g = pc_algorithm(data, alpha=0.01, max_cond_size=2, columns=["x0", "x1", "x2", "x3", "x4"])
print(g.summary())
truth = [("x0", "x1"), ("x0", "x2"), ("x1", "x3"), ("x2", "x3"), ("x3", "x4")]
print(structural_hamming_distance(truth, g))
```

Output: the skeleton is recovered exactly; the collider `x1 → x3 ← x2` is oriented from
the v-structure, and Meek's R1 rule orients `x3 → x4`. The remaining edges `x0—x1`,
`x0—x2` are not orientable from observational data (Markov equivalence), so the SHD is 2
(not 0).

Use the discovered graph to choose adjustment sets, then confirm with domain knowledge:
discovery is a hypothesis generator, not an oracle.

## Checklist

1. Report balance before and after weighting (`smd_table`, `weighted_smd_table`).
2. Report an E-value or Rosenbaum bound next to every main estimate.
3. Run the refutation battery for the headline result.
4. If the covariate set is uncertain, run PC discovery and check whether the adjustment
   set separates treatment from outcome.
