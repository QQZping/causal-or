# Tutorial 1 — Causal estimation on confounded plant data

This tutorial walks through the core estimation loop: load a dataset with known truth,
estimate the ATE with several estimators, diagnose balance and overlap, and check how the
estimate survives refutation tests.

## Setup

```bash
pip install -e ".[viz]"
python -c "import causal_or; print(causal_or.__version__)"
```

## 1. The data generating process

`factory_energy` simulates a production line where a high set-point is assigned more often
when the load is high (and load also drives energy use), with a heterogeneous effect:

```
e(x)   = sigmoid(0.8·load - 0.5·age + 0.4·shift)
τ(x)   = 3.0 + 1.2·load - 0.8·age + 1.5·shift
y      = 55 + 4·load + 1.5·temp + 0.8·age - 2·speed + 2.5·shift + τ(x)·T + N(0, 1.5²)
```

```python
from causal_or.datasets import load

ds = load("factory_energy", n=3000, seed=0)
X, T, y = ds.as_arrays()
print(ds.truth["ate"], ds.truth["naive_diff"])
```

The naive difference in means is around **+6.2** while the true ATE is around **3.0**:
confounding alone would mislead a dashboard that compares averages.

## 2. Estimators

Every estimator implements `fit(X, T, y)` and `estimate() -> CausalEstimate`.

```python
from causal_or.causal import (
    IPWEstimator, AIPWEstimator, RegressionAdjustment,
    TLearner, XLearner, DoubleMLPLR, naive_difference,
)

estimators = {
    "naive": None,
    "ra": RegressionAdjustment(),
    "ipw": IPWEstimator(estimand="ATE"),
    "aipw": AIPWEstimator(estimand="ATE"),
    "aipw_crossfit": AIPWEstimator(estimand="ATE", n_folds=5),
    "t_learner": TLearner(),
    "x_learner": XLearner(),
    "dml": DoubleMLPLR(n_folds=5),
}
for name, est in estimators.items():
    res = naive_difference(T, y) if est is None else est.fit(X, T, y).estimate()
    ci = res.ci
    print(f"{name:14s} {res.estimate:7.3f}  CI [{ci[0]:6.3f}, {ci[1]:6.3f}]  truth={ds.truth['ate']:.3f}")
```

Expected pattern: `naive` far off, `ipw` unbiased but with the widest interval,
`aipw_crossfit`, `t_learner`, `x_learner` tightest, `dml` close behind.

## 3. Diagnostics: balance and overlap

```python
from causal_or.causal import smd_table, balance_summary, overlap_summary

for row in smd_table(X, T, names=ds.covariates):
    print(f"{row['covariate']:14s} SMD={row['smd']:+.3f} balanced={row['balanced']}")
print(balance_summary(X, T))
ipw = IPWEstimator(trim=0.01).fit(X, T, y)
print(ipw.estimate().detail["auc"], ipw.estimate().detail["share_0.1_0.9"])
```

`load` clearly fails balance (`|SMD| > 0.5`). After weighting with IPW the weighted SMD
drops below 0.1 — see `weighted_smd_table` and Tutorial 5.

## 4. Heterogeneous effects and uplift

```python
xl = XLearner().fit(X, T, y)
cate = xl.predict_cate(X)
import numpy as np
print("corr with truth:", np.corrcoef(cate, ds.truth["cate"])[0, 1])
```

The estimated CATE correlates strongly with the true `τ(x)`. This array is the input to
the prescriptive layer (Tutorial 4).

## 5. Refutations

```python
from causal_or.causal import run_refutations, summarize_refutations

factory = lambda: AIPWEstimator(estimand="ATE")
results = run_refutations(factory, X, T, y, n_perm=20, n_rep=8, seed=0)
print(summarize_refutations(results))
```

All four checks should pass: the effect vanishes when treatment or outcome is permuted,
is stable to an irrelevant covariate, and is stable across random 80% subsets.

## 6. Uncertainty and multiple methods

`CausalEstimate` carries `se`, `ci`, `p_value`, `significant` and a `detail` dict with
estimator-specific diagnostics. Compare the interval widths: IPW is the least efficient
because it only uses the propensity model; AIPW and the T-learner use the outcome model
and are much tighter when that model is roughly right.

## What to read next

- [Tutorial 2](02-quasi-experiments.md) for DiD, IV, RDD and synthetic control.
- `causal_or/causal/*.py` docstrings and `docs/math/causal-inference.md` for the formulas.
