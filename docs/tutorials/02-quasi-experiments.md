# Tutorial 2 — Quasi-experimental designs on industrial data

When randomisation is unavailable but the intervention has a policy design (rollout date,
eligibility threshold, cost-shock instrument, single treated site), the quasi-experimental
estimators exploit that design. Each section uses a dedicated dataset with known truth.

## 1. Difference-in-differences: line upgrade rollout

```python
from causal_or.datasets import load
from causal_or.causal import DiD2x2, TwoWayFixedEffects, event_study

ds = load("line_yield_did", n_units=60, n_periods=10, first_treat=5, effect=2.4, seed=0)
f = ds.frame
did = TwoWayFixedEffects().fit(f["yield"], f["unit"], f["period"], f["did"]).estimate()
print(did.summary())
```

The TWFE estimate should be close to 2.4 with unit-clustered standard errors.

**Canonical 2x2.** If you only have two periods, use `DiD2x2().fit(y, T, post)`; the
interaction coefficient equals the difference of the four cell means and its HC1 standard
error is reported.

**Event study and pre-trends.** Build one `first_treat` entry per unit (period index when
the unit is first treated; `np.inf` for never-treated units):

```python
import numpy as np
units = np.sort(f["unit"].unique())
first = np.where(units < 30, 5.0, np.inf)
res = event_study(f["yield"], f["unit"], f["period"], first, ref=-1)
print(res.summary())
print("pre-trends OK:", res.pre_trend_ok())
```

`res.coef` for `k >= 0` shows the dynamic effect; `res.pre_joint_p` is the Wald test that
all pre-period coefficients are zero. Try a DGP with a pre-trend violation (see
`tests/test_did.py`) to see it fail.

## 2. Instrumental variables: endogenous price

`pricing_iv` simulates a price set partially in response to demand shocks (unobserved
confounder `u`), with a cost shock `z` as instrument:

```python
from causal_or.datasets import load
from causal_or.causal import IV2SLS

ds = load("pricing_iv", n=5000, seed=0)
f = ds.frame
X = f[["season", "income"]].to_numpy()
est = IV2SLS().fit(X, f["price"].to_numpy(), f["demand"].to_numpy(), f["cost_shock"].to_numpy()).estimate()
print(est.summary())
print("F =", est.detail["first_stage_F"], "weak:", est.detail["weak_instrument"])
```

The true slope is −1.8; OLS lands near −1.5 while 2SLS recovers ≈ −1.8 with a first-stage
F well above 10. If the instrument is weak (F < 10), the estimate becomes unreliable, which
is exactly why the diagnostic is reported.

## 3. Regression discontinuity: energy-audit threshold

Plants with an efficiency score above 65 are audited; the jump in `savings_pct` at 65 is
the causal effect.

```python
from causal_or.datasets import load
from causal_or.causal import LocalLinearRDD, density_balance_test

ds = load("threshold_rdd", n=4000, seed=0)
f = ds.frame
x, y = f["efficiency_score"].to_numpy(), f["savings_pct"].to_numpy()

rd = LocalLinearRDD(cutoff=65.0, bandwidth=8.0).fit(x, y)
r = rd.estimate()
print(r.summary())
print("density check:", density_balance_test(x, cutoff=65.0, bandwidth=5.0))
```

Notes:

- `bandwidth=None` picks a bandwidth by leave-one-out cross-validation.
- The density test is a heuristic symmetry check; a strongly positive `z` would suggest
  plants bunching just above the threshold (manipulation).
- Local linear estimation removes the bias from the curvature of the score-outcome
  relationship; a Nadaraya–Watson (constant) fit would be biased.

## 4. Synthetic control: one region, many donors

```python
from causal_or.datasets import load, sc_panel_matrix
from causal_or.causal import SyntheticControl

ds = load("synthetic_control_panel", n_donors=20, n_pre=15, n_post=8, effect=3.0, seed=0)
Y, donors = sc_panel_matrix(ds)          # periods x (1 + n_donors), treated in column 0
res = SyntheticControl(n_pre=15, placebo=True).fit(Y, donor_names=donors).estimate()
print(res.summary())
print("weights on the two true donors:", res.weights[:2].round(3), "placebo p:", res.placebo_p)
```

The treated unit is `0.55·donor0 + 0.45·donor1 + 3.0` after the intervention. The simplex
weights concentrate on those donors, the post/pre RMSPE ratio is large, and the placebo
p-value is small. With `effect=0` the ratio stays near 1 and the p-value is large.

## Summary table

| Design | Dataset | Estimate | Check |
| --- | --- | --- | --- |
| 2x2 / TWFE / event study | `line_yield_did` | ≈ 2.4 | pre-trends Wald p > α |
| IV / 2SLS | `pricing_iv` | ≈ −1.8 | first-stage F > 10 |
| Sharp RD | `threshold_rdd` | ≈ 4.0 | density balance |
| Synthetic control | `synthetic_control_panel` | ≈ 3.0 | placebo p small |
