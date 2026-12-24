# Tutorial 4 — Closing the loop: from causal estimates to decisions

The prescriptive layer turns `τ̂_i` arrays and demand curves into actions: who gets a
maintenance visit, what price to charge, which projects to fund. This tutorial runs the
whole pipeline on simulated data.

## 1. Maintenance targeting under a budget

```python
import numpy as np
from causal_or.datasets import load
from causal_or.causal import XLearner, run_refutations, summarize_refutations
from causal_or.prescriptive import schedule_maintenance, compare_targeting_vs_blanket

ds = load("maintenance_uplift", n=5000, seed=0)
X, T, y = ds.as_arrays()
cate_true = ds.truth["cate"]

learner = XLearner().fit(X, T, y)
cate_hat = learner.predict_cate(X)
print("PEHE:", np.sqrt(np.mean((cate_hat - cate_true) ** 2)))
print("corr:", np.corrcoef(cate_hat, cate_true)[0, 1])
```

Now suppose each machine costs 3–12 hours of crew time to service, and we have 6 periods
with 60 hours per period (total 360):

```python
rng = np.random.default_rng(0)
cost = rng.integers(3, 13, size=len(T)).astype(float)
sched = schedule_maintenance(cate_hat, cost, n_periods=6, budget_per_period=60.0)
print(sched.summary())
for t, (items, spend) in enumerate(zip(sched.periods, sched.per_period_spend)):
    print(f"period {t}: {len(items):2d} machines, {spend:5.1f} hours")
```

Why is the benefit so much larger than a blanket policy with the same budget?

```python
cmp = compare_targeting_vs_blanket(cate_hat, cost, n_periods=6, budget_per_period=60.0,
                                   n_random_draws=200, seed=0)
print({k: round(v, 3) for k, v in cmp.items()})
```

The blanket policy funds machines in index order (no prioritisation) and spreads budget
thinly; the causal policy targets machines where the programme actually moves the
outcome. In the benchmark, targeting lifts benefit by roughly **3.6×** over random and
blanket allocation. Note the oracle (true CATE ranking) reaches almost the same benefit,
so the learner captures most of the available value.

A natural check before trusting the CATEs is the refutation battery on the learner:

```python
factory = lambda: XLearner()
print(summarize_refutations(run_refutations(factory, X, T, y, n_perm=10, n_rep=5, seed=0)))
```

## 2. Uplift metrics for a targeting model

```python
from causal_or.causal import UpliftModel

model = UpliftModel(learner="t").fit(X, T, y)
print(model.evaluate(X, T, y, k=0.1))   # auuc, qini_coefficient, uplift_at_0.1
```

`qini_coefficient > 0` means the ranking beats random selection; the oracle ranking
(using `cate_true`) gives the upper reference.

## 3. Causal pricing

`pricing_iv` has an endogenous price and a cost-shock instrument. Fitting demand by OLS
ignores endogeneity and gives a biased slope; IV with the instrument recovers the slope
and therefore the optimal price.

```python
from causal_or.datasets import load
from causal_or.prescriptive import LinearDemandModel

ds = load("pricing_iv", n=6000, seed=0)
f = ds.frame
controls = f[["season", "income"]].to_numpy()

ols = LinearDemandModel().fit(f["price"], f["demand"], controls=controls)
iv = LinearDemandModel().fit(f["price"], f["demand"], controls=controls, instrument=f["cost_shock"])

print("true slope:", ds.truth["price_coef"], "true optimal price:", round(ds.truth["optimal_price"], 2))
for name, m in [("OLS", ols), ("IV", iv)]:
    r = m.optimal_price(marginal_cost=10.0)
    print(f"{name}: slope={m.estimate().slope:.3f}  p*={r.price:.2f} +- {1.96 * r.se_price:.2f}  "
          f"q*={r.quantity:.1f}  profit={r.profit:.1f}")
```

Expected: IV lands at 38.3 (profit ratio ≈ 1.000), OLS at ≈ 42.8 (profit ratio ≈ 0.975).
The delta-method confidence interval for `p*` comes from the 2×2 covariance of
`(intercept, slope)`.

## 4. Knock-on decisions

With the optimal price you can feed the demand quantity into capacity planning, or use
the IV slope to compute the price elasticity `e.slope * p / q(p)` for a menu of prices.
With the maintenance schedule you know per-period crew loads, which can be checked
against queueing/staffing models (`optimal_servers`) or simulated for overtime risk.

## 5. Reproducing the numbers

```bash
causal-or optimize --problem maintenance --n 3000 --periods 6 --budget 60
causal-or optimize --problem pricing --method both --n 6000
python scripts/run_benchmarks.py   # prescriptive suite
```
