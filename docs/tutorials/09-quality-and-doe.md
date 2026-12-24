# Tutorial 9 — Quality engineering: SPC, sampling, DOE and reliability growth

## 1. Monitor a process

```python
import numpy as np
from causal_or.ops import xbar_r_chart, nelson_rules, process_capability

rng = np.random.default_rng(0)
X = rng.normal(10.0, 1.0, size=(30, 5))
X[20:] += 2.0                                     # a 2-sigma mean shift starts at subgroup 20
charts = xbar_r_chart(X)
print(charts["xbar"].summary())
print(charts["r"].summary())
means = X.mean(axis=1)
rules = nelson_rules(means, center=float(charts["xbar"].center), sigma=float(charts["xbar"].sigma))
print([(r["rule"], r["index"]) for r in rules][:6])
print(process_capability(X, lsl=7.0, usl=13.0).summary())
```

The X-bar chart flags the shifted subgroups, Nelson rule 1 fires on the points beyond 3
sigma, and Cpk drops below Cp because the process mean has moved off target.

CUSUM is better for small shifts: on a 2.5 sigma step, `cusum_chart(...)` with `k=0.5,
h=4` signals within 1–2 subgroups.

## 2. Design an acceptance sampling plan

```python
from causal_or.ops import find_single_sampling_plan, oc_curve, single_sampling_risks, aoql

plan = find_single_sampling_plan(aql=0.01, rql=0.06, producer_risk=0.05, consumer_risk=0.10)
print(plan)          # n=110, c=3, producer risk 0.025, consumer risk 0.098
print(aoql(plan["n"], plan["c"]))
curve = oc_curve(plan["n"], plan["c"])
```

Try `aql=0.01, rql=0.08` (n=65, c=2) and notice the trade-off: a tighter RQL forces a
larger sample. `oc_curve` gives the whole operating characteristic for a plot.

## 3. Run a designed experiment

```python
import numpy as np
from causal_or.ops import full_factorial, analyze_factorial, fractional_factorial, alias_structure, central_composite_design, response_surface

rng = np.random.default_rng(0)
design = full_factorial(3)
M = design.matrix
# true model: 10 + 3 x1 - 2 x2 + 1.5 x1*x2 (x3 inert) with coded factors at +-1
y = 10.0 + 3.0 * M[:, 0] - 2.0 * M[:, 1] + 1.5 * M[:, 0] * M[:, 1] + rng.normal(scale=0.15, size=8)
res = analyze_factorial(design, y)
print(res.summary())
print("active:", res.active_terms(alpha=0.05))
```

Coded coefficients equal half of the "effect" column (which shows the change from -1 to +1).
If a full factorial is too expensive, screen with a fraction:

```python
half = fractional_factorial(["A", "B", "C", "D"], ["ABCDE"])
print(half.meta["resolution"], half.meta["defining_relation"])
print(alias_structure(half)["A"])                 # ['BCDE']
```

Resolution V means main effects are clear of two-factor interactions. Resolution III
screens main effects but confounds them with two-factor interactions.

For optimisation, fit a quadratic surface on a central composite design:

```python
ccd = central_composite_design(2, alpha="rotatable", n_center=4)
M = ccd.matrix
y2 = (5.0 + 2.0 * M[:, 0] - 1.0 * M[:, 1] + 0.5 * M[:, 0] * M[:, 1]
      - 1.5 * M[:, 0] ** 2 - 0.8 * M[:, 1] ** 2 + rng.normal(scale=0.05, size=len(M)))
rsm = response_surface(ccd, y2)
print(rsm.summary())
```

## 4. Track reliability growth of a repairable system

```python
import numpy as np
from causal_or.ops import crow_amsaa, laplace_test, duane, projected_failures

rng = np.random.default_rng(4)
T, beta_true, lam_true = 10.0, 1.6, 2.0
n = rng.poisson(lam_true * T ** beta_true)
times = np.sort(T * rng.uniform(size=max(n, 5)) ** (1.0 / beta_true))
fit = crow_amsaa(times, test_end=T)
print(fit.summary())
print("beta CI:", fit.beta_ci_low, fit.beta_ci_high)
print("duane slope:", duane(times)["slope"])
print("laplace:", laplace_test(times, test_end=T))
print("expected failures in the next 10 time units:", projected_failures(fit, 2 * T))
```

`beta > 1` with a CI above 1 is evidence of growth. `duane` gives a graphical check;
`laplace_test` flags trend in failure intensity. For a deteriorating system (simulate with
`beta < 1`) the Laplace statistic is negative.

## 5. Reproduce the numbers

```bash
causal-or spc --shift 2
causal-or doe
python scripts/run_benchmarks.py   # section 4 "Extended studies"
```
