# Tutorial 7 — Survival, evidence synthesis, experiment design and staggered adoption

Six additions to the causal layer, each on a dedicated dataset or simulation.

## 1. Time-to-failure trial: Cox, RMST, log-rank

```python
from causal_or.causal import cox_ph, kaplan_meier, logrank_test, rmst_difference
from causal_or.datasets import load

ds = load("treated_failures", n_units=1000, seed=0)
f = ds.frame
time, event, program = f["time"].to_numpy(), f["event"].to_numpy(), f["program"].to_numpy()

print(kaplan_meier(time, event).summary())
cox = cox_ph(f[["program", "age"]].to_numpy(), time, event, names=["program", "age"])
print(cox.summary())
print(logrank_test(time, event, program).summary())
res = rmst_difference(time, event, program, tau=300.0)
print(f"uptime gained up to 300 days: {res['difference']:.1f} (95% CI {res['ci_low']:.1f} to {res['ci_high']:.1f})")
```

The true hazard ratio is 0.6 and the age coefficient 0.5; both are recovered with
confidence intervals that cover the truth. RMST difference is the "days gained" version of
the effect, which maintenance managers usually find easier to read than a hazard ratio.
`cox_ph` matches `statsmodels.PHReg(ties="breslow")` exactly on coefficients and SEs.

## 2. Meta-analysis of several trials

```python
import numpy as np
from causal_or.causal import egger_test, pool_effects, risk_ratio_2x2

tables = [(12, 88, 20, 80), (9, 91, 18, 82), (15, 85, 22, 78), (7, 93, 14, 86), (11, 89, 19, 81)]
logs, ses = [], []
for a, b, c, d in tables:
    est = risk_ratio_2x2(a, b, c, d)
    logs.append(est["log_risk_ratio"]); ses.append(est["se_log_rr"])
fixed = pool_effects(logs, ses=ses, method="fixed")
random = pool_effects(logs, ses=ses, method="random")
print(fixed.summary())
print(random.summary())
print(egger_test(logs, ses=ses).summary())
```

When heterogeneity is present (`I2 > 0`, `tau2 > 0`) report the random-effects estimate;
Egger's test warns about small-study effects (funnel asymmetry).

## 3. Sizing an experiment (and CUPED)

```python
from causal_or.causal import sample_size_means, power_means, mde_means, sample_size_cluster, cuped_ate

plan = sample_size_means(delta=0.5, sigma=1.0, alpha=0.05, power=0.8)
print(plan)                      # 63 per arm
print(power_means(63, 63, 0.5, 1.0))
print(mde_means(63, 63, 1.0))    # ~0.497 (rounding of 63)

# 20 lines per cluster, ICC 0.05
print(sample_size_cluster(0.5, 1.0, cluster_size=20, icc=0.05))
```

CUPED: if a pre-period covariate correlates `rho` with the outcome, adjusting by
`Y - theta (X - mean X)` removes about `rho^2` of the estimator variance. `cuped_ate`
reports the reduction empirically; `cuped_variance_reduction(rho)` gives the theoretical
fraction.

## 4. Mediation and continuous dose

```python
import numpy as np
from causal_or.causal import GPSDoseResponse, MediationAnalysis

rng = np.random.default_rng(0)
n = 3000
T = (rng.uniform(size=n) < 0.5).astype(float)
M = 1.0 + 0.8 * T + rng.normal(size=n)
y = 2.0 + 0.4 * T + 0.6 * M + rng.normal(size=n)
med = MediationAnalysis(n_boot=100, seed=0).fit(T, M, y).estimate()
print(med.summary())        # indirect ~ 0.48, direct ~ 0.40

X = rng.normal(size=(n, 2))
dose = 0.5 * X[:, 0] + 0.3 * X[:, 1] + rng.normal(scale=0.7, size=n)
resp = 2.0 + 0.8 * dose + 1.5 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(scale=0.5, size=n)
dr = GPSDoseResponse().fit(X, dose, resp).estimate()
print(dr.summary())         # slope ~ 0.8, while naive regression is ~ 1.7
```

The GPS estimator combines a flexible outcome model with a density-ratio correction; it is
the right tool when the "treatment" is a set-point, a price or a dose rather than a binary
switch.

## 5. Staggered adoption: Callaway-Sant'Anna

```python
from causal_or.causal import CallawaySantAnna, TwoWayFixedEffects
from causal_or.datasets import load

ds = load("staggered_rollout", n_units=240, n_periods=10, cohorts=(4, 7), effect_slope=0.5, seed=0)
f = ds.frame
cs = CallawaySantAnna(n_boot=60, seed=0).fit(f["outcome"], f["unit"], f["period"], f["first_treat"]).estimate()
twfe = TwoWayFixedEffects().fit(f["outcome"], f["unit"], f["period"], f["treated"]).estimate()
print(cs.summary())
print(f"truth overall ATT {ds.truth['overall_att']:.3f} | CS {cs.overall_att:.3f} | TWFE {twfe.estimate:.3f}")
```

Because the effect grows with exposure (0.5, 1.0, 1.5, ...), static TWFE is biased while
`ATT(g, t)` is recovered cell by cell and aggregated with cohort weights. The event-study
rows (`cs.event_study`) show the dynamic effect by relative period; in a real analysis
add pre-periods to check parallel trends.

## 6. What stays the same

All six tools use the same validation conventions (`ValueError` on bad input, `RuntimeError`
before `fit`), deterministic seeds and the flat benchmark rows in
`causal_or.eval.benchmark_extended`.
