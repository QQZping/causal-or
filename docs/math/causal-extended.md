# Causal inference II: survival, evidence synthesis, design and staggered adoption

Companion to [causal-inference.md](causal-inference.md). Code lives in
`causal_or/causal/{survival,meta,power,mediation,dose_response,staggered}.py`.

## 1. Survival analysis (`survival.py`)

Time-to-failure data with right censoring: observation `i` records `(t_i, delta_i)` where
`delta_i = 1` is a failure and `0` a censoring time.

### Kaplan-Meier

With `n_i` subjects at risk just before each distinct failure time `t_i` and `d_i` events:

```
S(t) = prod_{t_i <= t} (1 - d_i / n_i),     Var(S(t)) = S(t)^2 * sum_{t_i <= t} d_i / (n_i (n_i - d_i))
```

Confidence bands use the log-log transform `S^{exp(+- z * se_ll)}` with
`se_ll = sqrt(Var S) / (S |log S|)`, which stays inside `[0, 1]`. The median is the first
event time with `S(t) <= 0.5`. `nelson_aalen` returns `H(t) = sum d_i / n_i` with variance
`sum d_i / n_i^2`; it satisfies `H(t) <= -log S_KM(t)` and agrees to first order.
Tests: exact match of times, `S`, and Greenwood variance with statsmodels `SurvfuncRight`.

### Log-rank test

At every distinct event time compute the hypergeometric mean `E[d_g] = d * n_g / n` and
covariance `Var(d_g)` for the per-group event counts. With observed-minus-expected vector
`O - E` restricted to `k - 1` groups and covariance `V`:

```
chi2 = (O - E)' V^{-1} (O - E)  ~  chi2_{k-1}
```

Tests compare `chi2` and the p-value with `statsmodels.duration.survfunc.survdiff` for `k=3`.

### Restricted mean survival time

`RMST(tau) = int_0^tau S(t) dt` (area under the KM step function; `S` is held at its last
value after the last event). Variance from the influence of the KM estimator:

```
Var(RMST) = sum_{t_i <= tau} [ int_{t_i}^{tau} S(u) du ]^2 * d_i / (n_i (n_i - d_i))
```

`rmst_difference` reports `RMST_1 - RMST_0` with `se = sqrt(se_1^2 + se_0^2)`, a
collapsible effect measure in time units (e.g. extra days of uptime up to `tau`). For an
exponential life `RMST(tau) = (1 - exp(-lambda tau)) / lambda`, used as an analytic check.

### Cox proportional hazards

`h(t | x) = h_0(t) exp(x' beta)`; partial log-likelihood with Breslow ties:

```
l(beta) = sum_{i: event} x_i' beta - sum_{distinct t} d_t log( sum_{j: t_j >= t} exp(x_j' beta) )
```

Gradient `sum_events x_i - sum_t d_t * S1_t/S0_t` and Hessian
`- sum_t d_t (S2_t/S0_t - (S1_t/S0_t)(S1_t/S0_t)')`, where `S0, S1, S2` are risk-set sums
of `exp(eta)`, `x exp(eta)`, `xx' exp(eta)` obtained by cumulative sums over times sorted
descending. Optimisation: Newton-Raphson with step halving; covariates are centred and
scaled internally and coefficients transformed back. Covariance `(-H)^{-1}` at the
optimum gives `se`, Wald `z`, hazard-ratio CI and p-values. Harrell's concordance is the
share of comparable pairs ordered correctly. Tests: exact agreement with
`statsmodels.PHReg(ties="breslow")` for coefficients, SEs and log-likelihood, including
tied event times.

## 2. Meta-analysis (`meta.py`)

Inverse-variance pooling of study effects `y_i` with variances `v_i`:

```
fixed:   w_i = 1/v_i,               theta = sum w_i y_i / sum w_i,   Var = 1 / sum w_i
Q = sum w_i (y_i - theta_fixed)^2  ~ chi2_{k-1},     I2 = max(0, (Q - (k-1))/Q)
DerSimonian-Laird:  tau2 = max(0, (Q - (k-1)) / (sum w_i - sum w_i^2 / sum w_i))
random:  w*_i = 1/(v_i + tau2),     theta = sum w*_i y_i / sum w*_i
```

`leave_one_out` refits dropping each study. **Egger's test** regresses
`z_i = y_i / se_i` on precision `1 / se_i` by OLS; the intercept (small-study effect) is
tested with a t-test on `k - 2` df. Effect sizes from 2x2 tables:
`RR = (a/(a+b)) / (c/(c+d))` with
`Var(log RR) = 1/a - 1/(a+b) + 1/c - 1/(c+d)`, and
`OR = ad/(bc)`, `Var(log OR) = 1/a + 1/b + 1/c + 1/d` (Haldane +0.5 correction when any
cell is zero). Cohen's d uses the pooled SD and Hedges' factor `J = 1 - 3/(4 df - 1)`.

## 3. Experiment design (`power.py`)

Normal-approximation sample sizes. For means with `r = n_treated / n_control`:

```
n_control = (1 + 1/r) sigma^2 (z_{1-alpha/2} + z_{power})^2 / delta^2
power = Phi(delta / se - z_{1-alpha/2}) + Phi(-delta / se - z_{1-alpha/2}),  se = sigma sqrt(1/n1 + 1/n0)
```

For proportions with pooled variance:

```
pbar = (r p1 + p0)/(r + 1)
n_control = [ z_{1-alpha/2} sqrt(pbar(1-pbar)(1 + 1/r))
              + z_{power} sqrt(p1(1-p1)/r + p0(1-p0)) ]^2 / (p1 - p0)^2
```

Validation: `sample_size_means(0.5, 1)` gives 63 per arm; `sample_size_proportions(0.5,
0.6)` gives 388 per arm; simulated empirical power at the computed n matches the nominal
80% (benchmark: 0.82 over 300 draws).

**Cluster randomisation.** With cluster size `m` and intra-cluster correlation `icc`, the
design effect is `1 + (m-1) icc`; individual sample sizes are inflated by it and rounded
up to clusters per arm.

**CUPED.** With pre-period outcome `X` and `theta = Cov(X, Y)/Var(X)`, the adjusted
outcome is `Y_adj = Y - theta (X - mean X)`; its variance is `Var(Y)(1 - rho^2)`, so the
variance removed is about `rho^2` (reported empirically as `1 - se^2 / se_raw^2`).

## 4. Mediation (`mediation.py`)

```
M = a0 + a T + X'g + e_M
Y = b0 + c' T + b M + d T M + X'h + e_Y
```

Without interaction: `NDE = c'`, `NIE = a b`, total `c' + ab`. With exposure-mediator
interaction (linear SEM, natural effects):

```
NDE = E[Y(1, M(0)) - Y(0, M(0))] = c' + d E[M(0)]
NIE = E[Y(1, M(1)) - Y(1, M(0))] = a (b + d)
```

`E[M(0)]` is the sample average of predicted mediators with `T=0`. Inference: non-parametric
bootstrap over individuals (the product `ab` is skewed), percentile CI for the indirect
effect and proportion mediated `NIE / total`.

## 5. Continuous dose-response with the GPS (`dose_response.py`)

Treatment model `T = X gamma + eps`, `eps ~ N(0, sigma^2)`, GPS
`r(t | x) = phi((t - x gamma)/sigma)/sigma`. Outcome model `m(t, x)` is a polynomial of
degree `t_degree` in `t` plus `X` and (optionally) `t^j * X` interactions. The augmented
IPW score at dose `t` is

```
mu(t) = (1/n) sum_i [ m(t, x_i) + (y_i - m(T_i, x_i)) * r(t | x_i) / r(T_i | x_i) ]
```

Consistent when `m` is correctly specified; the residual correction is mean-zero when the
GPS ratio is right and integrates out against the weighting. `se(t)` is the empirical
standard deviation of the score. The reported `slope` is a weighted least-squares fit of
`mu(t)` on the grid (weights `1/se^2`). On the linear DGP (`y = 2 + 0.8 T + 1.5 x0 - x1`)
it recovers 0.8; naive OLS of `y` on `T` is biased to ~1.7.

## 6. Staggered adoption (`staggered.py`)

Units adopt at cohort time `g` (`first_treat = inf` if never). For each `g` and `t >= g`
with base period `g - 1` (last observed period before `g`):

```
ATT(g, t) = E[Y_t - Y_{g-1} | G = g] - E[Y_t - Y_{g-1} | not yet treated at t]
```

Controls are units with `first_treat > t` (later cohorts and never-treated). Cell SEs are
two-sample variances of the changes. Aggregation: cohort weights `w_g = P(G = g | ever
treated)`; `ATT_g = mean_{t >= g} ATT(g, t)`; overall `sum_g w_g ATT_g`; event study
`ATT(k) = sum_{g: g+k observed} w_g ATT(g, g + k) / sum w_g`. Overall and event-study SEs
come from a cluster bootstrap that resamples whole units and recomputes weights. Static
TWFE is biased under this dynamic heterogeneity; the benchmark shows CS error ≈ 0.01–0.07
while TWFE is off by 0.3.

## 7. Where the tests check it

| Module | Independent reference in tests |
| --- | --- |
| `survival` | statsmodels `SurvfuncRight`, `survdiff`, `PHReg`; exponential RMST closed form |
| `meta` | closed-form pooling, simulated funnel symmetry/asymmetry, 2x2 formulas |
| `power` | textbook sample sizes (63 per arm; 388 per arm), analytic power inversion |
| `mediation` | simulated linear SEM with and without interaction, known NDE/NIE |
| `dose_response` | linear DGP slope 0.8 vs naive bias, null DGP slope ≈ 0 |
| `staggered` | staggered panel with known ATT(g,t), dynamic event study, null effect |
