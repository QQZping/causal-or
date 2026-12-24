# Causal inference: methods and formulas

Notation: `T` is the treatment (binary unless stated), `Y` the outcome, `X` pre-treatment
covariates, `e(x) = P(T = 1 | X = x)` the propensity score, `n` the sample size.
`Y(1), Y(0)` are potential outcomes. Code references point to `causal_or/causal/`.

## 1. Identification

| Estimand | Definition | Identifying assumption used by the estimators |
| --- | --- | --- |
| ATE | `E[Y(1) - Y(0)]` | consistency, positivity, conditional ignorability `(Y(1),Y(0)) ⟂ T | X` |
| ATT | `E[Y(1) - Y(0) | T = 1]` | same, plus overlap among treated |
| LATE (IV) | effect for compliers | exclusion restriction, relevance, monotonicity |

All observational estimators in the package assume **conditional ignorability given the
measured covariates** and **positivity** (`0 < e(x) < 1`). Both are untestable; the
package therefore provides balance diagnostics (`diagnostics.py`), overlap summaries,
sensitivity analysis (`sensitivity.py`) and refutation tests (`refute.py`) to probe how
much those assumptions matter.

## 2. Propensity score (`propensity.py`)

Logistic model `e(x) = σ(β₀ + x'β)` fitted by Newton–Raphson with a `1e-8` ridge on the
slopes. Overlap diagnostics: min/max score, share of units in `(0.1, 0.9)` and
`(0.05, 0.95)`, treated/control mean scores, AUC from the Mann–Whitney rank formula.

**IPW.** ATE weights `w₁ = T/e`, `w₀ = (1-T)/(1-e)`; ATT weights `w₁ = T`,
`w₀ = (1-T)e/(1-e)`.

- Horvitz–Thompson: `θ̂ = (1/n) Σ (w₁Y - w₀Y)`. ATE variance from
  `Var(w₁Y - w₀Y)/n`.
- Hajek (normalised, default): `θ̂ = Σw₁Y/Σw₁ - Σw₀Y/Σw₀`. Influence function
  `ψᵢ = w₁ᵢ(Yᵢ-μ̂₁)/mean(w₁) - w₀ᵢ(Yᵢ-μ̂₀)/mean(w₀)`; `SE = sd(ψ)/√n`.
  For the ATT the treated arm is the simple mean, `ψᵢ₁ = Tᵢ(Yᵢ-μ̂₁)/mean(T)`.
- Trimming clips `e` to `[trim, 1-trim]` before weighting. Kish effective sample size
  `(Σw)²/Σw²` is reported per arm.

## 3. Matching (`matching.py`)

1:k nearest-neighbour matching on either the logit propensity score or standardised
covariates (diagonal Mahalanobis). Distance is divided by the standard deviation of the
score, so `caliper=0.2` means "within 0.2 SD". The estimand is the ATT:
`θ̂ = mean over matched treated of (Y_t - mean Y_matched controls)`. Standard error: pairs
bootstrap (resampling matched treated units with replacement).

## 4. Outcome regression and meta-learners (`outcome.py`)

- `ols_fit`: OLS with HC1 sandwich
  `(X'X)⁻¹ (Σ eᵢ² xᵢxᵢ') (X'X)⁻¹ · n/(n-k)`.
- `RidgeRegressor`: closed form with unpenalised intercept (centring trick).
- **Regression adjustment (g-computation).** Fit `Y = a + bT + Xg (+ T·Xg_T) + e` and
  average the plug-in difference `τ̂ = (1/n)Σ [f̂(1,xᵢ) - f̂(0,xᵢ)]`. With interactions
  the gradient `c = mean(D₁ - D₀)` over the design columns gives the delta-method
  variance `c' V c`.
- **T-learner**: separate outcome models `μ̂₁, μ̂₀`; `τ̂(x) = μ̂₁(x) - μ̂₀(x)`.
- **S-learner**: single model with `T` as feature. In the linear case `τ̂` is the
  coefficient on `T` with its HC1 standard error; with a non-linear learner
  `τ̂(x) = f̂(x,1) - f̂(x,0)`.
- **X-learner** (Künzel et al., 2019): imputed effects `D₁ = Y - μ̂₀(X)` on treated and
  `D₀ = μ̂₁(X) - Y` on controls, regress them on `X` within each arm to get `τ̂₁, τ̂₀`,
  then `τ̂(x) = e(x)τ̂₀(x) + (1-e(x))τ̂₁(x)`.

## 5. Doubly robust AIPW (`dr.py`)

With `m₁(x) = E[Y|T=1,X=x]`, `m₀(x) = E[Y|T=0,X=x]`, the ATE score is

```
ψ = m₁ - m₀ + T (Y - m₁)/e - (1-T)(Y - m₀)/(1-e)
```

and `θ̂ = mean(ψ)`, `SE = sd(ψ)/√n`. It is consistent if either the propensity model or
the outcome model is correctly specified. For the ATT only `m₀` is needed:

```
ψ = [ T (Y - m₀) - (1-T) e (Y - m₀)/(1-e) ] / mean(T)
```

With `n_folds > 1`, propensity and outcome models are fitted on the other folds and
predicted out-of-fold (cross-fitting), removing own-observation bias.

## 6. Double / debiased machine learning (`dml.py`)

Partially linear model `Y = θT + g(X) + ε`, `T = m(X) + v`. Cross-fit nuisance
predictions `ĝ`, `m̂` (K folds), form residuals `Ỹ = Y - ĝ(X)`, `T̃ = T - m̂(X)`, then

```
θ̂ = Σ T̃ Ỹ / Σ T̃²,     Var(θ̂) = mean((Ỹ - θ̂ T̃)²) / Σ T̃²
```

This is the Neyman-orthogonal score for θ (Chernozhukov et al., 2018): "eigen-smooth"
with respect to nuisance errors, so slower-than-`n^{-1/4}` learners still give a
root-n consistent, centred estimator. `T` may be continuous (dose, price).

## 7. Difference-in-differences (`did.py`)

- **2x2** (`DiD2x2`): regression `Y = a + b₁T + b₂Post + τ(T·Post) + e`, HC1 SE. The
  interaction coefficient equals the cell-means difference-in-differences under parallel
  trends and no-anticipation.
- **TWFE** (`TwoWayFixedEffects`): `Y_it = α_i + γ_t + τD_it + e_it`, estimated with
  explicit unit and period dummies (pinv), standard errors clustered by unit with the
  `G/(G-1)·(N-1)/(N-K)` small-sample factor.
- **Event study** (`event_study`): relative period `k = t - first_treat_i`, dummies for
  all `k ≠ ref` interacted with being treated, plus TWFE. The joint Wald statistic on
  pre-period coefficients (`k < 0, k ≠ ref`) tests parallel pre-trends:
  `W = b_pre' Σ_pre⁺ b_pre ~ χ²(|pre|)`.

## 8. Instrumental variables (`iv.py`)

With regressors `W = [1, X, T]` and instruments `Z = [1, X, Z_excl]`:

```
β̂ = (W' P_Z W)⁻¹ W' P_Z Y,     P_Z = Z (Z'Z)⁺ Z'
```

Inference uses the residual variance at the *actual* `T` (not the first-stage fitted
values): `σ̂² = (Y-Wβ̂)'(Y-Wβ̂)/(n-k)`, `Cov(β̂) = σ̂² (W'P_Z W)⁻¹`. The reported
`first_stage_F` is a heteroskedasticity-robust Wald test of the excluded instruments in
the first stage, divided by their number; `F < 10` flags weak instruments. With a single
instrument and no controls, `IV2SLS` reduces to the Wald ratio
`Cov(Z,Y)/Cov(Z,T)`, exposed separately as `wald_iv_estimate`.

## 9. Regression discontinuity (`rdd.py`)

Sharp RD with running variable `x` and cutoff `c`. Local linear fit on each side:

```
min_{a,b} Σ K((xᵢ-c)/h) (yᵢ - a - b(xᵢ-c))²,     τ̂ = â₊ - â₋
```

Kernels: triangular `1-|u|`, uniform, Epanechnikov `0.75(1-u²)`, Gaussian. Variance is
the robust sandwich `(D'WD)⁻¹ D'W²diag(e²)D (D'WD)⁻¹` and the two sides are combined as
`Var(τ̂) = Var(â₊) + Var(â₋)`. Bandwidth selection (`bandwidth_loocv`) minimises the
leave-one-out squared error of the local-linear predictor at the cutoff on a grid, using
a common bandwidth for both sides. `density_balance_test` reports the heuristic
symmetry statistic `z = (n_R - n_L)/√(n_R + n_L)` of counts within `h` of the cutoff
(a large positive value suggests bunching just above the threshold).

## 10. Synthetic control (`synth.py`)

For one treated unit and `J` donors, weights solve

```
min_w || y_treated,pre - Y_donors,pre w ||²   s.t.  w ≥ 0,  Σ w = 1
```

(via SLSQP with analytic gradient). Post-period gap `g_t = y_treated,t - Y_donors,t w`,
`ATT = mean` of post gaps, diagnostics pre/post RMSPE and their ratio. Inference is a
leave-one-out placebo permutation: each donor is pseudo-treated using the remaining
donors, and `p = share of placebo RMSPE ratios ≥ treated ratio`.

## 11. Uplift modelling and policy evaluation (`uplift.py`)

Sort units by decreasing score; let `n₁(k)`, `n₀(k)` be the cumulative treated/control
counts in the top `k` fraction and `Y₁(k)`, `Y₀(k)` the cumulative outcomes. The Qini
curve is `Q(k) = Y₁(k) - Y₀(k)·n₁(k)/n₀(k)`; AUUC is its trapezoidal area, the random
baseline is `½ n₁ (Ȳ₁ - Ȳ₀)`, and the Qini coefficient is `AUUC - baseline`.
`uplift_at_k` is the observed treated-minus-control mean in the top `k` fraction.

Policy value of `π(x) = 1{score(x) > threshold}` is estimated doubly robustly:

```
V̂(π) = mean[ m_π(x) + π(x) T (Y - m₁)/e + (1-π(x))(1-T)(Y - m₀)/(1-e) ]
```

with `m_π = m₁` if treated else `m₀` (outcome regressions linear in the score,
propensity logistic in the score). `best_threshold` maximises this over a grid.

## 12. Sensitivity analysis (`sensitivity.py`)

- **E-value** for a risk ratio `RR ≥ 1`: `EV = RR + √(RR(RR-1))`; for `RR < 1` use
  `1/RR`. For standardised mean differences the VanderWeele–Ding transformation
  `RR ≈ exp(0.91 d)` is used. The confidence-limit E-value uses the bound closer to the
  null.
- **Rosenbaum bounds** (matched pairs): under hidden bias `Γ`, the worst-case
  probability that a pair looks favourable is `p = Γ/(1+Γ)`. With `m` non-zero paired
  differences and `m₊` positive ones, the upper-bound one-sided p-value is
  `P(Binomial(m, p) ≥ m₊)`. `gamma_critical` is the largest grid `Γ` with `p < α`.
- **Minimum detectable bias**: `max(|effect| - z_{1-α/2}·SE, 0)`.

## 13. Diagnostics (`diagnostics.py`)

`SMD = (m₁ - m₀)/√((s₁² + s₀²)/2)`; `|SMD| < 0.1` is the conventional balance threshold.
Weighted SMD uses weighted means and weighted variances with the same pooled
denominator. Overlap histograms tabulate propensity scores in equal-width bins by arm.

## 14. Refutation tests (`refute.py`)

All tests take an estimator factory so the estimator is refitted from scratch.

| Test | Perturbation | Pass condition |
| --- | --- | --- |
| `placebo_treatment` | permute `T` | permutation p-value `(1 + #{|θ*| ≥ |θ̂|})/(1+B) > α` |
| `placebo_outcome` | permute `Y` | same permutation p-value |
| `random_confounder` | append `N(0,1)` column to `X` | mean relative change ≤ tolerance and ≥ 80% of draws within tolerance |
| `subset_stability` | refit on random 80% subsets | sign consistent everywhere and ≥ 80% of estimates within relative tolerance |

## 15. Structure discovery (`discovery.py`)

PC algorithm with Fisher-z partial correlation tests: for `r = corr(x, y | Z)` and
`k = |Z|`, `z = √(n-k-3) · atanh(r)`, two-sided normal p-value. Starting from the complete
graph, edges are removed when some conditioning set of size `ℓ` (ascending `ℓ`) renders
the pair independent (stable variant: adjacency frozen per level). V-structures
`a → c ← b` are oriented when `a, b` are non-adjacent and `c` is not in the separating
set of `a, b`; Meek rules R1–R3 propagate orientations. `structural_hamming_distance`
counts missing, extra, reversed and still-undirected edges relative to a known DAG.
