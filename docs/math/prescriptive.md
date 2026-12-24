# Prescriptive layer: from estimates to decisions

Code: `causal_or/prescriptive/`. The layer maps per-unit causal effect estimates
`τ̂_i` (or demand curves) to decisions under budget, capacity or pricing constraints.
Sign convention everywhere: positive `τ̂_i` means the intervention is beneficial.

## 1. Budget-constrained uplift allocation (`allocation.py`)

Problem: `max Σ τ_i z_i` subject to `Σ c_i z_i ≤ B`, `z_i ∈ {0, 1}` (indivisible) or
`z_i ∈ [0, 1]` (divisible / fractional). Units with `τ_i ≤ 0` are never selected.

### Divisible (LP relaxation, exact)

Fractional knapsack: sort by decreasing `τ_i / c_i`, take fully until the budget binds,
then take the fraction `(B - spent)/c_i` of the next unit. Optimal for the LP relaxation;
zero-cost positive-effect units are not treated (cost must be positive), and its value is
an upper bound on the indivisible optimum. `detail["fractions"]` returns the `x_i`.

### Indivisible, greedy

Same ratio order, skip items that no longer fit. Not optimal in general but the natural
practitioner baseline; tests assert greedy ≤ DP.

### Indivisible, exact DP

Scale costs to integer units `w_i = ⌈u·c_i⌉` with capacity `⌊u·B⌋`; dynamic programme

```
dp[r][b] = max(dp[r-1][b], dp[r-1][b - w_r] + τ_r)
```

with `keep[r, b]` recording strict improvements; reconstruction walks `r` from last to
first and takes item `r` when `keep[r, remaining]` holds. The scaling factor `u` is chosen
so the table stays below 2 million cells (`units_per_cost` can be set explicitly). Tests
compare against brute-force enumeration on random instances and require the DP value to
match exactly.

### Policy comparison

`compare_allocation_policies` produces rows for `treat_none`, blanket, greedy ratio,
divisible LP and (when tractable) knapsack DP.

## 2. Causal demand estimation and pricing (`pricing.py`)

Linear demand `q = a + b p + x'g + ε`, with price potentially endogenous.

- **OLS** (`ols_fit` with HC1 errors) gives `(â, b̂)` and their 2×2 covariance block.
- **2SLS** with excluded instrument(s) `Z` and controls `X`: regressors
  `W = [1, X, p]`, instruments `[1, X, Z]`,

  ```
  β = (W'P_Z W)⁻¹ W' P_Z q,     Cov(β) = σ² (W'P_Z W)⁻¹
  ```

  with `σ²` from residuals at the actual price. A first-stage robust `F` on the excluded
  instruments is reported; `F < 10` flags a weak instrument. `b̂ ≥ 0` is rejected because
  the demand curve must slope downward.

Given `(a, b)` with `b < 0`, profit `Π(p) = (p - mc)(a + bp)` is concave and

```
p* = (b·mc - a) / (2b) = (a - b·mc) / (-2b)
```

The delta-method gradient is `∂p*/∂a = -1/(2b)`, `∂p*/∂b = a/(2b²)`, and
`SE(p*) = √(g' Σ g)` with `Σ` the 2×2 covariance of `(a, b)`. The confidence interval and
the implied quantity and profit at `p*` are returned in `PricingResult`.

Elasticity at a point: `ε(p) = b p / q(p)`.

In the benchmark on `pricing_iv` (true slope −1.8, marginal cost 10, true `p* ≈ 38.33`),
OLS with controls lands near 42.8 (profit ratio 0.975) while IV with controls lands at
38.26 (profit ratio ≈ 1.000).

## 3. Maintenance portfolio and scheduling (`maintenance.py`)

Inputs: per-machine estimated benefit `τ̂_i` (for example X-learner CATE of a preventive
programme on downtime avoided), cost `c_i`, number of periods `P`, per-period budget `B`,
optional headcount cap `m`.

**Stage 1 — portfolio.** Select machines maximising total benefit under the total budget
`P·B` with the exact knapsack DP of the allocation module (unit scaling chosen so the
table stays below 200k cells; greedy fallback if the budget is huge).

**Stage 2 — packing.** Sort selected machines by decreasing benefit and assign each to
the feasible period (load + cost ≤ B and count < m) with the smallest current load
(best-fit). Machines that cannot be placed in any period are reported in `unscheduled`;
`detail["packing_loss"]` is the benefit lost to packing constraints.

Properties checked in tests: each machine scheduled at most once, per-period budget and
headcount respected, scheduled benefit equals the sum over scheduled machines,
`total_benefit ≤ portfolio_benefit`, and with identical costs the selected set is exactly
the top-benefit machines.

**Targeting vs blanket.** `compare_targeting_vs_blanket` evaluates: the causal policy
above, a blanket policy that funds machines in index order until the budget runs out, and
the expected benefit of random orderings (Monte Carlo, default 200 draws), reporting
`targeted_vs_random_lift = targeted / E[random] - 1`. On `maintenance_uplift` the
X-learner pipeline lifts benefit by roughly 3.6× over random allocation under the same
budget (see `benchmarks/REPORT.md`).

## 4. Where the numbers come from

The prescriptive benchmark chains the layers end-to-end:

1. `datasets.maintenance_uplift` → `causal.XLearner` → CATE estimates → PEHE and Qini
   diagnostics (`eval.metrics`, `causal.uplift`);
2. CATE + random costs → `schedule_maintenance` → benefit, spend, unscheduled;
3. `compare_targeting_vs_blanket` → lift vs random and blanket policies;
4. `datasets.pricing_iv` → `LinearDemandModel` (OLS vs IV) → optimal price, profit ratio;
5. random CATE/cost vectors → `allocate_indivisible_dp` vs greedy → DP improvement.

All outputs are flat dict rows serialised to `benchmarks/results/prescriptive.json` and
rendered in `docs/dashboard.html`.
