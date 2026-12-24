# API reference (overview)

This page lists the public surface of `causal_or`. Every symbol below is importable from
its module; the most common ones are re-exported from `causal_or.causal`,
`causal_or.ops`, `causal_or.prescriptive`, `causal_or.datasets`, `causal_or.eval` and
`causal_or.report`.

## causal_or.causal

### Core (`base.py`)

| Symbol | Description |
| --- | --- |
| `CausalEstimate(estimand, estimate, method, se=None, alpha=0.05, n=None, detail={})` | Result object. Properties: `z`, `p_value`, `ci`, `ci_low`, `ci_high`, `significant`; methods: `summary()`, `to_dict()`. |
| `bootstrap_se(statistic, n, n_boot=200, seed=0, alpha=0.05)` | Generic non-parametric bootstrap SE. |
| `check_inputs(X, T, y, require_binary=True)` | Validation and coercion to float arrays. |
| `as_2d(X)`, `add_intercept(X)` | Shape helpers. |

### Estimators

All estimators follow `est = Cls(...); est.fit(X, T, y); est.estimate() -> CausalEstimate`
and expose `summary()`. `X` may be 1-D or 2-D array-like.

| Class | Key arguments | Estimand | Method string |
| --- | --- | --- | --- |
| `PropensityModel` | `max_iter=100, tol=1e-9, ridge=1e-8` | — | `fit(X,T).predict_proba(X)` |
| `IPWEstimator` | `estimand="ATE"|"ATT", trim=0.01, normalize=True` | ATE/ATT | `ipw-hajek-*`, `ipw-ht-*` |
| `NearestNeighborMatching` | `k=1, caliper=0.2, metric="propensity"|"mahalanobis", replace=True, n_boot=200, seed=0` | ATT | `nn-matching-*` |
| `RegressionAdjustment` | `interactions=False` | ATE | `regression-adjustment[-interacted]` |
| `TLearner` / `SLearner` / `XLearner` | `model=None` (ridge), `"ols"`, or sklearn estimator | ATE + `predict_cate(X)` | `t-learner`, `s-learner`, `x-learner` |
| `AIPWEstimator` | `estimand="ATE"|"ATT", outcome_model=None, trim=0.01, n_folds=0` | ATE/ATT | `aipw`, `aipw-crossfit` |
| `DoubleMLPLR` | `model=None, n_folds=5, clip=None, seed=0` | ATE (continuous `T` allowed) | `dml-plr` |
| `DiD2x2` | — (`fit(y, T, post)`) | ATT | `did-2x2` |
| `TwoWayFixedEffects` | — (`fit(y, unit, time, treat)`) | ATT | `twfe-did` |
| `IV2SLS` | — (`fit(X, T, y, Z)`; `X` may be `None`) | LATE | `2sls` |
| `LocalLinearRDD` | `cutoff=0.0, bandwidth=None, kernel="triangular"` (`fit(x, y)`) | RD jump | `RDResult` |
| `SyntheticControl` | `n_pre, placebo=True` (`fit(Y[, donor_names])`) | ATT | `SyntheticControlResult` |
| `UpliftModel` | `learner="t"|"x"|"s", model=None` | — | `fit`, `score(X)`, `evaluate(X,T,y)` |

### Functions and diagnostics

- `naive_difference(T, y) -> CausalEstimate`
- `wald_iv_estimate(y, T, Z) -> CausalEstimate`
- `event_study(y, unit, time, first_treat, ref=-1, alpha=0.05) -> EventStudyResult`
  with `.coef`, `.se`, `.rel_times`, `.pre_joint_p`, `.pre_trend_ok()`, `.ci(rel_time=None)`.
- `overlap_summary(e, T) -> dict`, `clip_propensity(e, lo, hi)`, `effective_sample_size(w)`
- `bandwidth_loocv(x, y, cutoff=0.0, kernel="triangular", n_grid=18)`,
  `local_linear_at(x, y, x0, h, kernel="triangular")`, `kernel_weights(u, kernel)`,
  `density_balance_test(x, cutoff=0.0, bandwidth=0.5, alpha=0.05)`
- Uplift: `qini_curve(score, T, y)`, `auuc`, `random_auuc`, `qini_coefficient`,
  `uplift_at_k(score, T, y, k=0.1)`, `evaluate_policy(score, T, y, threshold=0.0) -> PolicyValue`,
  `best_threshold(score, T, y, grid=None)`
- Sensitivity: `e_value_rr(rr)`, `e_value_standardized(d, se=None, alpha=0.05)`,
  `rosenbaum_bounds(paired_diffs, gammas=None, alpha=0.05) -> RosenbaumResult`,
  `minimum_detectable_bias(effect, se, alpha=0.05)`
- Refutation: `refute_placebo_treatment(factory, X, T, y, n_perm=20, seed=0)`,
  `refute_placebo_outcome(...)`, `refute_random_confounder(factory, X, T, y, n_sim=10, tolerance=0.35)`,
  `refute_subset(factory, X, T, y, fraction=0.8, n_rep=10, tolerance=0.35)`,
  `run_refutations(...) -> list[RefutationResult]`, `summarize_refutations(results) -> str`
- Diagnostics: `standardized_mean_difference(x1, x0)`, `smd_table(X, T, names=None)`,
  `balance_summary(X, T, threshold=0.1)`, `weighted_smd_table(X, T, weights, names=None)`,
  `overlap_histogram(e, T, bins=10)`
- Discovery: `partial_correlation(x, y, Z=None) -> (r, p)`,
  `pc_algorithm(data, alpha=0.05, max_cond_size=2, columns=None, stable=True) -> CausalGraph`,
  `structural_hamming_distance(true_directed, est) -> dict`

## causal_or.ops

| Module | Public API |
| --- | --- |
| `lp` | `solve_lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, maximize=True, bland=False, max_iter=500) -> LPResult` |
| `milp` | `branch_and_bound(c, A_ub, b_ub, integrality, maximize=True, bounds=None, max_nodes=20000) -> MILPResult`; `knapsack(values, weights, capacity)`; `knapsack_dp(values, weights, capacity) -> (value, chosen)`; `facility_location(fixed_cost, transport_cost, demand, capacity=None)` |
| `network` | `max_flow(capacity, source, sink) -> MaxFlowResult`; `min_cost_flow(n_nodes, edges, source, sink, required_flow=None, supply=None) -> MinCostFlowResult`; `transportation(costs, supply, demand) -> (cost, shipment)`; `hungarian(cost) -> (total, assignment)` |
| `scheduling` | `spt`, `wspt`, `edd`, `moore_hodgson`, `completion_times`, `single_machine_metrics`, `lpt`, `flowshop_makespan`, `johnson`, `neh`, `flowshop_lower_bound`, `decode_job_sequence`, `job_shop_makespan`, `simulated_annealing_job_shop`, `giffler_thompson`, `random_job_shop_instance`, `validate_job_shop`, `FT06`, `FT06_OPTIMUM` |
| `inventory` | `eoq`, `eoq_total_cost`, `eoq_with_backorders`, `epq`, `newsvendor_critical_fraction`, `newsvendor_cost`, `newsvendor_normal`, `newsvendor_empirical`, `newsvendor_optimal_empirical`, `safety_stock`, `reorder_point`, `SsPolicySolver`, `SsPolicy` |
| `queueing` | `mm1`, `mmc`, `erlang_c`, `mm1k`, `mg1`, `machine_repairman`, `optimal_servers`, `QueueMetrics` |
| `reliability` | `weibull_fit(times, censored=None) -> WeibullFit`, `mtbf`, `residual_life`, `age_replacement_interval`, `block_replacement_interval`, `expected_renewals`, `maintenance_plan_summary` |
| `stochastic` | `value_at_risk`, `cvar`, `cvar_ru`, `mean_cvar_frontier`, `cvar_newsvendor`, `risk_averse_frontier`, `minimax_regret`, `worst_case_expected_value`, `RiskAverseNewsvendorResult` |
| `sim` | `simulate_queue`, `simulate_flowshop`, `simulate_inventory_ss` |

## causal_or.prescriptive

- `allocate_divisible(cate, cost, budget) -> UpliftAllocationResult`
- `allocate_indivisible_greedy(cate, cost, budget) -> UpliftAllocationResult`
- `allocate_indivisible_dp(cate, cost, budget, units_per_cost=1.0) -> UpliftAllocationResult`
- `compare_allocation_policies(cate, cost, budget, treat_all_benefit=None) -> list[dict]`
- `LinearDemandModel(alpha=0.05).fit(price, quantity, controls=None, instrument=None)`
  → `.estimate() -> DemandEstimate` (`.slope`, `.intercept`, `.cov`, `.elasticity(p)`,
  `.quantity(p)`, `.profit(p, mc)`, `.detail`), `.optimal_price(marginal_cost, alpha=None) -> PricingResult`
- `select_maintenance_portfolio(benefit, cost, budget, units_per_cost=None) -> UpliftAllocationResult`
- `schedule_maintenance(benefit, cost, n_periods, budget_per_period, max_per_period=None, units_per_cost=None) -> MaintenanceSchedule`
- `compare_targeting_vs_blanket(benefit, cost, n_periods, budget_per_period, n_random_draws=200, seed=0) -> dict`

## causal_or.datasets

`Dataset` fields: `name, frame, treatment, outcome, covariates, truth, description, instrument`;
methods `as_arrays() -> (X, T, y)` and `summary()`.

Generators: `factory_energy`, `maintenance_uplift`, `pricing_iv`, `line_yield_did`,
`threshold_rdd`, `synthetic_control_panel`, `demand_series`, `machine_failures`,
`load(name, **kwargs)`, `GENERATORS`, `sc_panel_matrix(ds)`.

## causal_or.eval

- Metrics: `ate_error`, `absolute_error`, `pehe`, `policy_value_from_cate`, `policy_regret`,
  `coverage`, `interval_width`, `summarize_estimates`
- Benchmarks: `estimator_registry()`, `benchmark_causal(n_rep=5, n=2500, seed=0, datasets=...)`,
  `benchmark_or(seed=0)`, `benchmark_prescriptive(seed=0)`,
  `run_all_benchmarks(out_dir=None, seed=0, write_markdown=None)`, `to_markdown(results)`

## causal_or.report

- `build_dashboard(results, title="CausalOR Command Center") -> str`
- `write_dashboard(results, out_path, title=...) -> str`
- `load_results(results_dir) -> dict`

## Command line

```
causal-or info
causal-or estimate --dataset factory_energy --method aipw --refute [--json]
causal-or optimize --problem {eoq,newsvendor,knapsack,pricing,maintenance} [...]
causal-or schedule --instance ft06 --iters 6000 [--method sa|gt] [--flowshop]
causal-or benchmark --suite {causal,or,prescriptive,all} [--out DIR] [--markdown FILE]
causal-or dashboard --results benchmarks/results --out docs/dashboard.html
causal-or demo
```
