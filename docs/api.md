# API reference (overview)

Public surface of `causal_or` 1.5.1. Every symbol is importable from its module; the most
common ones are re-exported from `causal_or.causal`, `causal_or.ops`,
`causal_or.prescriptive`, `causal_or.datasets`, `causal_or.eval` and `causal_or.report`.

## causal_or.causal

### Core (`base.py`)

| Symbol | Description |
| --- | --- |
| `CausalEstimate(estimand, estimate, method, se=None, alpha=0.05, n=None, detail={})` | Result object: `z`, `p_value`, `ci`, `ci_low`, `ci_high`, `significant`, `summary()`, `to_dict()` |
| `bootstrap_se(statistic, n, n_boot=200, seed=0, alpha=0.05)` | Generic bootstrap SE |
| `check_inputs(X, T, y, require_binary=True)`, `as_2d(X)`, `add_intercept(X)` | Validation and shape helpers |

### Estimators

All follow `est = Cls(...); est.fit(X, T, y); est.estimate() -> CausalEstimate` (except
where a different `fit` signature is noted) and expose `summary()`.

| Class | Key arguments | Estimand | Method string |
| --- | --- | --- | --- |
| `PropensityModel` | `max_iter=100, tol=1e-9, ridge=1e-8` | — | `fit(X,T).predict_proba(X)` |
| `IPWEstimator` | `estimand="ATE"|"ATT", trim=0.01, normalize=True` | ATE/ATT | `ipw-hajek-*`, `ipw-ht-*` |
| `NearestNeighborMatching` | `k=1, caliper=0.2, metric="propensity"|"mahalanobis", replace=True, n_boot=200, seed=0` | ATT | `nn-matching-*` |
| `RegressionAdjustment` | `interactions=False` | ATE | `regression-adjustment[-interacted]` |
| `TLearner` / `SLearner` / `XLearner` | `model=None` (ridge), `"ols"`, sklearn estimator | ATE + `predict_cate(X)` | `t-learner`, `s-learner`, `x-learner` |
| `AIPWEstimator` | `estimand, outcome_model=None, trim=0.01, n_folds=0` | ATE/ATT | `aipw`, `aipw-crossfit` |
| `DoubleMLPLR` | `model=None, n_folds=5, clip=None, seed=0` | ATE (continuous `T` allowed) | `dml-plr` |
| `DiD2x2` | `fit(y, T, post)` | ATT | `did-2x2` |
| `TwoWayFixedEffects` | `fit(y, unit, time, treat)` | ATT | `twfe-did` |
| `IV2SLS` | `fit(X, T, y, Z)` (`X` may be `None`) | LATE | `2sls` |
| `LocalLinearRDD` | `cutoff=0.0, bandwidth=None, kernel="triangular"` (`fit(x, y)`) | RD jump | `RDResult` |
| `SyntheticControl` | `n_pre, placebo=True` (`fit(Y[, donor_names])`) | ATT | `SyntheticControlResult` |
| `UpliftModel` | `learner="t"|"x"|"s", model=None` | — | `fit`, `score(X)`, `evaluate(X,T,y)` |
| `CoxPH` / `cox_ph(X, time, event, alpha=0.05, names=None)` | `max_iter=100, tol=1e-8` | hazard ratios | `CoxResult` |
| `CallawaySantAnna` | `alpha=0.05, n_boot=100, seed=0, min_units=3` (`fit(y, unit, time, first_treat)`) | ATT(g,t) | `StaggeredResult` |
| `MediationAnalysis` | `n_boot=200, seed=0, alpha=0.05, interaction=False` (`fit(T, M, y, X=None)`) | NDE / NIE | `MediationResult` |
| `GPSDoseResponse` | `alpha=0.05, clip=None, t_degree=1, interactions=True` (`fit(X, T, y, grid=None)`) | dose-response curve | `DoseResponseResult` |

### Functions and diagnostics

- `naive_difference(T, y)`, `wald_iv_estimate(y, T, Z)`
- `event_study(y, unit, time, first_treat, ref=-1, alpha=0.05) -> EventStudyResult`
- `overlap_summary(e, T)`, `clip_propensity(e, lo, hi)`, `effective_sample_size(w)`
- RDD: `bandwidth_loocv`, `local_linear_at`, `kernel_weights`, `density_balance_test`
- Uplift: `qini_curve`, `auuc`, `random_auuc`, `qini_coefficient`, `uplift_at_k`,
  `evaluate_policy`, `best_threshold`
- Sensitivity: `e_value_rr`, `e_value_standardized`, `rosenbaum_bounds`,
  `minimum_detectable_bias`
- Refutation: `refute_placebo_treatment`, `refute_placebo_outcome`,
  `refute_random_confounder`, `refute_subset`, `run_refutations`, `summarize_refutations`
- Diagnostics: `standardized_mean_difference`, `smd_table`, `balance_summary`,
  `weighted_smd_table`, `overlap_histogram`
- Discovery: `partial_correlation`, `pc_algorithm`, `structural_hamming_distance`
- Survival: `kaplan_meier -> KaplanMeierResult` (`.evaluate(t)`, `.median`),
  `nelson_aalen`, `logrank_test`, `rmst(time, event, tau)`,
  `rmst_difference(time, event, group, tau)`
- Meta: `pool_effects(effects, ses=None, variances=None, method="fixed"|"random")`,
  `leave_one_out`, `egger_test`, `risk_ratio_2x2`, `odds_ratio_2x2`, `cohens_d_from_means`
- Power: `sample_size_means`, `power_means`, `mde_means`, `sample_size_proportions`,
  `power_proportions`, `cluster_design_effect`, `sample_size_cluster`,
  `cuped_variance_reduction`, `cuped_ate`

## causal_or.ops

| Module | Public API |
| --- | --- |
| `lp` | `solve_lp(c, A_ub, b_ub, A_eq, b_eq, maximize=True, bland=False, max_iter=500) -> LPResult` |
| `milp` | `branch_and_bound`, `knapsack`, `knapsack_dp`, `facility_location` |
| `network` | `max_flow`, `min_cost_flow`, `transportation`, `hungarian` |
| `scheduling` | `spt`, `wspt`, `edd`, `moore_hodgson`, `completion_times`, `single_machine_metrics`, `lpt`, `flowshop_makespan`, `johnson`, `neh`, `flowshop_lower_bound`, `decode_job_sequence`, `job_shop_makespan`, `simulated_annealing_job_shop`, `giffler_thompson`, `random_job_shop_instance`, `validate_job_shop`, `FT06`, `FT06_OPTIMUM` |
| `inventory` | `eoq`, `eoq_total_cost`, `eoq_with_backorders`, `epq`, `newsvendor_critical_fraction`, `newsvendor_cost`, `newsvendor_normal`, `newsvendor_empirical`, `newsvendor_optimal_empirical`, `safety_stock`, `reorder_point`, `SsPolicySolver`, `SsPolicy` |
| `queueing` | `mm1`, `mmc`, `erlang_c`, `mm1k`, `mg1`, `machine_repairman`, `optimal_servers`, `QueueMetrics` |
| `reliability` | `weibull_fit -> WeibullFit`, `mtbf`, `residual_life`, `age_replacement_interval`, `block_replacement_interval`, `expected_renewals`, `maintenance_plan_summary` |
| `reliability_growth` | `crow_amsaa(times, test_end=None, alpha=0.05) -> CrowAmsaaResult` (`.beta`, `.lam`, `.beta_ci_low/high`, `.intensity_at_end`, `.mtbf_at_end`, `.expected_failures(t)`, `.expected_mtbf(t)`), `projected_failures`, `projected_mtbf`, `laplace_test`, `duane` |
| `stochastic` | `value_at_risk`, `cvar`, `cvar_ru`, `mean_cvar_frontier`, `cvar_newsvendor`, `risk_averse_frontier`, `minimax_regret`, `worst_case_expected_value` |
| `sim` | `simulate_queue`, `simulate_flowshop`, `simulate_inventory_ss` |
| `forecast` | `ses`, `holt`, `holt_winters`, `seasonal_naive`, `moving_average`, `croston(sba=False)` → `ForecastResult`; `mae`, `rmse`, `bias`, `mape`, `mase`, `error_summary`, `rolling_origin_eval`, `compare_forecasters` |
| `lotsizing` | `wagner_whitin`, `silver_meal`, `least_unit_cost`, `lot_for_lot`, `brute_force_lot_sizing` → `LotSizingResult` |
| `mrp` | `MRP(bom, lead_time, lot_policy="lot_for_lot"|"fixed", lot_size=None, item_policy=None)`, `.plan(gross_requirements, on_hand=None, scheduled_receipts=None, safety_stock=None, horizon=None) -> MRPResult`, `low_level_codes(bom)` |
| `packing` | `first_fit_decreasing`, `best_fit_decreasing`, `bin_packing_exact`, `bin_packing_lower_bound`, `cut_stock` |
| `project` | `cpm(activities) -> ProjectResult`, `pert_estimate(activities, deadline=None)`, `crash_project(activities, crash_limits, target_duration) -> CrashingResult` |
| `routing` | `distance_matrix`, `path_length`, `nearest_neighbour_tour`, `two_opt`, `held_karp_exact`, `mst_lower_bound`, `solve_tsp(points_or_matrix, method="nn"|"nn_2opt"|"exact")`, `clarke_wright_savings`, `sweep_algorithm`, `singleton_routes_distance` |
| `location` | `geometric_median(points, weights=None) -> LocationResult`, `k_median(points, k, demands=None, n_init=10, seed=0) -> KMedianResult`, `p_median_exact(points, demands, k)` |
| `mdp` | `MDP(transitions, rewards, gamma=0.95)`: `.value_iteration()`, `.policy_iteration()`, `.evaluate_policy(policy)`, `.q_values(V)`, `.solve(method="vi"|"pi")` → `MDPResult` |
| `spc` | `SHEWHART_CONSTANTS`, `xbar_r_chart(subgroups) -> {"xbar", "r"}`, `p_chart`, `c_chart`, `u_chart`, `ewma_chart`, `cusum_chart -> CusumResult`, `nelson_rules(x, center=None, sigma=None)`, `process_capability(data, lsl, usl, sigma_within=None) -> CapabilityResult` |
| `sampling` | `oc_curve`, `acceptance_probability`, `single_sampling_risks`, `average_outgoing_quality`, `aoql`, `average_total_inspection`, `find_single_sampling_plan` |
| `doe` | `full_factorial`, `fractional_factorial(base_factors, defining_words)`, `alias_structure`, `central_composite_design(k, alpha="rotatable"|"face"|float, n_center=4)`, `analyze_factorial(design, y)`, `response_surface(design, y)` → `DOEResult` |

## causal_or.prescriptive

- `allocate_divisible`, `allocate_indivisible_greedy`, `allocate_indivisible_dp`,
  `compare_allocation_policies`
- `LinearDemandModel(alpha=0.05).fit(price, quantity, controls=None, instrument=None)` →
  `.estimate() -> DemandEstimate`, `.optimal_price(marginal_cost, alpha=None) -> PricingResult`
- `select_maintenance_portfolio`, `schedule_maintenance`,
  `compare_targeting_vs_blanket`

## causal_or.datasets

`Dataset(name, frame, treatment, outcome, covariates, truth, description, instrument)`
with `as_arrays() -> (X, T, y)` and `summary()`.

Generators (11): `factory_energy`, `maintenance_uplift`, `pricing_iv`, `line_yield_did`,
`threshold_rdd`, `synthetic_control_panel`, `demand_series`, `machine_failures`,
`staggered_rollout`, `treated_failures`, `intermittent_demand`; registry `GENERATORS`,
`load(name, **kwargs)`, `sc_panel_matrix(ds)`.

## causal_or.eval

- Metrics: `ate_error`, `absolute_error`, `pehe`, `policy_value_from_cate`,
  `policy_regret`, `coverage`, `interval_width`, `summarize_estimates`
- Benchmarks: `estimator_registry()`, `benchmark_causal(n_rep=5, n=2500, seed=0)`,
  `benchmark_or(seed=0)`, `benchmark_prescriptive(seed=0)`, `benchmark_extended(seed=0)`,
  `run_all_benchmarks(out_dir=None, seed=0, write_markdown=None)`, `to_markdown(results)`

## causal_or.report

- `build_dashboard(results, title="CausalOR Command Center") -> str`
- `write_dashboard(results, out_path, title=...) -> str`
- `load_results(results_dir) -> dict` (reads `causal.json`, `or.json`,
  `prescriptive.json`, `extended.json`, `summary.json`)

## Command line

```
causal-or info
causal-or estimate --dataset factory_energy --method aipw --refute [--json]
causal-or optimize --problem {eoq,newsvendor,knapsack,pricing,maintenance} [...]
causal-or schedule --instance ft06 --iters 6000 [--method sa|gt] [--flowshop]
causal-or survival --method {cox,rmst,logrank} [--n 800] [--tau 300]
causal-or forecast --dataset {demand_series,intermittent_demand} [--method ...] [--window 120 --horizon 7]
causal-or project [--deadline 10] [--target 8]
causal-or mrp
causal-or spc [--shift 2.0] [--subgroups 30 --n 5 --lsl 7 --usl 13]
causal-or doe
causal-or meta
causal-or benchmark --suite {causal,or,prescriptive,all} [--out DIR] [--markdown FILE]
causal-or dashboard --results benchmarks/results --out docs/dashboard.html
causal-or demo
```
