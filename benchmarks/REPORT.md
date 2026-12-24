# causal-or benchmark report

- version: `1.0.0rc1`
- generated: 2026-12-24T11:33:35Z
- seed: `0`
- total runtime: 1.7975 s

## 1. Causal estimators (bias, RMSE, CI coverage)

| dataset | estimator | bias | rmse | coverage | mean_ci_width | mean_runtime_ms |
|---|---|---|---|---|---|---|
| factory_energy | naive | 3.2050 | 3.2095 | 0.0000 | 0.8653 | 0.1162 |
| factory_energy | ipw_hajek | 0.0109 | 0.1666 | 1.0000 | 1.1547 | 1.5308 |
| factory_energy | aipw | -0.0134 | 0.0845 | 0.8000 | 0.2945 | 1.8139 |
| factory_energy | aipw_crossfit | -0.0122 | 0.0726 | 1.0000 | 0.2976 | 4.2758 |
| factory_energy | regression_adjustment | -0.0856 | 0.1117 | 0.8000 | 0.2944 | 0.4528 |
| factory_energy | t_learner | 0.0011 | 0.0704 | 0.8000 | 0.1238 | 0.4754 |
| factory_energy | x_learner | -0.0029 | 0.0706 | 0.8000 | 0.1236 | 1.6430 |
| factory_energy | dml_plr | -0.0887 | 0.1078 | 0.8000 | 0.2847 | 1.5841 |
| maintenance_uplift | naive | 1.6867 | 1.6895 | 0.0000 | 0.9390 | 0.1107 |
| maintenance_uplift | ipw_hajek | 0.1178 | 0.1450 | 1.0000 | 1.2024 | 1.4896 |
| maintenance_uplift | aipw | 0.0368 | 0.0687 | 0.8000 | 0.2225 | 1.7487 |
| maintenance_uplift | aipw_crossfit | 0.0249 | 0.0600 | 1.0000 | 0.2323 | 4.4277 |
| maintenance_uplift | regression_adjustment | 0.2602 | 0.2632 | 0.0000 | 0.2172 | 0.4472 |
| maintenance_uplift | t_learner | 0.0381 | 0.0651 | 0.6000 | 0.1036 | 0.4704 |
| maintenance_uplift | x_learner | 0.0366 | 0.0643 | 0.6000 | 0.1037 | 1.6915 |
| maintenance_uplift | dml_plr | 0.2587 | 0.2622 | 0.0000 | 0.2064 | 1.5827 |

## 2. Operations research solvers

| model | metric | value | reference | gap | runtime_ms | instances |
|---|---|---|---|---|---|---|
| simplex-lp | max_objective_gap_vs_scipy | 0.0000 | 0.0000 | 0.0000 | 0.2918 | 25 |
| branch-and-bound-knapsack | max_opt_gap_vs_dp | 0.0000 | 0.0000 | 0.0000 | - | 10 |
| job-shop-sa(FT06) | mean_makespan | 55.0000 | 55.0000 | 0.0000 | 135.0095 | 3 |
| flow-shop-NEH(10x5) | mean_gap_to_lower_bound | 0.0549 | 0.0000 | 0.0549 | 1.2628 | 5 |
| johnson-2machine | optimality_violations | 0.0000 | 0.0000 | 0.0000 | - | 6 |
| mmc-simulation(2,1.5,3) | rel_error_Wq | 0.0120 | 0.0000 | 0.0120 | - | 1 |
| inventory-(s,S)-DP | cost_improvement_over_best_stationary | 6.6657 | 0.0000 | 0.0000 | - | 1 |
| inventory-simulation | rel_error_mean_cost_vs_stationary_DP | 0.0191 | 0.0000 | 0.0191 | - | 1 |
| weibull-mle(censored) | abs_error_beta | 0.0468 | 0.0000 | 0.0468 | - | 1 |
| machine-repairman | sanity_availability | 0.9505 | 1.0000 | 0.0000 | - | 1 |

## 3. Prescriptive value

| study | policy | pehe | qini | benefit | price | lift_vs_random |
|---|---|---|---|---|---|---|
| maintenance_targeting | causal_t_learner | 0.0913 | 347.3524 | 450.9509 | - | 3.6561 |
| maintenance_targeting | blanket | - | - | 100.7432 | - | 0.0402 |
| maintenance_targeting | oracle_cate | 0.0000 | - | 449.7902 | - | 3.6441 |
| maintenance_targeting | causal_x_learner | 0.0907 | 344.9738 | 439.5105 | - | 3.5724 |
| maintenance_targeting | blanket | - | - | 93.9286 | - | -0.0228 |
| maintenance_targeting | oracle_cate | 0.0000 | - | 449.4083 | - | 3.6754 |
| pricing | ols_no_controls | - | - | - | 44.4786 | - |
| pricing | ols_controls | - | - | - | 42.7735 | - |
| pricing | iv_controls | - | - | - | 38.2598 | - |
| allocation | knapsack_dp_vs_greedy | - | - | 276.8319 | - | 0.0012 |
