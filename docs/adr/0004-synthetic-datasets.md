# ADR 0004 — Synthetic datasets with known ground truth are first-class

- Status: accepted
- Date: 2026-12-24

## Context

Causal estimators and prescriptive policies can only be tested meaningfully if the true
effect is known. Public benchmarks (Lalonde, IHDP, ACIC) are useful but obscure the data
generating process and do not resemble plant operations data. Unit tests also need small,
fast, reproducible fixtures.

## Decision

Ship eight generators in `causal_or.datasets`, each returning a `Dataset` dataclass with
the frame, column roles and a `truth` dict:

| Dataset | Identification problem | Truth keys |
| --- | --- | --- |
| `factory_energy` | confounding + heterogeneous effects | `ate`, `att`, `cate`, `propensity`, `naive_diff` |
| `maintenance_uplift` | observational programme with uplift | `ate`, `att`, `cate`, `propensity` |
| `pricing_iv` | endogenous price, cost-shock instrument | `price_coef`, `endogeneity`, `optimal_price` |
| `line_yield_did` | two-group panel DiD | `att`, `first_treat` |
| `threshold_rdd` | sharp RD at efficiency score cutoff | `tau`, `cutoff` |
| `synthetic_control_panel` | single treated unit, donor pool | `att`, `n_pre`, `n_donors` |
| `demand_series` | trend + weekly/annual seasonality + promo | `mean`, `promo_lift`, `noise_sd` |
| `machine_failures` | right-censored Weibull lifetimes | `beta`, `eta`, `mttf`, `censoring_rate` |

All generators accept `n` and `seed`, so tests use small sizes and benchmarks use larger
ones. Truths are asserted in tests (for example AIPW recovers the ATE, 2SLS recovers
-1.8 while OLS is attenuated toward zero).

## Consequences

- Tests assert statistical properties (bias, coverage, sign of bias) instead of golden
  numbers, which keeps them robust to implementation refactors.
- A user who breaks an estimator will see it on the same datasets as the CI.
- The DGPs are deliberately simple (linear, Gaussian) so that failures point to the
  estimator, not the data. Realistically messy data is left to the user.
