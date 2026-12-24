# Roadmap

This file records what is intentionally in scope for the 1.0 line and what is left for
later. For what already exists see [CHANGELOG.md](CHANGELOG.md) and [docs/api.md](docs/api.md).

## Delivered through 1.5

- **1.0** — causal core (IPW, matching, regression adjustment, meta-learners, AIPW, DML,
  DiD 2x2/TWFE/event study, IV/2SLS, RDD, synthetic control, uplift, policy value,
  sensitivity, refutations, diagnostics, PC), OR core (simplex LP, B&B MILP, networks,
  scheduling, inventory, queueing, reliability, risk, simulation), prescriptive layer,
  metrics, benchmarks, dashboard, CLI, docs.
- **1.1** — survival analysis (KM, log-rank, Cox PH, RMST), meta-analysis, power/design
  with cluster and CUPED, mediation, GPS dose-response, Callaway-Sant'Anna staggered DiD.
- **1.2** — forecasting (SES, Holt, Holt-Winters, Croston, backtesting), lot sizing
  (Wagner-Whitin etc.), MRP, packing/cutting stock, CPM/PERT/crashing, TSP/VRP, facility
  location, MDPs.
- **1.3** — SPC charts, Nelson rules, process capability, acceptance sampling, DOE
  (factorial, fractional, CCD, RSM), Crow-AMSAA / Laplace / Duane reliability growth.
- **1.4** — integration: 20-check extended benchmark, seven new CLI commands, dashboard
  section 4, examples 09–15.
- **1.5** — documentation release: math notes for the new layers, API reference update,
  tutorials 07–09, README and roadmap refresh.

## Explicitly out of scope (documented limitations, not bugs)

- **Large-scale optimisation.** Dense simplex and DFS branch-and-bound are teaching-grade;
  there is no cut generation, no interior point method, no warm starts. Use HiGHS/Gurobi
  for real-scale models.
- **General causal graphs with latent variables.** The PC algorithm assumes causal
  sufficiency and linear-Gaussian tests; FCI/RFCI and non-Gaussian CI tests are not
  implemented.
- **Time-series causal inference.** No synthetic DiD, no synthetic control with staggered
  adoption, no Toda-Yamamoto/Granger machinery.
- **Real datasets.** Only synthetic generators ship; loading your own CSV is one line of
  pandas but no data adapters are provided.

## Possible next steps

- Honest causal forest / kernel DML as first-class estimators (the `experiment/gp-dml`
  branch shows a 36x RMSE improvement over linear ridge nuisances on a nonlinear PLR DGP;
  `experiment/causal-forest` records why the naive prototype underperformed).
- Bayesian optimisation for process set-points (`experiment/bayesopt-setpoints`) and
  column generation for large cutting-stock instances (`experiment/column-generation`).
- Dynamic scheduling with learning (`experiment/rl-scheduling` beats SPT but not WSPT on
  the prototype queue; needs state-dependent control to be interesting).
- Sun–Abraham interaction-weighted estimator; Oster delta; generalised Rosenbaum bounds.
- Sensitivity analysis beyond the sign-test bounds; partial identification.
- Optional plotting helpers (`viz` extra) for love plots, Qini curves, OC curves and
  control charts.
- Packaging: publish to PyPI, pre-commit hooks, type checking in CI.

## Versioning

Semantic versioning. Breaking API changes only at major versions; the 0.x series may
change function signatures with a changelog note. Every release is tagged on `main` with
annotated notes in `docs/releases/`.
