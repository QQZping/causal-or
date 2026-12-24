# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.5.2] - 2026-12-24

### Fixed
- The tag-triggered release workflow failed for three reasons: it installed `.[viz]`
  (missing `statsmodels` for the test step), injected multi-line release notes through
  shell interpolation (`--notes "${{ steps... }}"`), which broke on backticks and
  parentheses in the Markdown, and was not idempotent when a release already existed.
  It now installs `.[viz,dev]`, passes notes via `--notes-file`, and either creates the
  release or updates assets/notes if it exists. Verified end to end by this tag.
- README badge/status and API version strings bumped to 1.5.2; benchmark artefacts and
  the dashboard regenerated.

## [1.5.1] - 2026-12-24

### Fixed
- CI failed on Python 3.10-3.13 because four survival tests imported `statsmodels` as an
  independent reference while the package only installed `.[viz]` (statsmodels was
  present on the development machine but not declared). `statsmodels>=0.14` is now part
  of the `dev` extra, CI installs `.[viz,dev]`, and the reference tests are guarded with
  `skipUnless` so a minimal install still runs the full suite (4 skips instead of errors).
- README badge and CHANGELOG link for the footer refreshed; benchmark artefacts and the
  dashboard regenerated with version 1.5.1.

## [1.5.0] - 2026-12-24

### Added
- `docs/math/causal-extended.md`, `docs/math/planning-logistics.md`,
  `docs/math/quality-doe.md`: derivations, invariants and references for the 1.1-1.3
  modules (survival, meta-analysis, power, mediation, GPS, staggered DiD, forecasting,
  lot sizing, MRP, packing, PERT/crashing, routing, location, MDP, SPC, sampling, DOE,
  reliability growth).
- `docs/tutorials/07-extended-causal.md`, `08-planning-and-logistics.md`,
  `09-quality-and-doe.md`: guided walkthroughs with runnable snippets.
- `docs/api.md` rewritten for the full 1.5 surface (estimators, ops modules, CLI).
- README rewritten: complete feature overview, extended benchmark highlights, updated
  repository map, documentation index, expanded limitations; ROADMAP and architecture
  module map refreshed.
- Benchmark artefacts regenerated with version 1.5.0 (`extended.json` included in
  `benchmarks/results/`, section 4 in `benchmarks/REPORT.md`, new dashboard).

### Notes
- Experiment branches (not merged, not part of the package API):
  `experiment/bayesopt-setpoints` (GP + expected improvement reaches 9.15 vs 7.28 for
  random search on a 4-D noisy quadratic; multimodal narrow peaks remain a failure mode)
  and `experiment/column-generation` (Gilmore-Gomory cutting stock: LP bound 50.68,
  FFD 52 bars, naive rounding 55).

## [1.4.0] - 2026-12-24

### Added
- `causal_or.eval.benchmark.benchmark_extended`: 20 verification rows covering Cox PH
  hazard ratio recovery, RMST difference, meta-analysis pooling, empirical power
  calibration, mediation, GPS dose-response, staggered DiD, forecast backtest vs seasonal
  naive, Wagner-Whitin vs brute force, MRP inventory identity, FFD packing gap, crashing
  target accuracy, 2-opt TSP gap to Held-Karp, Clarke-Wright savings, geometric median
  vs scipy, MDP value vs policy iteration, CUSUM shift detection delay, process
  capability recovery, factorial coefficient recovery and Crow-AMSAA beta recovery.
- CLI subcommands: `survival`, `forecast`, `project`, `mrp`, `spc`, `doe`, `meta`.
- Dashboard section "Extended studies" with PASS/FAIL table, plus KPI cards for extended
  checks and forecast RMSE ratio; `load_results` includes `extended.json`.
- Examples 09-15 (survival trial, forecast backtest, project crashing, MRP explosion,
  SPC quality, DOE factorial, meta-analysis).
- 9 new tests (CLI, benchmark and dashboard coverage).

## [1.3.0] - 2026-12-24

### Added
- `causal_or.ops.spc`: Shewhart constants table, X-bar and R charts, p / c / u charts,
  EWMA with time-varying limits, tabular CUSUM, Nelson rules (1-6) and process
  capability / performance indices Cp, Cpk, Pp, Ppk (1-D moving range or subgroup sigma).
- `causal_or.ops.sampling`: OC curve, acceptance probability, producer and consumer
  risk, AOQ, AOQL, average total inspection and minimal single sampling plan search.
- `causal_or.ops.doe`: two-level full factorial, fractional factorial from generator
  words with defining relation, resolution and alias structure, central composite
  designs (rotatable / face-centred / custom alpha), factorial effect analysis and
  quadratic response-surface fitting.
- `causal_or.ops.reliability_growth`: Crow-AMSAA power-law NHPP MLE (time- and
  failure-terminated) with chi-square interval for beta, trend intensity / MTBF and
  failure projections, Laplace trend test and Duane regression.
- 37 new tests.

## [1.2.0] - 2026-12-24

### Added
- `causal_or.ops.forecast`: SES, Holt, Holt-Winters (additive and multiplicative),
  seasonal naive, moving average, Croston and Syntetos-Boylan SBA; MAE, RMSE, bias,
  MAPE, MASE; rolling-origin evaluation and forecaster comparison.
- `causal_or.ops.lotsizing`: exact Wagner-Whitin dynamic programme, Silver-Meal,
  least-unit-cost and lot-for-lot heuristics, brute-force reference for small horizons.
- `causal_or.ops.mrp`: low-level codes, multi-level BOM explosion, time-phased netting,
  safety stock, scheduled receipts, lot-for-lot and fixed lot sizing, past-due
  exceptions.
- `causal_or.ops.packing`: first-fit and best-fit decreasing, lower bound, exact
  branch-and-bound bin packing, 1-D cutting stock with kerf.
- `causal_or.ops.project`: CPM with total/free float and critical path, PERT
  three-point analysis with deadline probability, LP time-cost crashing.
- `causal_or.ops.routing`: Euclidean distances, nearest neighbour, 2-opt, Held-Karp
  exact TSP, MST lower bound, Clarke-Wright savings and sweep VRP.
- `causal_or.ops.location`: Weiszfeld geometric median, continuous k-median,
  exact discrete p-median enumeration.
- `causal_or.ops.mdp`: discounted MDP value iteration, policy iteration and exact
  policy evaluation.
- Dataset `intermittent_demand`; 66 new tests.

## [1.1.0] - 2026-12-24

### Added
- `causal_or.causal.survival`: Kaplan-Meier with Greenwood variance and log-log bands,
  Nelson-Aalen, K-group log-rank test, restricted mean survival time with Greenwood-based
  variance and RMST difference, Cox proportional hazards (Breslow ties, Newton-Raphson,
  concordance index), validated against statsmodels `SurvfuncRight`/`survdiff`/`PHReg`.
- `causal_or.causal.meta`: fixed-effect and DerSimonian-Laird random-effects pooling,
  Q / I2 / tau2, leave-one-out influence, Egger's regression test, risk ratio and odds
  ratio from 2x2 tables with Haldane correction, Cohen's d / Hedges' g.
- `causal_or.causal.power`: sample size and power for means and proportions (unequal
  allocation and one-sided tests), minimum detectable effect, cluster design effect and
  cluster trial sizing, CUPED variance reduction and adjusted ATE.
- `causal_or.causal.mediation`: natural direct/indirect effects and proportion mediated
  with optional exposure-mediator interaction and bootstrap confidence intervals.
- `causal_or.causal.dose_response`: generalized propensity score augmented-IPW
  dose-response curve with polynomial outcome model and summary slope.
- `causal_or.causal.staggered`: Callaway-Sant'Anna group-time ATT(g,t), event-study
  aggregation and unit-level cluster bootstrap (not-yet-treated controls).
- Datasets: `staggered_rollout` (dynamic staggered adoption panel) and
  `treated_failures` (randomised time-to-failure trial).
- 53 new tests, including cross-checks against statsmodels survival routines.

## [1.0.0] - 2026-12-24

### Stable release

`causal-or` 1.0.0 is the first stable release: the public API described in `docs/api.md` is
frozen for the 1.x line (additive changes only until 2.0). It consolidates the incremental
0.1 - 0.9.1 releases into one coherent toolkit for industrial causal decision-making.

### Included

- **Causal inference** (`causal_or.causal`): logistic propensity model, IPW (ATE/ATT,
  Hajek or Horvitz-Thompson, influence-function SE), nearest-neighbour matching,
  regression adjustment with interactions and delta-method SE, T/S/X-learners, cross-fitted
  AIPW (ATE/ATT), double/debiased ML partially linear model, 2x2 DiD, TWFE and dynamic
  event study with pre-trend Wald test, 2SLS with weak-instrument diagnostics, local linear
  RDD with LOOCV bandwidth and density-bunching test, synthetic control with placebo
  inference, Qini/AUUC/uplift@k, AIPW policy value, E-values, Rosenbaum bounds and minimum
  detectable bias, permutation/confounder/subset refutations, balance and overlap
  diagnostics, PC structure discovery with Meek rules and SHD.
- **Operations research** (`causal_or.ops`): two-phase simplex LP with Bland fallback and
  duals, branch-and-bound MILP with knapsack (B&B and exact DP) and facility location,
  Edmonds-Karp max flow, SSP min-cost flow, transportation, Hungarian assignment,
  single-machine rules (SPT, WSPT, EDD, Moore-Hodgson), LPT, Johnson, NEH, job-shop
  simulated annealing and Giffler-Thompson on FT06, EOQ/EPQ/backorder models, newsvendor
  (normal and empirical), safety stock, finite-horizon (s,S) backward induction, M/M/1,
  M/M/c with Erlang C, M/M/1/K, M/G/1, machine repairman, optimal staffing, censored
  Weibull MLE, residual life, renewal function, age and block replacement intervals,
  VaR/CVaR, CVaR newsvendor LP, minimax regret, worst-case CVaR, discrete-event
  simulators for queues, flow shops with breakdowns and (s,S) inventory.
- **Prescriptive layer** (`causal_or.prescriptive`): fractional knapsack, exact 0-1
  knapsack DP and greedy uplift allocation with policy comparison, causal demand
  estimation by OLS/2SLS with delta-method optimal pricing and confidence intervals,
  budgeted maintenance portfolio selection and multi-period scheduling with per-period
  budget and headcount caps, targeting-vs-blanket comparison.
- **Data, evaluation and reporting**: eight confounded synthetic datasets with ground
  truth, metrics (ATE error, PEHE, policy regret, coverage), three benchmark suites with
  JSON results and Markdown report, self-contained HTML dashboard, full CLI, 8 runnable
  examples, tutorials, math notes, ADRs and release notes.

### Quality gates at 1.0.0

- 289 unit tests (unittest) validated against analytic formulas, brute-force enumeration,
  exact dynamic programmes, scipy/HiGHS, closed-form queueing and simulation;
- CI test matrix on Python 3.10-3.13 plus benchmark/dashboard smoke job and tag-triggered
  release workflow;
- every benchmark number reproducible with a fixed seed; version, timestamp, seed and
  runtime recorded in the artefacts;
- documented limitations (identifying assumptions, teaching-grade solver scale, synthetic
  data) in README and ADRs.

### Fixed since 0.9.0

- synthetic control placebo donor pools no longer include the treated unit (0.9.1).

## [1.0.0-rc.1] - 2026-12-24

### Changed
- Release candidate for 1.0.0: version metadata frozen at `1.0.0rc1`; no functional
  changes relative to 0.9.1. Benchmark artefacts, the Markdown report and the dashboard
  were regenerated with the release-candidate version string.

## [0.9.1] - 2026-12-24

### Fixed
- `SyntheticControl` placebo test fitted each pseudo-treated donor using a pool that
  still contained the truly treated unit. Because the treated series is a synthetic
  combination of donors, every placebo was reconstructed almost perfectly and its RMSPE
  ratio collapsed onto the treated unit's ratio (e.g. p = 0.65 for a strong effect).
  Placebos now use the actual donor columns only: the same data gives p = 0.0 for a real
  effect and p = 1.0 for a null effect. Added a regression test covering both cases and
  refreshed benchmark artefacts/dashboard for the new version string.

## [0.9.0] - 2026-12-24

### Added
- `causal_or.report`: self-contained HTML dashboard (KPI cards, leaderboard bars, solver
  verification cards, inline SVG targeting chart, pricing/allocation tables) and
  `load_results`; `scripts/build_dashboard.py`; `dashboard` CLI subcommand.
- Documentation: `docs/architecture.md`, `docs/api.md`, math notes under `docs/math/`
  (causal inference, optimization, scheduling, inventory/queueing, reliability/stochastic,
  prescriptive), ADRs 0001-0006, tutorials 01-06, release notes per version.
- Examples: 8 runnable scripts under `examples/`, executed by `tests/test_examples.py`.
- README rewritten (architecture, benchmark highlights, limitations), `CONTRIBUTING.md`,
  `ROADMAP.md`, `docs/dashboard.html`.
- CI: GitHub Actions test matrix (Python 3.10-3.13), benchmark/dashboard smoke job and a
  tag-triggered release workflow.

### Changed
- `docs/api.md` documents the full public surface; the ops subpackage naming rationale is
  recorded in ADR 0002.

## [0.8.0] - 2026-12-24

### Added
- `causal_or.eval.metrics`: ATE error, PEHE, policy value / regret, CI coverage,
  interval width and replication summaries.
- `causal_or.eval.benchmark`: causal estimator comparison across confounded datasets
  (bias, RMSE, CI coverage, runtime), OR solver validation against independent
  references (scipy, exact DP, brute force, analytics, simulation), prescriptive value
  study (targeting vs blanket, OLS vs IV pricing, knapsack DP vs greedy), JSON +
  Markdown report rendering.
- Command line interface `causal-or`: `info`, `estimate` (all estimators, optional
  refutation battery, JSON output), `optimize` (EOQ, newsvendor, knapsack, pricing,
  maintenance), `schedule` (SA / Giffler-Thompson on FT06 and random instances),
  `benchmark` and `demo`.
- `scripts/run_benchmarks.py`, `benchmarks/REPORT.md` and JSON results under
  `benchmarks/results/`.
- 38 new tests covering metrics, benchmark contents and CLI end-to-end runs.

## [0.7.0] - 2026-12-24

### Added
- `causal_or.causal.sensitivity`: E-values (risk ratio and standardised difference with
  confidence-limit E-value), Rosenbaum-style sign-test bounds for matched pairs with
  critical Gamma, minimum detectable bias.
- `causal_or.causal.refute`: permutation placebo tests (treatment and outcome), random
  confounder, subset stability, `run_refutations` battery and summary.
- `causal_or.causal.diagnostics`: SMD table, balance summary, weighted (IPW) SMD table,
  propensity overlap histogram.
- `causal_or.causal.discovery`: partial-correlation CI test, PC algorithm with stable
  skeleton pruning, v-structures and Meek rules R1-R3, structural Hamming distance and
  networkx export.
- 25 new tests.

## [0.6.0] - 2026-12-24

### Added
- `causal_or.datasets`: eight synthetic industrial datasets with ground truth
  (`factory_energy`, `maintenance_uplift`, `pricing_iv`, `line_yield_did`,
  `threshold_rdd`, `synthetic_control_panel`, `demand_series`, `machine_failures`),
  a `Dataset` container with `as_arrays()` and a `load(name)` registry.
- `causal_or.prescriptive`:
  - `allocation`: divisible (fractional knapsack) and indivisible targeting
    (greedy ratio / exact 0-1 knapsack DP), policy comparison table.
  - `pricing`: `LinearDemandModel` (OLS or 2SLS demand estimation with delta-method
    optimal price and confidence interval).
  - `maintenance`: budgeted portfolio selection and multi-period `schedule_maintenance`
    with per-period budget and headcount caps, targeting-vs-blanket comparison.
- 29 new tests, including end-to-end X-learner -> maintenance scheduling on
  `maintenance_uplift`.

## [0.5.0] - 2026-12-24

### Added
- `causal_or.ops.reliability`: right-censored Weibull MLE (analytic gradient),
  reliability/hazard/quantiles, MTTF, residual life, renewal function, age- and
  block-replacement economic intervals.
- `causal_or.ops.stochastic`: empirical VaR, CVaR (top-k and Rockafellar-Uryasev
  formulations), risk-averse newsvendor solved as an LP, risk frontiers, minimax-regret
  and worst-case CVaR decision rules.
- `causal_or.ops.sim`: event-driven M/M/c simulator with time-average occupancy,
  permutation flow-shop simulation with preemptive-resume breakdowns, periodic-review
  (s, S) inventory simulator.
- 32 new tests including analytic cross-checks (Poisson renewal counts, exponential
  age-replacement boundary, M/M/1 simulation vs closed form, simulated inventory cost
  vs backward-induction DP).

## [0.4.0] - 2026-12-24

### Added
- `causal_or.causal.did`: canonical 2x2 DiD with HC1 errors (`DiD2x2`), static two-way
  fixed effects with unit-clustered SE (`TwoWayFixedEffects`), dynamic event study with
  joint pre-trend Wald test (`event_study`, `EventStudyResult`).
- `causal_or.causal.iv`: `IV2SLS` with controls, robust first-stage F, partial R2 and
  weak-instrument flag; `wald_iv_estimate` just-identified ratio estimator.
- `causal_or.causal.rdd`: local linear RD with triangular/uniform/epanezhnikov/Gaussian
  kernels, robust sandwich SE, LOOCV bandwidth selection and a density-bunching test.
- `causal_or.causal.synth`: synthetic control weights on the simplex, pre/post RMSPE,
  RMSPE ratio and leave-one-out placebo permutation inference.
- 29 new tests.

## [0.3.0] - 2026-12-24

### Added
- `causal_or.causal.dr`: `AIPWEstimator` (ATE and ATT) with cross-fitting option and
  doubly robust scores, `naive_difference` benchmark.
- `causal_or.causal.dml`: `DoubleMLPLR` partially linear model with Neyman-orthogonal
  scores, K-fold cross-fitting, continuous or binary treatment, pluggable learners.
- `causal_or.causal.uplift`: Qini curves, AUUC, Qini coefficient, uplift@k,
  `UpliftModel` (T/X/S learners) and AIPW policy-value evaluation (`evaluate_policy`,
  `best_threshold`).
- 21 new tests: double robustness under a misspecified outcome model, cross-fit
  reproducibility, nonlinear nuisance learners, oracle vs random vs anti-ranking Qini,
  policy-value consistency.

## [0.2.1] - 2026-12-24

### Fixed
- `solve_lp` could cycle indefinitely on degenerate LPs under Dantzig's rule (e.g. Beale's
  classical example, which previously exhausted the pivot budget and returned
  `iteration_limit`). The simplex now detects runs of degenerate pivots and falls back to
  Bland's smallest-index rule, guaranteeing finite termination. Added a regression test.

## [0.2.0] - 2026-12-24

### Added
- `causal_or.ops.lp`: two-phase simplex solver (`solve_lp`) with Bland's rule option,
  dual prices extracted from the final tableau, support for `<=`, `>=`, `=` constraints.
- `causal_or.ops.milp`: depth-first branch-and-bound (`branch_and_bound`), 0/1 knapsack
  (plus exact DP reference), capacitated facility location.
- `causal_or.ops.network`: Edmonds-Karp max flow with min cut, successive-shortest-path
  min-cost flow, transportation problem, Hungarian assignment.
- `causal_or.ops.scheduling`: SPT / WSPT / EDD / Moore-Hodgson, Johnson's rule, NEH,
  LPT parallel machines, job-shop decoder, simulated annealing and Giffler-Thompson
  dispatching on the FT06 benchmark.
- `causal_or.ops.inventory`: EOQ/EPQ, backorder EOQ, newsvendor (normal and empirical),
  safety stock, reorder point, finite-horizon (s, S) policy by backward induction.
- `causal_or.ops.queueing`: M/M/1, M/M/c (Erlang C), M/M/1/K, M/G/1 (Pollaczek-Khinchine),
  machine repairman (M/M/c//N) and cost-optimal staffing.
- 68 additional unit tests validated against scipy / brute force references.

Note: the subpackage is named `ops` because `or` is a Python keyword.

## [0.1.0] - 2026-12-24

### Added
- Repository bootstrap: package metadata, MIT license, Makefile, citation file.
- `causal_or.causal.base`: `CausalEstimate` result object (SE, CI, p-value, summary, serialisation),
  input validation, bootstrap helper.
- `causal_or.causal.propensity`: Newton-Raphson logistic propensity model, overlap diagnostics,
  propensity trimming, Kish effective sample size, `IPWEstimator` for ATE/ATT with Hajek or
  Horvitz-Thompson weights and influence-function standard errors.
- `causal_or.causal.outcome`: OLS with HC1 robust errors, ridge regression, regression adjustment
  (with optional treatment-covariate interactions and delta-method SE), and the T-, S- and
  X-learners for heterogeneous treatment effects.
- `causal_or.causal.matching`: k-nearest-neighbour matching on the propensity score or
  standardised covariates (with/without replacement, calipers, pair bootstrap SE).
- 33 unit tests covering identification, numerical agreement with closed-form OLS and
  statistical consistency on synthetic DGPs.

[Unreleased]: https://github.com/QQZping/causal-or/compare/v1.5.2...HEAD
[1.5.2]: https://github.com/QQZping/causal-or/compare/v1.5.1...v1.5.2
[1.5.1]: https://github.com/QQZping/causal-or/compare/v1.5.0...v1.5.1
[1.5.0]: https://github.com/QQZping/causal-or/releases/tag/v1.5.0
[1.4.0]: https://github.com/QQZping/causal-or/releases/tag/v1.4.0
[1.3.0]: https://github.com/QQZping/causal-or/releases/tag/v1.3.0
[1.2.0]: https://github.com/QQZping/causal-or/releases/tag/v1.2.0
[1.1.0]: https://github.com/QQZping/causal-or/releases/tag/v1.1.0
[1.0.0]: https://github.com/QQZping/causal-or/releases/tag/v1.0.0
[1.0.0-rc.1]: https://github.com/QQZping/causal-or/releases/tag/v1.0.0-rc.1
[0.9.1]: https://github.com/QQZping/causal-or/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/QQZping/causal-or/releases/tag/v0.9.0
[0.8.0]: https://github.com/QQZping/causal-or/releases/tag/v0.8.0
[0.7.0]: https://github.com/QQZping/causal-or/releases/tag/v0.7.0
[0.6.0]: https://github.com/QQZping/causal-or/releases/tag/v0.6.0
[0.5.0]: https://github.com/QQZping/causal-or/releases/tag/v0.5.0
[0.4.0]: https://github.com/QQZping/causal-or/releases/tag/v0.4.0
[0.3.0]: https://github.com/QQZping/causal-or/releases/tag/v0.3.0
[0.2.1]: https://github.com/QQZping/causal-or/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/QQZping/causal-or/releases/tag/v0.2.0
[0.1.0]: https://github.com/QQZping/causal-or/releases/tag/v0.1.0
