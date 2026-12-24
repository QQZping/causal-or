# Architecture

`causal-or` is a single Python package with a strict dependency direction:

```
                 +----------------------------+
                 |   causal_or.causal         |  identification + estimation
                 |   (potential outcomes,     |
                 |    propensity, AIPW, DML,  |
                 |    DiD, IV, RDD, synths,   |
                 |    uplift, sensitivity,    |
                 |    refutation, PC)         |
                 +-------------+--------------+
                               | CausalEstimate, CATE arrays
                               v
+---------------------------+      +-----------------------------+
| causal_or.datasets        | ---> | causal_or.prescriptive      |  decisions
| synthetic ground truth    |      | allocation, pricing,        |
| (confounded DGPs)         |      | maintenance scheduling      |
+---------------------------+      +--------------+--------------+
                                                  | costs, budgets, profits
                                                  v
                 +----------------------------+
                 |   causal_or.ops            |  optimisation + dynamics
                 |   LP, MILP, networks,      |
                 |   scheduling, inventory,   |
                 |   queueing, reliability,   |
                 |   stochastic, simulation   |
                 +-------------+--------------+
                               |
              +----------------+-----------------+
              v                                  v
   +---------------------+            +----------------------+
   | causal_or.eval      | ---------> | causal_or.report     |
   | metrics, benchmarks |            | HTML dashboard       |
   +---------------------+            +----------------------+
              ^
              |
   +---------------------+
   | causal_or.cli       |  one entry point for all of the above
   +---------------------+
```

## Design principles

1. **One contract for estimates.** Every estimator exposes `fit(X, T, y)` and
   `estimate() -> CausalEstimate`. The estimate carries the point value, an analytic or
   bootstrap standard error, a confidence interval, the sample size and a `detail` dict of
   diagnostics. Downstream code (benchmarks, refutation tests, CLI, dashboard) never needs
   to know which estimator produced it.
2. **Estimators are cheap objects, factories are passed around.** Refutation tests and
   benchmarks take a zero-argument *factory* returning a fresh unfitted estimator, which
   keeps cross-validation loops free of shared state.
3. **The OR layer is implemented from first principles.** numpy and scipy appear only
   for numerical linear algebra, special functions and as *reference implementations in
   tests* (`linprog`, exact DP, brute-force enumeration, closed-form analytics). The
   solver code itself (simplex, branch-and-bound, Edmonds-Karp, Hungarian, Hungarian-style
   assignment, Johnson, NEH, SA, knapsack DP, simulation loops) lives in
   `causal_or.ops` so it can be read, taught and modified.
4. **Datasets carry ground truth.** Every generator in `causal_or.datasets` returns a
   `Dataset` with column roles and a `truth` dict (true ATE/ATT/CATE, propensity, true
   price slope, true Weibull parameters, ...). Tests and the benchmark suite assert
   against these truths rather than against golden numbers from a previous run.
5. **No hidden state, reproducible by default.** Every stochastic component takes a
   `seed`/`rng`; benchmarks record the seed and version in their output.
6. **Reports are plain data first.** Benchmarks produce JSON-serialisable dict rows; the
   Markdown report, the HTML dashboard and the CLI views are renderers over the same
   data.

## Package layout

| Module | Responsibility |
| --- | --- |
| `causal_or.causal.base` | `CausalEstimate`, input validation, `bootstrap_se` |
| `causal_or.causal.propensity` | logistic propensity model, overlap diagnostics, trimming, IPW |
| `causal_or.causal.matching` | nearest-neighbour matching (propensity logit / standardised covariates) |
| `causal_or.causal.outcome` | HC1 OLS, ridge, regression adjustment, T/S/X-learners |
| `causal_or.causal.dr` | cross-fitted AIPW (ATE/ATT), naive difference |
| `causal_or.causal.dml` | partially linear DML with cross-fitting |
| `causal_or.causal.did` | 2x2 DiD, TWFE, event study with clustered SE |
| `causal_or.causal.iv` | 2SLS with first-stage diagnostics, Wald IV |
| `causal_or.causal.rdd` | local linear RD, kernels, LOOCV bandwidth, density test |
| `causal_or.causal.synth` | synthetic control weights, placebo permutation inference |
| `causal_or.causal.uplift` | Qini/AUUC, uplift@k, AIPW policy value |
| `causal_or.causal.sensitivity` | E-values, Rosenbaum bounds, minimum detectable bias |
| `causal_or.causal.refute` | placebo, random confounder and subset refutations |
| `causal_or.causal.diagnostics` | SMD tables, balance summary, weighted SMD, overlap histogram |
| `causal_or.causal.discovery` | partial correlation CI test, PC algorithm, SHD |
| `causal_or.ops.lp` | two-phase simplex, Bland fallback, duals |
| `causal_or.ops.milp` | branch-and-bound, knapsack (B&B + DP), facility location |
| `causal_or.ops.network` | max flow, min-cost flow, transportation, Hungarian assignment |
| `causal_or.ops.scheduling` | single machine rules, Johnson, NEH, LPT, job-shop SA/GT |
| `causal_or.ops.inventory` | EOQ/EPQ, newsvendor, safety stock, (s,S) backward induction |
| `causal_or.ops.queueing` | M/M/1, M/M/c, M/M/1/K, M/G/1, repairman, staffing |
| `causal_or.ops.reliability` | censored Weibull MLE, RUL, renewal function, PM intervals |
| `causal_or.ops.stochastic` | VaR/CVaR, CVaR newsvendor LP, minimax regret |
| `causal_or.ops.sim` | queue / flow-shop / inventory discrete-event simulation |
| `causal_or.datasets` | synthetic generators with known ground truth |
| `causal_or.prescriptive` | uplift allocation, demand estimation & pricing, maintenance scheduling |
| `causal_or.eval` | metrics and benchmark suites |
| `causal_or.report` | static HTML dashboard |
| `causal_or.cli` | `causal-or` command-line interface |

Extended modules added in 1.1–1.3 follow the same rules:

| Module | Responsibility |
| --- | --- |
| `causal_or.causal.survival` | Kaplan-Meier, Nelson-Aalen, log-rank, RMST, Cox PH |
| `causal_or.causal.meta` | fixed/random-effects pooling, Egger test, 2x2 effect sizes, Cohen's d |
| `causal_or.causal.power` | sample size / power / MDE, cluster design effect, CUPED |
| `causal_or.causal.mediation` | natural direct/indirect effects with bootstrap |
| `causal_or.causal.dose_response` | GPS augmented-IPW dose-response curve |
| `causal_or.causal.staggered` | Callaway-Sant'Anna ATT(g,t), event study, cluster bootstrap |
| `causal_or.ops.forecast` | SES, Holt, Holt-Winters, Croston, metrics, rolling-origin backtest |
| `causal_or.ops.lotsizing` | Wagner-Whitin DP, Silver-Meal, least-unit-cost, brute force |
| `causal_or.ops.mrp` | low-level codes, BOM explosion, netting, past-due exceptions |
| `causal_or.ops.packing` | FFD/BFD/exact bin packing, cutting stock |
| `causal_or.ops.project` | CPM, PERT, LP time-cost crashing |
| `causal_or.ops.routing` | TSP (NN, 2-opt, Held-Karp), Clarke-Wright and sweep VRP |
| `causal_or.ops.location` | Weiszfeld geometric median, k-median, exact p-median |
| `causal_or.ops.mdp` | value iteration, policy iteration, policy evaluation |
| `causal_or.ops.spc` | X-bar/R, p/c/u, EWMA, CUSUM, Nelson rules, capability |
| `causal_or.ops.sampling` | OC/AOQ/AOQL/ATI, producer/consumer risk, plan search |
| `causal_or.ops.doe` | factorial, fractional factorial, CCD, factorial and RSM analysis |
| `causal_or.ops.reliability_growth` | Crow-AMSAA NHPP, Laplace test, Duane plot |

## Dependency rules

- `ops` never imports from `causal`, `prescriptive`, `datasets`, `eval` or `report`.
- `causal` depends only on numpy/scipy (and sklearn/networkx inside specific features).
- `prescriptive` may import from `causal`, `ops` and `datasets`.
- `datasets` depends on numpy/pandas only.
- `eval` may import from everything except `report` and `cli`.
- `cli` and `report` are composition roots: they wire the other modules together.

## Error handling conventions

- Invalid arguments raise `ValueError` with a specific message (shape mismatch, missing
  arm, non-positive cost, degenerate bandwidth, ...). `KeyError` is used for unknown
  dataset names, `RuntimeError` when `estimate()` is called before `fit()`.
- Solvers return a status string instead of raising on mathematical outcomes
  (`infeasible`, `unbounded`, `iteration_limit`, `node_limit`).
- Refutation results report `passed: bool`; a failed check is data, not an exception.

## Extending the package

**A new causal estimator** implements `fit(X, T, y)` storing an `estimate_` attribute and
returns it from `estimate()`. Add it to `causal/__init__.py`, to `estimator_registry()` in
`eval/benchmark.py` if it should be benchmarked, and to `ESTIMATE_METHODS` in `cli.py` if
it should be reachable from the command line.

**A new OR model** returns a dataclass (never a bare tuple) and gets a test that checks it
against an independent reference: analytic formula, brute force, an exact DP, or a
simulation.

**A new dataset** is added to `datasets/GENERATORS` and returns a `Dataset` whose
`truth` contains every quantity a test or benchmark might need.

**A new verification check** goes into `eval/benchmark.py`: `benchmark_or` for solver rows
(rendered as cards in section 2 of the dashboard), `benchmark_extended` for studies with an
explicit `passed` flag (rendered in section 4). Every row is a flat dict of plain Python
scalars.

## Reproducibility pipeline

```
python scripts/run_benchmarks.py        # writes benchmarks/results/*.json + REPORT.md
python scripts/build_dashboard.py       # writes docs/dashboard.html
python -m unittest discover -s tests -t .
```

Each step is deterministic for a fixed seed. Benchmark metadata records the package
version, UTC timestamp, seed and total runtime.
