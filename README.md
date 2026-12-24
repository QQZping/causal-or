# causal-or

**Industrial Operations Research x Causal Inference** — a from-scratch Python workbench that
estimates causal effects from observational plant data and turns them into optimization,
scheduling, inventory, reliability, quality and maintenance decisions.

[![Version](https://img.shields.io/badge/version-1.5.0-blue.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-454%20passing-brightgreen.svg)](tests/)

**Status:** v1.5.0 — stable public API for the 1.x line (454 tests, benchmarks regenerated
at every release). See [CHANGELOG.md](CHANGELOG.md) and
[docs/releases/v1.5.0.md](docs/releases/v1.5.0.md).

---

## Why

Most industrial analytics stacks stop at prediction. A predictive-maintenance score tells
you *who* will fail. It does not tell you whether an intervention *causes* downtime to be
avoided, nor how to allocate a limited maintenance budget across a fleet. `causal-or`
closes that loop in three layers:

```
observational data ──► causal layer ──► effect estimates (ATE / CATE / RMST / demand curves)
                                              │
                                              ▼
                   prescriptive layer  ◄── ops layer (LP/MILP, scheduling, inventory,
                   allocation, pricing,     forecasting, MRP, queueing, reliability,
                   maintenance schedules    SPC, DOE, routing, project, simulation)
                                              │
                                              ▼
                                    benchmarks ──► report + HTML dashboard
```

---

## What is inside

**Causal inference** (`causal_or.causal`)

- Core identification: propensity model, IPW (Hajek / Horvitz-Thompson), nearest-neighbour
  matching, regression adjustment (with interactions, delta-method SE), T/S/X-learners,
  cross-fitted AIPW (ATE/ATT), double/debiased ML (partially linear, continuous dose).
- Quasi-experiments: 2x2 DiD, TWFE with clustered SE, event study with pre-trend Wald
  test, 2SLS with weak-instrument diagnostics, local-linear RDD with LOOCV bandwidth and
  density test, synthetic control with placebo inference, Callaway-Sant'Anna staggered
  ATT(g,t) with cluster bootstrap.
- Heterogeneity & decisions: Qini/AUUC/uplift@k, AIPW policy value, mediation analysis
  (natural direct/indirect effects, optional T*M interaction), GPS dose-response curves.
- Time-to-event: Kaplan-Meier, Nelson-Aalen, log-rank, RMST and RMST difference, Cox
  proportional hazards (Breslow ties, analytic Newton-Raphson) — validated against
  statsmodels.
- Evidence & design: fixed/random-effects meta-analysis (DerSimonian-Laird), Q/I2/tau2,
  leave-one-out, Egger's test, risk/odds ratios from 2x2 tables, Cohen's d / Hedges' g,
  sample-size and power for means/proportions, cluster design effect, CUPED.
- Robustness: E-values, Rosenbaum bounds, minimum detectable bias, permutation /
  random-confounder / subset refutations, SMD balance diagnostics, PC structure discovery
  with Meek rules and SHD.

**Operations research** (`causal_or.ops`)

- Mathematical programming: two-phase simplex (Bland fallback, duals, Beale regression),
  branch-and-bound MILP, knapsack (B&B + exact DP), facility location, max flow,
  min-cost flow, transportation, Hungarian assignment.
- Scheduling: SPT/WSPT/EDD/Moore-Hodgson, LPT, Johnson, NEH, job-shop simulated annealing
  and Giffler-Thompson (FT06 optimum reached).
- Inventory & queueing: EOQ/EPQ/backorders, newsvendor (normal/empirical), finite-horizon
  (s,S) DP, M/M/1, M/M/c (Erlang C), M/M/1/K, M/G/1, machine repairman, optimal staffing.
- Reliability & risk: censored Weibull MLE, RUL, renewal function, age/block replacement,
  VaR/CVaR, CVaR newsvendor LP, minimax regret, Crow-AMSAA growth, Laplace and Duane.
- Planning & logistics: SES/Holt/Holt-Winters/Croston forecasting with rolling-origin
  backtests, Wagner-Whitin/Silver-Meal/LUC lot sizing, multi-level MRP with netting and
  past-due exceptions, FFD/BFD/exact bin packing and cutting stock, CPM/PERT/time-cost
  crashing, TSP (NN, 2-opt, Held-Karp), Clarke-Wright and sweep VRP, geometric median,
  k-median and exact p-median, discounted MDP value/policy iteration.
- Quality: X-bar/R, p/c/u, EWMA, CUSUM charts, Nelson rules, Cp/Cpk/Pp/Ppk, acceptance
  sampling (OC, AOQ/AOQL, ATI, minimal plan design), factorial/fractional/CCD designs with
  alias structure, response-surface fitting.
- Simulation: discrete-event M/M/c queue, flow shop with breakdowns, periodic-review (s,S).

**Prescriptive layer** (`causal_or.prescriptive`) — budget-constrained uplift allocation
(fractional, greedy, exact knapsack DP), causal demand estimation (OLS/2SLS) with
delta-method optimal pricing, multi-period maintenance scheduling, targeting vs blanket.

**Everything else** — 11 synthetic datasets with ground truth, metrics, three benchmark
suites plus 20 extended checks, Markdown report, single-file HTML dashboard, `causal-or`
CLI with 14 subcommands, 15 runnable examples, 9 tutorials, formula notes and 6 ADRs.

All OR solvers are implemented from first principles and validated against an independent
reference (scipy/HiGHS, exact DP, brute force, closed-form queueing, simulation).

---

## Install

```bash
git clone https://github.com/QQZping/causal-or.git
cd causal-or
pip install -e ".[viz]"          # numpy, scipy, pandas, scikit-learn, networkx
python -m unittest discover -s tests -t . -v
```

Python 3.10+.

---

## Quick start

### Command line

```bash
causal-or demo
causal-or estimate --dataset factory_energy --method aipw --n 3000 --refute
causal-or survival --method cox
causal-or forecast --dataset demand_series
causal-or project --target 8
causal-or mrp
causal-or spc --shift 2
causal-or doe
causal-or optimize --problem pricing --method both --n 6000
causal-or optimize --problem maintenance --n 5000 --periods 6 --budget 60
causal-or schedule --instance ft06 --iters 6000 --flowshop
causal-or benchmark --suite all --out benchmarks/results --markdown benchmarks/REPORT.md
causal-or dashboard --results benchmarks/results --out docs/dashboard.html
```

### Python

```python
from causal_or.datasets import load
from causal_or.causal import AIPWEstimator, XLearner
from causal_or.prescriptive import schedule_maintenance, compare_targeting_vs_blanket

# 1. Confounded plant data with a known truth
ds = load("factory_energy", n=3000, seed=0)
X, T, y = ds.as_arrays()
est = AIPWEstimator(estimand="ATE", n_folds=5).fit(X, T, y).estimate()
print(est.summary())          # ~3.49 vs truth 3.51; naive difference is ~6.59

# 2. Heterogeneous effects on a maintenance programme
ds2 = load("maintenance_uplift", n=5000, seed=0)
X2, T2, y2 = ds2.as_arrays()
cate = XLearner().fit(X2, T2, y2).predict_cate(X2)

# 3. Prescriptive scheduling under budget
cost = [6, 9, 4, 7, 5] * 1000
sched = schedule_maintenance(cate, cost, n_periods=6, budget_per_period=60.0)
print(sched.summary())
print(compare_targeting_vs_blanket(cate, cost, 6, 60.0))
```

More in [examples/](examples/) (15 scripts) and [docs/tutorials/](docs/tutorials/) (9 chapters).

---

## Benchmark highlights

From `benchmarks/REPORT.md` (seed 0, deterministic; regenerate with
`python scripts/run_benchmarks.py`):

**Causal estimators** (5 replications, n=2500):

| dataset | estimator | bias | RMSE | CI coverage |
| --- | --- | ---: | ---: | ---: |
| `factory_energy` | naive difference | +3.21 | 3.21 | 0% |
| `factory_energy` | IPW (Hajek) | +0.01 | 0.17 | 100% |
| `factory_energy` | AIPW cross-fitted | −0.01 | 0.07 | 100% |
| `factory_energy` | X-learner | −0.00 | 0.07 | 80% |
| `maintenance_uplift` | naive difference | +1.69 | 1.69 | 0% |
| `maintenance_uplift` | AIPW cross-fitted | +0.02 | 0.06 | 100% |
| `maintenance_uplift` | X-learner | +0.04 | 0.06 | 60% |

**OR solver verification** (independent reference in brackets):

| check | result |
| --- | --- |
| simplex LP vs HiGHS on 25 random LPs | max gap 8.9e−16 |
| branch-and-bound knapsack vs exact DP | gap 0 |
| simulated annealing on FT06 (best known 55) | mean makespan 55 |
| Johnson's rule on 6×2 flow shops | 0 optimality violations |
| M/M/c simulation vs Erlang-C (Wq) | 1.2% relative error |
| (s,S) simulation vs long-horizon DP | 1.9% relative error |
| censored Weibull MLE (beta) | abs error 0.05 |

**Prescriptive value** (`maintenance_uplift`, 6 periods, 360-hour budget):

| policy | scheduled benefit | lift vs random |
| --- | ---: | ---: |
| random allocation (expected) | 96.9 | — |
| blanket (index order) | 100.7 | +4% |
| causal targeting (X-learner) | 439.5 | +357% |
| oracle targeting (true CATE) | 449.4 | +364% |

**Causal pricing** (`pricing_iv`, true slope −1.8, true optimal price 38.33): OLS without
controls gives 44.48 (profit ratio 0.953), OLS with controls 42.77 (0.975), IV with controls
38.26 (0.99999).

**Extended studies** (20/20 checks pass, section 4 of the report):

| study | check | result |
| --- | --- | --- |
| Cox PH on censored trial | abs error hazard ratio | 0.058 |
| Staggered DiD (Callaway-Sant'Anna) | abs error overall ATT | 0.014 |
| Forecast backtest (rolling origin) | RMSE ratio Holt-Winters / seasonal naive | 0.886 |
| Wagner-Whitin lot sizing | max gap vs brute force | 0 |
| MRP netting | max inventory identity residual | 0 |
| Bin packing | mean FFD gap to exact optimum | 4.2% |
| TSP 2-opt | mean gap to Held-Karp exact | 0.08% |
| VRP Clarke-Wright | distance saved vs singletons | 71.6% |
| CUSUM | detection delay on 2.5σ shift | 1 subgroup |
| Factorial DOE | max coefficient error | 0.05 |
| Crow-AMSAA | abs error beta on simulated NHPP | 0.008 |

Open [`docs/dashboard.html`](docs/dashboard.html) in a browser for the visual version
(also served at https://qqzping.github.io/causal-or/dashboard.html).

---

## Repository map

```
causal_or/
  causal/        base, propensity, matching, outcome, dr, dml, did, iv, rdd, synth, uplift,
                 sensitivity, refute, diagnostics, discovery,
                 survival, meta, power, mediation, dose_response, staggered
  ops/           lp, milp, network, scheduling, inventory, queueing, reliability, stochastic,
                 sim, forecast, lotsizing, mrp, packing, project, routing, location, mdp,
                 spc, sampling, doe, reliability_growth
  prescriptive/  allocation.py, pricing.py, maintenance.py
  datasets/      11 synthetic generators with ground truth
  eval/          metrics.py, benchmark.py (causal, or, prescriptive, extended)
  report/        dashboard.py (self-contained HTML)
  cli.py         `causal-or` command line (14 subcommands)
tests/           454 unit tests (unittest) with analytic / brute-force / scipy references
docs/
  architecture.md, api.md, adr/0001..0006
  math/          causal-inference, causal-extended, optimization, scheduling,
                 inventory-queueing, reliability-stochastic, planning-logistics,
                 quality-doe, prescriptive
  tutorials/     01..09 guided walkthroughs
  releases/      release notes v0.1.0 ... v1.5.0
  dashboard.html generated benchmark dashboard
benchmarks/      REPORT.md + results/*.json (causal, or, prescriptive, extended)
examples/        15 runnable scripts
scripts/         run_benchmarks.py, build_dashboard.py
.github/workflows/ci.yml, release.yml
```

---

## Documentation

| Start here | What it covers |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | layer diagram, dependency rules, conventions, extension guide |
| [docs/tutorials/01-causal-estimation.md](docs/tutorials/01-causal-estimation.md) | estimation loop, balance, refutations |
| [docs/tutorials/02-quasi-experiments.md](docs/tutorials/02-quasi-experiments.md) | DiD, IV, RDD, synthetic control |
| [docs/tutorials/03-operations-research.md](docs/tutorials/03-operations-research.md) | LP, MILP, scheduling, inventory, queueing, reliability, risk |
| [docs/tutorials/04-prescriptive-loop.md](docs/tutorials/04-prescriptive-loop.md) | maintenance targeting, causal pricing |
| [docs/tutorials/05-robustness-and-discovery.md](docs/tutorials/05-robustness-and-discovery.md) | SMD, E-values, Rosenbaum, PC algorithm |
| [docs/tutorials/06-benchmarks-and-cli.md](docs/tutorials/06-benchmarks-and-cli.md) | benchmarks, dashboard, CLI |
| [docs/tutorials/07-extended-causal.md](docs/tutorials/07-extended-causal.md) | survival, meta-analysis, power, mediation, dose-response, staggered DiD |
| [docs/tutorials/08-planning-and-logistics.md](docs/tutorials/08-planning-and-logistics.md) | forecasting, lot sizing, MRP, packing, projects, routing, location, MDP |
| [docs/tutorials/09-quality-and-doe.md](docs/tutorials/09-quality-and-doe.md) | SPC, acceptance sampling, DOE, reliability growth |
| [docs/math/](docs/math/) | all formulas with pointers to code and tests |
| [docs/api.md](docs/api.md) | public API by module |
| [docs/adr/](docs/adr/) | architecture decision records (incl. git flow and release checklist) |
| [CHANGELOG.md](CHANGELOG.md) | version history v0.1.0 → v1.5.0 |
| [ROADMAP.md](ROADMAP.md) | what is intentionally out of scope / future work |

---

## Testing and reproducibility

```bash
make test         # python -m unittest discover -s tests -t . -v   (454 tests, ~40 s)
make bench        # benchmarks/results/*.json + benchmarks/REPORT.md
make dashboard    # docs/dashboard.html
make demo         # guided demo through the CLI
```

Every stochastic component takes an explicit seed. Benchmarks record the package version,
UTC timestamp, seed and runtime. `python scripts/run_benchmarks.py --seed 0` reproduces the
numbers above in a few seconds.

---

## Limitations (read before trusting a number)

- **Causal estimators assume conditional ignorability, positivity and consistency**
  (Cox PH additionally assumes proportional hazards; Callaway-Sant'Anna assumes parallel
  trends in pre-periods and no anticipation; GPS dose-response relies on weak
  unconfoundedness given the treatment model). Diagnostics and refutations probe these
  assumptions; they cannot prove them. Always pair an estimate with an E-value, a
  Rosenbaum bound or an event-study pre-trend check.
- **The OR solvers are teaching-grade.** Dense simplex and depth-first branch-and-bound are
  fine for small/medium instances, not for industrial-scale models; use a dedicated solver
  for large problems. Forecasting/DOE/sampling use standard textbook approximations
  (normal-approximation power, classical OLS, binomial OC curves).
- **Datasets are synthetic and deliberately simple** (linear/Gaussian, coded factor
  levels) so that estimator behaviour is diagnosable. Real plant data needs its own
  validation. MDPs assume known transitions and rewards; the RL/BO experiments live on
  separate branches and are not part of the API.
- **The dashboard and benchmarks are deterministic artefacts of the code**; they are
  regenerated at each release and should be treated as part of the release, not as
  independent evidence.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Issues and pull requests are welcome; please run
`make test` and regenerate benchmark artefacts when your change affects behaviour.

## License

MIT — see [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff).
