# causal-or

**Industrial Operations Research x Causal Inference** — a from-scratch Python workbench that
estimates causal effects from observational plant data and turns them into optimization,
scheduling, inventory, reliability, pricing and maintenance decisions.

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](CHANGELOG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-289%20passing-brightgreen.svg)](tests/)

**Status:** v1.0.0 — stable public API for the 1.x line (289 tests, benchmarks regenerated
at every release). See [CHANGELOG.md](CHANGELOG.md) and [docs/releases/v1.0.0.md](docs/releases/v1.0.0.md).

---

## Why

Most industrial analytics stacks stop at prediction. A predictive-maintenance score tells
you *who* will fail. It does not tell you whether an intervention *causes* downtime to be
avoided, nor how to allocate a limited maintenance budget across a fleet. `causal-or`
closes that loop in three layers:

```
observational data ──► causal layer ──► effect estimates (ATE / CATE / demand curves)
                                              │
                                              ▼
                   prescriptive layer  ◄── ops layer (LP/MILP, scheduling, inventory,
                   allocation, pricing,     queueing, reliability, simulation)
                   maintenance schedules           │
                                              ▼
                                    benchmarks ──► report + HTML dashboard
```

- **Causal layer** — propensity scores, IPW, matching, regression adjustment, T/S/X-learners,
  doubly robust AIPW, double/debiased ML, difference-in-differences (2x2, TWFE, event
  study), IV/2SLS, regression discontinuity, synthetic control, uplift/Qini metrics, policy
  value, E-values, Rosenbaum bounds, refutation tests, balance diagnostics, PC discovery.
- **Operations research layer** — two-phase simplex LP with Bland fallback and duals,
  branch-and-bound MILP, max-flow/min-cost-flow, transportation, Hungarian assignment,
  single-machine/flow-shop/job-shop scheduling (Johnson, NEH, Giffler-Thompson, simulated
  annealing), EOQ/EPQ/newsvendor/(s,S) dynamic programming, M/M/1, M/M/c, M/M/1/K, M/G/1,
  machine repairman, censored Weibull MLE and PM intervals, VaR/CVaR, CVaR newsvendor LP,
  minimax regret, discrete-event simulators.
- **Prescriptive layer** — budget-constrained uplift allocation (fractional knapsack, exact
  0-1 knapsack DP), causal demand estimation (OLS / 2SLS) with delta-method optimal pricing,
  multi-period maintenance scheduling with best-fit packing, targeting-vs-blanket evaluation.
- **Evaluation & reporting** — metrics (PEHE, policy regret, CI coverage), three reproducible
  benchmark suites, a Markdown report, and a single-file HTML dashboard.

Everything is plain Python on top of numpy/scipy/pandas/scikit-learn/networkx. Every OR
solver is implemented from first principles and validated in tests against an independent
reference (HiGHS, exact DP, brute force, closed-form queueing, simulation).

---

## Install

```bash
git clone https://github.com/QQZping/causal-or.git
cd causal-or
pip install -e ".[viz]"          # only numpy, scipy, pandas, scikit-learn, networkx are required
python -m unittest discover -s tests -t . -v
```

Python 3.10+.

---

## Quick start

### Command line

```bash
causal-or demo
causal-or info
causal-or estimate --dataset factory_energy --method aipw --n 3000 --refute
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

More in [examples/](examples/) and the tutorials under [docs/tutorials/](docs/tutorials/).

---

## Benchmark highlights

From `benchmarks/REPORT.md` (seed 0, deterministic; regenerate with
`python scripts/run_benchmarks.py`):

**Causal estimators on confounded observational data** (5 replications, n=2500):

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
| NEH on random 10×5 flow shops | mean gap to lower bound 5.5% |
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

Open [`docs/dashboard.html`](docs/dashboard.html) in a browser for the visual version.

---

## Repository map

```
causal_or/
  causal/        identification + estimation (base, propensity, matching, outcome, dr, dml,
                 did, iv, rdd, synth, uplift, sensitivity, refute, diagnostics, discovery)
  ops/           LP, MILP, networks, scheduling, inventory, queueing, reliability,
                 stochastic/risk, simulation  (named ops because `or` is a Python keyword)
  prescriptive/  allocation.py, pricing.py, maintenance.py
  datasets/      8 synthetic generators with ground truth
  eval/          metrics.py, benchmark.py
  report/        dashboard.py (self-contained HTML)
  cli.py         `causal-or` command line
tests/           unit tests (unittest) with analytic/brute-force/scipy references
docs/
  architecture.md, api.md, adr/0001..0006
  math/          derivations: causal inference, optimization, scheduling, queueing/inventory,
                 reliability/stochastic, prescriptive
  tutorials/     01..06 guided walkthroughs
  releases/      release notes per version
  dashboard.html generated benchmark dashboard
benchmarks/      REPORT.md + results/*.json
examples/        8 runnable scripts
scripts/         run_benchmarks.py, build_dashboard.py
.github/workflows/ci.yml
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
| [docs/math/](docs/math/) | all formulas with pointers to code and tests |
| [docs/api.md](docs/api.md) | public API by module |
| [docs/adr/](docs/adr/) | architecture decision records (incl. git flow and release checklist) |
| [CHANGELOG.md](CHANGELOG.md) | version history v0.1.0 → v1.0.0 |
| [ROADMAP.md](ROADMAP.md) | what is intentionally out of scope / future work |

---

## Testing and reproducibility

```bash
make test         # python -m unittest discover -s tests -t . -v
make bench        # benchmarks/results/*.json + benchmarks/REPORT.md
make dashboard    # docs/dashboard.html
make demo         # guided demo through the CLI
```

Every stochastic component takes an explicit seed. Benchmarks record the package version,
UTC timestamp, seed and runtime. `python scripts/run_benchmarks.py --seed 0` reproduces the
numbers above on a laptop in a few seconds.

---

## Limitations (read before trusting a number)

- **Causal estimators assume conditional ignorability, positivity and consistency.**
  Diagnostics and refutations probe these assumptions; they cannot prove them. Always pair
  an estimate with an E-value or Rosenbaum bound.
- **The OR solvers are teaching-grade.** Dense simplex and depth-first branch-and-bound are
  fine for small/medium instances, not for industrial-scale models; use a dedicated solver
  for large problems.
- **Datasets are synthetic and deliberately simple** (linear/Gaussian) so that estimator
  behaviour is diagnosable. Real plant data needs its own validation.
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
