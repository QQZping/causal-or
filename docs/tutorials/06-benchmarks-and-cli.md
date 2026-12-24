# Tutorial 6 — Benchmarks, dashboard and the command line

This tutorial explains how to reproduce every number in `benchmarks/REPORT.md` and
`docs/dashboard.html`, and how to extend the benchmark suite.

## 1. Running the benchmark suite

```bash
python scripts/run_benchmarks.py --out benchmarks/results --markdown benchmarks/REPORT.md --seed 0
```

The run takes a few seconds and writes:

| File | Content |
| --- | --- |
| `benchmarks/results/causal.json` | per-replication rows and aggregated bias / RMSE / coverage for 8 estimators × 2 datasets × 5 replications |
| `benchmarks/results/or.json` | solver verification checks (LP, MILP, scheduling, queueing, inventory, reliability) |
| `benchmarks/results/prescriptive.json` | targeting vs blanket vs random, OLS vs IV pricing, DP vs greedy allocation |
| `benchmarks/results/summary.json` | version, UTC timestamp, seed, runtime |
| `benchmarks/REPORT.md` | Markdown tables rendered from the JSON |

The same thing through the CLI:

```bash
causal-or benchmark --suite all --out benchmarks/results --markdown benchmarks/REPORT.md
```

## 2. Reading the results

### Causal estimator benchmark

Each row of the summary is one `(dataset, estimator)` pair aggregated over 5 replications
with different seeds. Columns: `mean_estimate`, `truth`, `bias`, `rmse`, `mae`,
`coverage` (share of 95% CIs covering the truth), `mean_ci_width`, `mean_runtime_ms`.

What to look for:

- `naive` has a large bias on both datasets (≈ +3.2 and +1.7);
- `ipw_hajek` is unbiased with the widest intervals;
- `aipw`, `aipw_crossfit`, `t_learner`, `x_learner` have the smallest RMSE;
- `regression_adjustment` and `dml_plr` are slightly biased on `maintenance_uplift`:
  treatment assignment is logistic in covariates, so the linear outcome model is
  misspecified in a way IPW cannot fully repair here. This is a useful reminder that
  "doubly robust" requires at least one nuisance model to be right.

### OR solver checks

Each check has a metric, a value and an independent reference. Examples:

- `simplex-lp`: max objective gap vs HiGHS over 25 random LPs (≈ 1e-15);
- `branch-and-bound-knapsack`: max gap vs exact DP (0);
- `job-shop-sa(FT06)`: mean makespan across seeds vs best known 55;
- `mmc-simulation(2,1.5,3)`: relative error of simulated `Wq` vs Erlang-C formula (~1%);
- `inventory-simulation`: simulated long-run cost vs long-horizon DP (~2%);
- `weibull-mle(censored)`: abs error of `β̂` on right-censored data (~0.05).

### Prescriptive studies

- `causal_t_learner` / `causal_x_learner`: PEHE, Qini coefficient, scheduled benefit,
  lift vs random and vs blanket; `oracle_cate` is the upper reference;
- `pricing`: `ols_no_controls`, `ols_controls`, `iv_controls` with slope, price error
  and profit ratio relative to the true optimal price;
- `allocation`: knapsack DP vs greedy.

## 3. Building the dashboard

```bash
python scripts/build_dashboard.py --results benchmarks/results --out docs/dashboard.html
# or
causal-or dashboard --results benchmarks/results --out docs/dashboard.html
```

The dashboard is a single self-contained HTML file (no external CSS/JS/assets) with KPI
cards, per-dataset RMSE/bias bars, solver verification cards, an inline SVG chart of
targeting vs blanket vs random, pricing tables and the allocation table. It is regenerated
at every release so `docs/dashboard.html` matches the committed benchmark JSON.

## 4. Running a single benchmark programmatically

```python
from causal_or.eval import benchmark_causal, benchmark_or, benchmark_prescriptive, to_markdown

res = benchmark_causal(n_rep=3, n=1500, seed=1, datasets=("factory_energy",))
for row in res["summary"]:
    print(row["estimator"], round(row["bias"], 3), round(row["rmse"], 3), row["coverage"])
```

Custom studies are just loops that build the same flat dict rows and call
`_aggregate(rows, ["dataset", "estimator"])`; `to_markdown` expects the top-level keys
`meta`, `causal` (`summary`), `or` (`rows`) and `prescriptive` (`rows`).

## 5. CLI reference

```bash
causal-or info
causal-or estimate --dataset factory_energy --method aipw --n 3000 --refute --json
causal-or optimize --problem eoq --demand 10000 --order-cost 50 --holding-cost 2
causal-or optimize --problem newsvendor --mean 100 --sigma 20 --cu 8 --co 3
causal-or optimize --problem knapsack --items 16 --seed 0
causal-or optimize --problem pricing --method both --n 6000
causal-or optimize --problem maintenance --n 5000 --periods 6 --budget 60
causal-or schedule --instance ft06 --iters 6000 --flowshop
causal-or benchmark --suite or
causal-or dashboard --results benchmarks/results --out docs/dashboard.html
causal-or demo
```

Every command prints human-readable output; `estimate --json` emits the full
`CausalEstimate.to_dict()` for scripts.

## 6. Continuous integration

`.github/workflows/ci.yml` runs the unit tests on Python 3.10–3.13 and a smoke benchmark
on every push and pull request. Locally the equivalent is:

```bash
make test        # python -m unittest discover -s tests -t .
make bench       # python scripts/run_benchmarks.py
make dashboard   # python scripts/build_dashboard.py
make demo        # causal-or demo
```

## 7. Extending the benchmarks

1. Add your check as a row in `benchmark_or` (or a new study list in
   `benchmark_prescriptive`). Keep values JSON-serialisable (`float(...)`, no numpy
   scalars).
2. If it has a pass criterion, add it to `_check_status` in
   `causal_or/report/dashboard.py` so the dashboard shows the right pass/fail pill.
3. Regenerate `benchmarks/REPORT.md` and `docs/dashboard.html` and commit them together
   with the code change (see the release checklist in `docs/adr/0006`).
