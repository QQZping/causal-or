"""Command-line interface for causal-or."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import List, Optional

import numpy as np

from . import __version__


# ---------------------------------------------------------------------------
# Estimator factory used by the ``estimate`` command
# ---------------------------------------------------------------------------
def _build_estimator(method: str):
    from .causal import (
        AIPWEstimator,
        DoubleMLPLR,
        IPWEstimator,
        NearestNeighborMatching,
        RegressionAdjustment,
        TLearner,
        XLearner,
        naive_difference,
    )

    if method == "naive":
        class _Naive:
            def fit(self, X, T, y):
                self._e = naive_difference(T, y)
                return self

            def estimate(self):
                return self._e

        return _Naive()
    if method == "ipw":
        return IPWEstimator(estimand="ATE")
    if method == "aipw":
        return AIPWEstimator(estimand="ATE")
    if method == "aipw_crossfit":
        return AIPWEstimator(estimand="ATE", n_folds=5)
    if method == "ra":
        return RegressionAdjustment()
    if method == "t_learner":
        return TLearner()
    if method == "x_learner":
        return XLearner()
    if method == "dml":
        return DoubleMLPLR(n_folds=5)
    if method == "matching":
        return NearestNeighborMatching(k=1, caliper=0.3)
    raise SystemExit(f"unknown method '{method}'")


ESTIMATE_METHODS = ["naive", "ipw", "aipw", "aipw_crossfit", "ra", "t_learner", "x_learner", "dml", "matching"]


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_info(args: argparse.Namespace) -> int:
    from .datasets import GENERATORS
    from .eval import estimator_registry

    print(f"causal-or {__version__} - Industrial Operations Research x Causal Inference")
    print("Layers:")
    print("  causal       propensity, IPW, matching, regression adjustment, meta-learners, AIPW, DML,")
    print("               DiD, IV, RDD, synthetic control, uplift, sensitivity, refutation, PC discovery")
    print("  ops          simplex LP, branch-and-bound MILP, networks, scheduling, inventory, queueing,")
    print("               reliability, stochastic/risk measures, discrete-event simulation")
    print("  prescriptive budget-constrained uplift allocation, causal pricing, maintenance scheduling")
    print("  datasets     " + ", ".join(sorted(GENERATORS)))
    print("  eval         metrics + reproducible benchmark suites")
    print("Estimators:    " + ", ".join(name for name, _ in estimator_registry()))
    return 0


def cmd_estimate(args: argparse.Namespace) -> int:
    from .causal import run_refutations, summarize_refutations
    from .datasets import load

    ds = load(args.dataset, n=args.n, seed=args.seed)
    X, T, y = ds.as_arrays()
    est = _build_estimator(args.method).fit(X, T, y).estimate()
    print(f"dataset: {ds.name} (n={len(ds)}, {ds.description})")
    print(est.summary())
    if "ate" in ds.truth:
        truth = ds.truth["ate"]
        print(f"truth ATE = {truth:.4f} | error = {est.estimate - truth:+.4f} | |error| = {abs(est.estimate - truth):.4f}")
    if args.refute:
        factory = lambda: _build_estimator(args.method)  # noqa: E731
        t0 = time.perf_counter()
        results = run_refutations(factory, X, T, y, n_perm=args.refute_perm, n_rep=args.refute_rep, seed=args.seed)
        print()
        print(summarize_refutations(results))
        print(f"(refutation battery took {time.perf_counter() - t0:.2f}s)")
    if args.json:
        print(json.dumps(est.to_dict(), indent=2, default=float))
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    problem = args.problem
    if problem == "eoq":
        from .ops import eoq, eoq_total_cost

        q = eoq(args.demand, args.order_cost, args.holding_cost)
        print(f"EOQ = {q:.4f} units; ordering+holding cost = {eoq_total_cost(args.demand, args.order_cost, args.holding_cost, q):.4f} per period")
    elif problem == "newsvendor":
        from .ops import newsvendor_critical_fraction, newsvendor_normal

        res = newsvendor_normal(args.mean, args.sigma, args.cu, args.co)
        print(f"critical fractile = {newsvendor_critical_fraction(args.cu, args.co):.4f}")
        print(f"optimal order quantity = {res.quantity:.4f}; expected cost = {res.expected_cost:.4f}")
    elif problem == "knapsack":
        from .ops import knapsack

        rng = np.random.default_rng(args.seed)
        values = [round(float(v), 2) for v in rng.uniform(1, 30, args.items)]
        weights = [int(w) for w in rng.integers(1, 20, args.items)]
        if args.capacity is None:
            capacity = int(sum(weights) * 0.5)
        else:
            capacity = args.capacity
        r = knapsack(values, weights, capacity)
        print(f"knapsack: items={args.items}, capacity={capacity}")
        print(f"values  = {values}")
        print(f"weights = {weights}")
        print(f"status = {r.status}, optimal value = {r.objective:.4f}, nodes = {r.nodes}")
        print(f"selected items = {[i for i, v in enumerate(r.x) if v > 0.5]}")
    elif problem == "pricing":
        from .datasets import load
        from .prescriptive import LinearDemandModel

        ds = load("pricing_iv", n=args.n, seed=args.seed)
        f = ds.frame
        kwargs = dict(controls=f[["season", "income"]].to_numpy())
        if args.method in ("iv", "both"):
            kwargs["instrument"] = f["cost_shock"].to_numpy()
        if args.method == "both":
            ols = LinearDemandModel().fit(f["price"], f["demand"], controls=kwargs["controls"])
            print("OLS without instrument:", ols.summary())
            r = ols.optimal_price(args.marginal_cost)
            print(" ", r.summary())
        model = LinearDemandModel().fit(f["price"], f["demand"], **kwargs)
        print(model.summary())
        res = model.optimal_price(args.marginal_cost)
        print(res.summary())
        print(f"truth price coefficient = {ds.truth['price_coef']}; truth optimal price = {ds.truth['optimal_price']:.4f}")
    elif problem == "maintenance":
        from .causal import XLearner
        from .datasets import load
        from .prescriptive import compare_targeting_vs_blanket, schedule_maintenance

        ds = load("maintenance_uplift", n=args.n, seed=args.seed)
        X, T, y = ds.as_arrays()
        cate = XLearner().fit(X, T, y).predict_cate(X)
        rng = np.random.default_rng(args.seed)
        cost = rng.integers(3, 13, size=len(T)).astype(float)
        sched = schedule_maintenance(cate, cost, args.periods, args.budget)
        print(sched.summary())
        cmp = compare_targeting_vs_blanket(cate, cost, args.periods, args.budget, n_random_draws=100, seed=args.seed)
        print(f"targeted benefit = {cmp['targeted_benefit']:.2f} | random expected = {cmp['random_expected_benefit']:.2f} | "
              f"blanket = {cmp['blanket_benefit']:.2f} | lift vs random = {100 * cmp['targeted_vs_random_lift']:.1f}%")
    else:  # pragma: no cover - argparse restricts choices
        raise SystemExit(f"unknown problem '{problem}'")
    return 0


def cmd_schedule(args: argparse.Namespace) -> int:
    from .ops import (
        FT06,
        FT06_OPTIMUM,
        giffler_thompson,
        neh,
        simulated_annealing_job_shop,
    )

    if args.instance.lower() == "ft06":
        job_shop = FT06
    else:
        from .ops import random_job_shop_instance

        job_shop = random_job_shop_instance(6, 6, seed=args.seed)
    if args.method == "gt":
        res = giffler_thompson(job_shop, rule=args.rule)
        print(f"Giffler-Thompson ({args.rule}): makespan = {res.makespan:.1f}")
        print(f"sequence = {res.sequence}")
        return 0
    res = simulated_annealing_job_shop(job_shop, n_iter=args.iters, seed=args.seed)
    print(f"simulated annealing: makespan = {res.makespan:.1f} after {res.iterations} iterations")
    if args.instance.lower() == "ft06":
        print(f"FT06 best known = {FT06_OPTIMUM} | gap = {100 * (res.makespan - FT06_OPTIMUM) / FT06_OPTIMUM:.1f}%")
    print(f"improvement history (first/last): {res.history[0]:.0f} -> {res.history[-1]:.0f}")
    print(f"sequence = {res.sequence}")
    if args.flowshop:
        rng = np.random.default_rng(args.seed)
        T = rng.integers(1, 20, (8, 4)).astype(float)
        seq, ms = neh(T)
        print(f"NEH on random 8x4 flow shop: makespan = {ms:.1f}, sequence = {seq}")
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .eval import benchmark_causal, benchmark_or, benchmark_prescriptive, run_all_benchmarks, to_markdown

    t0 = time.perf_counter()
    if args.suite == "all":
        results = run_all_benchmarks(out_dir=args.out, seed=args.seed, write_markdown=args.markdown)
        print(f"ran all benchmark suites in {results['meta']['runtime_s']:.2f}s (version {results['meta']['version']})")
        if args.out:
            print(f"results written to {args.out}/")
        if args.markdown:
            print(f"markdown report written to {args.markdown}")
        return 0
    if args.suite == "causal":
        res = benchmark_causal(seed=args.seed)
        for row in res["summary"]:
            print(f"{row['dataset']:<20s} {row['estimator']:<22s} bias={row['bias']:+.4f} rmse={row['rmse']:.4f} coverage={row['coverage']}")
    elif args.suite == "or":
        res = benchmark_or(seed=args.seed)
        for row in res["rows"]:
            print(f"{row['model']:<32s} {row['metric']:<40s} value={row['value']:.5g} reference={row['reference']}")
    else:
        res = benchmark_prescriptive(seed=args.seed)
        for row in res["rows"]:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if v is not None})
    print(f"({args.suite} suite took {time.perf_counter() - t0:.2f}s)")
    if args.out:
        import os

        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, f"{args.suite}.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"results written to {args.out}/{args.suite}.json")
    return 0


def cmd_survival(args: argparse.Namespace) -> int:
    from .causal import cox_ph, kaplan_meier, logrank_test, rmst_difference
    from .datasets import load

    ds = load(args.dataset, n_units=args.n, seed=args.seed)
    f = ds.frame
    time = f["time"].to_numpy()
    event = f["event"].to_numpy()
    program = f["program"].to_numpy()
    print(f"dataset: {ds.name} (n={len(ds)}, censoring {100 * ds.truth['censoring_rate']:.1f}%)")
    km = kaplan_meier(time, event)
    print(km.summary())
    if args.method == "cox":
        res = cox_ph(f[["program", "age"]].to_numpy(), time, event, names=["program", "age"])
        print(res.summary())
        print(f"truth hazard ratio = {ds.truth['hazard_ratio']}; truth beta_age = {ds.truth['beta_age']}")
    elif args.method == "rmst":
        out = rmst_difference(time, event, program, tau=args.tau)
        print(f"RMST difference (tau={out['tau']:g}) = {out['difference']:.3f} "
              f"(SE {out['se']:.3f}, CI [{out['ci_low']:.3f}, {out['ci_high']:.3f}], p={out['p_value']:.4g})")
    else:
        print(logrank_test(time, event, program).summary())
    return 0


def cmd_forecast(args: argparse.Namespace) -> int:
    from .datasets import load
    from .ops import croston, holt, holt_winters, rolling_origin_eval, seasonal_naive, ses

    ds = load(args.dataset, n=args.series_length, seed=args.seed)
    y = ds.frame["demand"].to_numpy()
    method = args.method or ("holt_winters" if args.dataset == "demand_series" else "croston")
    params = {}
    if method in ("holt_winters", "seasonal_naive"):
        params["season_length"] = args.season_length
    ev = rolling_origin_eval(y, method, initial_window=args.window, horizon=args.horizon, step=args.step,
                             params=params, season_length_for_mase=args.season_length)
    print(f"dataset: {ds.name} (n={y.size}); method: {method}")
    print(f"rolling-origin backtest ({ev['n_folds']} folds, horizon {ev['horizon']}): "
          f"MAE {ev['mae']:.3f}, RMSE {ev['rmse']:.3f}, bias {ev['bias']:+.3f}, MAPE {ev['mape']:.1f}%, MASE {ev['mase']:.3f}")
    table = {"ses": ses, "holt": holt, "holt_winters": holt_winters, "seasonal_naive": seasonal_naive, "croston": croston}
    fin = table[method](y, horizon=args.horizon, **params)
    print(f"next {args.horizon} forecast(s): {[round(float(v), 2) for v in fin.forecast]}")
    return 0


def cmd_project(args: argparse.Namespace) -> int:
    from .ops import cpm, crash_project, pert_estimate

    acts = {"A": (3, []), "B": (4, []), "C": (2, ["A", "B"]), "D": (3, ["C"])}
    res = cpm(acts)
    print(res.summary())
    pert_acts = {
        "A": {"optimistic": 2, "most_likely": 3, "pessimistic": 7, "predecessors": []},
        "B": {"optimistic": 2, "most_likely": 4, "pessimistic": 9, "predecessors": []},
        "C": {"optimistic": 1, "most_likely": 2, "pessimistic": 5, "predecessors": ["A", "B"]},
        "D": {"optimistic": 2, "most_likely": 3, "pessimistic": 7, "predecessors": ["C"]},
    }
    pert = pert_estimate(pert_acts, deadline=args.deadline)
    print(f"PERT expected duration {pert['expected_duration']:.2f} (sd {pert['std_dev']:.2f}), "
          f"P(on time by {args.deadline:g}) = {pert['probability_on_time']:.3f}")
    if args.target is not None:
        crash = crash_project(acts, {"A": (2, 5.0), "B": (2, 2.0), "C": (1, 6.0), "D": (1, 9.0)}, args.target)
        print(crash.summary())
    return 0


def cmd_mrp(args: argparse.Namespace) -> int:
    from .ops import MRP

    bom = {"A": [("B", 2), ("C", 1)], "B": [("C", 3)]}
    mrp = MRP(bom, {"A": 1, "B": 2, "C": 1})
    res = mrp.plan({"A": [0, 10, 0, 20, 0]})
    print(res.summary())
    print("low-level codes:", res.low_level)
    for item in ("A", "B", "C"):
        rec = res.item(item)
        print(f"  {item} gross={rec['gross'].astype(int).tolist()} receipts={rec['receipts'].astype(int).tolist()} "
              f"releases={rec['releases'].astype(int).tolist()}")
    return 0


def cmd_spc(args: argparse.Namespace) -> int:
    import numpy as np

    from .ops import process_capability, xbar_r_chart

    rng = np.random.default_rng(args.seed)
    X = rng.normal(10.0, 1.0, size=(args.subgroups, args.n))
    if args.shift:
        X[args.subgroups - args.shift_from:] += args.shift
    charts = xbar_r_chart(X)
    print(charts["xbar"].summary())
    print(charts["r"].summary())
    cap = process_capability(X, lsl=args.lsl, usl=args.usl)
    print(cap.summary())
    return 0


def cmd_doe(args: argparse.Namespace) -> int:
    import numpy as np

    from .ops import analyze_factorial, full_factorial

    design = full_factorial(3)
    rng = np.random.default_rng(args.seed)
    M = design.matrix
    y = 10.0 + 3.0 * M[:, 0] - 2.0 * M[:, 1] + 1.5 * M[:, 0] * M[:, 1] + rng.normal(scale=0.15, size=M.shape[0])
    res = analyze_factorial(design, y)
    print(res.summary())
    print("active terms at alpha=0.05:", res.active_terms())
    return 0


def cmd_meta(args: argparse.Namespace) -> int:
    import numpy as np

    from .causal import egger_test, pool_effects

    rng = np.random.default_rng(args.seed)
    ses = rng.uniform(0.05, 0.15, size=10)
    effects = 0.4 + rng.normal(scale=ses) + rng.normal(scale=0.05, size=10)
    fixed = pool_effects(effects, ses=ses, method="fixed")
    random = pool_effects(effects, ses=ses, method="random")
    print(fixed.summary())
    print(random.summary())
    print(egger_test(effects, ses=ses).summary())
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    from .report import load_results, write_dashboard

    results = load_results(args.results)
    if not results.get("causal", {}).get("summary") and not results.get("or", {}).get("rows"):
        print(f"no benchmark results found in {args.results}; run `causal-or benchmark --suite all --out ...` first")
        return 1
    path = write_dashboard(results, args.out)
    print(f"dashboard written to {path}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    print("causal-or demo: from plant data to a maintenance plan\n")
    from .causal import AIPWEstimator, XLearner
    from .datasets import load
    from .prescriptive import compare_targeting_vs_blanket, schedule_maintenance

    ds = load("factory_energy", n=2000, seed=args.seed)
    X, T, y = ds.as_arrays()
    est = AIPWEstimator(n_folds=3).fit(X, T, y).estimate()
    print("1) Causal effect of high set-point on energy use")
    print("   " + est.summary().replace("\n", "\n   "))
    print(f"   truth ATE = {ds.truth['ate']:.3f}; naive difference = {ds.truth['naive_diff']:.3f}")
    ds2 = load("maintenance_uplift", n=2000, seed=args.seed)
    X2, T2, y2 = ds2.as_arrays()
    cate = XLearner().fit(X2, T2, y2).predict_cate(X2)
    rng = np.random.default_rng(args.seed)
    cost = rng.integers(3, 13, size=len(T2)).astype(float)
    sched = schedule_maintenance(cate, cost, n_periods=6, budget_per_period=40.0)
    cmp = compare_targeting_vs_blanket(cate, cost, 6, 40.0, n_random_draws=50, seed=args.seed)
    print("\n2) Maintenance targeting from X-learner uplift estimates")
    print("   " + sched.summary())
    print(f"   targeted benefit {cmp['targeted_benefit']:.1f} vs random {cmp['random_expected_benefit']:.1f} "
          f"(lift {100 * cmp['targeted_vs_random_lift']:.1f}%)")
    print("\nNext: `causal-or estimate --dataset factory_energy --method aipw --refute`, `causal-or benchmark --suite all`")
    return 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="causal-or", description="Industrial Operations Research x Causal Inference")
    p.add_argument("--version", action="version", version=f"causal-or {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("info", help="show package capabilities")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("estimate", help="estimate a causal effect on a synthetic dataset")
    s.add_argument("--dataset", default="factory_energy", choices=["factory_energy", "maintenance_uplift"])
    s.add_argument("--method", default="aipw", choices=ESTIMATE_METHODS)
    s.add_argument("--n", type=int, default=3000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--refute", action="store_true", help="run the refutation battery")
    s.add_argument("--refute-perm", type=int, default=15)
    s.add_argument("--refute-rep", type=int, default=6)
    s.add_argument("--json", action="store_true", help="print the estimate as JSON")
    s.set_defaults(func=cmd_estimate)

    s = sub.add_parser("optimize", help="solve an optimization problem")
    s.add_argument("--problem", required=True, choices=["eoq", "newsvendor", "knapsack", "pricing", "maintenance"])
    s.add_argument("--demand", type=float, default=10000.0)
    s.add_argument("--order-cost", type=float, default=50.0)
    s.add_argument("--holding-cost", type=float, default=2.0)
    s.add_argument("--mean", type=float, default=100.0)
    s.add_argument("--sigma", type=float, default=20.0)
    s.add_argument("--cu", type=float, default=8.0)
    s.add_argument("--co", type=float, default=3.0)
    s.add_argument("--items", type=int, default=16)
    s.add_argument("--capacity", type=int, default=None)
    s.add_argument("--method", default="iv", choices=["ols", "iv", "both"])
    s.add_argument("--marginal-cost", type=float, default=10.0)
    s.add_argument("--periods", type=int, default=6)
    s.add_argument("--budget", type=float, default=60.0)
    s.add_argument("--n", type=int, default=3000)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_optimize)

    s = sub.add_parser("schedule", help="job-shop scheduling heuristics")
    s.add_argument("--instance", default="ft06")
    s.add_argument("--method", default="sa", choices=["sa", "gt"])
    s.add_argument("--rule", default="mwkr", choices=["mwkr", "spt", "lpt", "fcfs"])
    s.add_argument("--iters", type=int, default=6000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--flowshop", action="store_true", help="also run NEH on a random flow shop")
    s.set_defaults(func=cmd_schedule)

    s = sub.add_parser("benchmark", help="run reproducible benchmarks")
    s.add_argument("--suite", default="all", choices=["causal", "or", "prescriptive", "all"])
    s.add_argument("--out", default=None)
    s.add_argument("--markdown", default=None)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_benchmark)

    s = sub.add_parser("dashboard", help="render the HTML dashboard from benchmark results")
    s.add_argument("--results", default="benchmarks/results")
    s.add_argument("--out", default="docs/dashboard.html")
    s.set_defaults(func=cmd_dashboard)

    s = sub.add_parser("survival", help="survival analysis on the maintenance trial dataset")
    s.add_argument("--dataset", default="treated_failures", choices=["treated_failures"])
    s.add_argument("--method", default="cox", choices=["cox", "rmst", "logrank"])
    s.add_argument("--n", type=int, default=800)
    s.add_argument("--tau", type=float, default=300.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_survival)

    s = sub.add_parser("forecast", help="rolling-origin forecast backtest")
    s.add_argument("--dataset", default="demand_series", choices=["demand_series", "intermittent_demand"])
    s.add_argument("--method", default=None,
                   choices=["ses", "holt", "holt_winters", "seasonal_naive", "croston"])
    s.add_argument("--window", type=int, default=120)
    s.add_argument("--horizon", type=int, default=7)
    s.add_argument("--step", type=int, default=7)
    s.add_argument("--season-length", type=int, default=7)
    s.add_argument("--series-length", type=int, default=220)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_forecast)

    s = sub.add_parser("project", help="CPM / PERT / crashing on a sample network")
    s.add_argument("--deadline", type=float, default=10.0)
    s.add_argument("--target", type=float, default=None)
    s.set_defaults(func=cmd_project)

    s = sub.add_parser("mrp", help="MRP explosion on a two-level BOM example")
    s.set_defaults(func=cmd_mrp)

    s = sub.add_parser("spc", help="X-bar/R chart and capability on simulated subgroups")
    s.add_argument("--subgroups", type=int, default=30)
    s.add_argument("--n", type=int, default=5)
    s.add_argument("--shift", type=float, default=0.0)
    s.add_argument("--shift-from", type=int, default=10, help="number of subgroups at the end to shift")
    s.add_argument("--lsl", type=float, default=7.0)
    s.add_argument("--usl", type=float, default=13.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_spc)

    s = sub.add_parser("doe", help="2^3 factorial design analysis demo")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_doe)

    s = sub.add_parser("meta", help="random-effects meta-analysis and Egger test demo")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_meta)

    s = sub.add_parser("demo", help="two-minute guided tour")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_demo)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
