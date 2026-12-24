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
