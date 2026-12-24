"""Reproducible benchmark suites for the causal, OR and prescriptive layers."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from .. import __version__
from ..causal import (
    AIPWEstimator,
    DoubleMLPLR,
    IPWEstimator,
    RegressionAdjustment,
    TLearner,
    XLearner,
    naive_difference,
    qini_coefficient,
)
from ..datasets import load, machine_failures
from ..ops import (
    FT06,
    FT06_OPTIMUM,
    SsPolicySolver,
    flowshop_lower_bound,
    flowshop_makespan,
    johnson,
    knapsack,
    knapsack_dp,
    machine_repairman,
    mmc,
    neh,
    simulated_annealing_job_shop,
    simulate_inventory_ss,
    simulate_queue,
    solve_lp,
    weibull_fit,
)
from .metrics import pehe, policy_regret


# ---------------------------------------------------------------------------
# Causal estimator benchmark
# ---------------------------------------------------------------------------
class _NaiveEstimator:
    def fit(self, X, T, y):
        self._est = naive_difference(T, y)
        return self

    def estimate(self):
        return self._est


def estimator_registry() -> List[tuple]:
    """Return ``(name, factory)`` pairs for the causal estimator benchmark."""
    return [
        ("naive", _NaiveEstimator),
        ("ipw_hajek", lambda: IPWEstimator(estimand="ATE")),
        ("aipw", lambda: AIPWEstimator(estimand="ATE")),
        ("aipw_crossfit", lambda: AIPWEstimator(estimand="ATE", n_folds=3)),
        ("regression_adjustment", lambda: RegressionAdjustment()),
        ("t_learner", lambda: TLearner()),
        ("x_learner", lambda: XLearner()),
        ("dml_plr", lambda: DoubleMLPLR(n_folds=3)),
    ]


def _aggregate(rows: List[dict], keys: Sequence[str], metric: str = "error") -> List[dict]:
    """Group rows by ``keys`` and compute bias / RMSE / coverage / runtime."""
    groups: Dict[tuple, List[dict]] = {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        groups.setdefault(key, []).append(r)
    out = []
    for key, items in groups.items():
        errs = np.array([it[metric] for it in items], dtype=float)
        covered = [it.get("covered") for it in items if it.get("covered") is not None]
        widths = [it["ci_high"] - it["ci_low"] for it in items if it.get("ci_high") is not None and it.get("ci_low") is not None]
        row = {k: v for k, v in zip(keys, key)}
        row.update(
            {
                "n_reps": len(items),
                "mean_estimate": float(np.mean([it["estimate"] for it in items])),
                "truth": float(items[0].get("truth", float("nan"))),
                "bias": float(errs.mean()),
                "rmse": float(np.sqrt(np.mean(errs ** 2))),
                "mae": float(np.mean(np.abs(errs))),
                "coverage": float(np.mean(covered)) if covered else None,
                "mean_ci_width": float(np.mean(widths)) if widths else None,
                "mean_runtime_ms": float(np.mean([it["runtime_ms"] for it in items])),
            }
        )
        out.append(row)
    return out


def benchmark_causal(
    n_rep: int = 5,
    n: int = 2500,
    seed: int = 0,
    datasets: Sequence[str] = ("factory_energy", "maintenance_uplift"),
) -> Dict[str, Any]:
    """Compare estimators on confounded synthetic datasets across replications."""
    rows: List[dict] = []
    for d_idx, ds_name in enumerate(datasets):
        for rep in range(n_rep):
            ds = load(ds_name, n=n, seed=seed + 1000 * d_idx + 97 * rep)
            X, T, y = ds.as_arrays()
            truth = float(ds.truth["ate"])
            for name, factory in estimator_registry():
                t0 = time.perf_counter()
                est = factory().fit(X, T, y).estimate()
                dt = (time.perf_counter() - t0) * 1000.0
                ci = est.ci
                rows.append(
                    {
                        "dataset": ds_name,
                        "estimator": name,
                        "rep": rep,
                        "estimate": float(est.estimate),
                        "truth": truth,
                        "error": float(est.estimate - truth),
                        "se": float(est.se) if est.se is not None else None,
                        "ci_low": float(ci[0]) if ci is not None else None,
                        "ci_high": float(ci[1]) if ci is not None else None,
                        "covered": bool(ci[0] <= truth <= ci[1]) if ci is not None else None,
                        "runtime_ms": dt,
                    }
                )
    summary = _aggregate(rows, ["dataset", "estimator"])
    return {"rows": rows, "summary": summary}


# ---------------------------------------------------------------------------
# Operations research benchmark
# ---------------------------------------------------------------------------
def benchmark_or(seed: int = 0) -> Dict[str, Any]:
    """Validate and time the OR solvers against analytic / independent references."""
    rng = np.random.default_rng(seed)
    rows: List[dict] = []

    # --- LP vs scipy ----------------------------------------------------------
    from scipy.optimize import linprog

    max_gap = 0.0
    times = []
    for _ in range(25):
        n, m = 6, 8
        c = rng.normal(size=n)
        A = np.abs(rng.normal(size=(m, n)))
        x0 = np.abs(rng.normal(size=n))
        b = A @ x0 + rng.uniform(0.1, 2.0, size=m)
        t0 = time.perf_counter()
        r = solve_lp(c, A, b)
        times.append((time.perf_counter() - t0) * 1000)
        ref = linprog(-c, A_ub=A, b_ub=b, bounds=[(0, None)] * n, method="highs")
        if r.status == "optimal" and ref.status == 0:
            max_gap = max(max_gap, abs(r.objective - (-ref.fun)))
    rows.append({"model": "simplex-lp", "metric": "max_objective_gap_vs_scipy", "value": max_gap,
                 "reference": 0.0, "gap": max_gap, "runtime_ms": float(np.mean(times)), "instances": 25})

    # --- MILP knapsack vs exact DP -------------------------------------------
    gaps = []
    nodes = []
    for _ in range(10):
        n = 14
        v = rng.uniform(1, 25, n)
        w = rng.integers(1, 15, n).astype(float)
        cap = int(w.sum() * 0.45)
        r = knapsack(v, w, cap)
        dp_val, _ = knapsack_dp(v, w, cap)
        gaps.append(abs(r.objective - dp_val))
        nodes.append(r.nodes)
    rows.append({"model": "branch-and-bound-knapsack", "metric": "max_opt_gap_vs_dp", "value": float(max(gaps)),
                 "reference": 0.0, "gap": float(max(gaps)), "runtime_ms": None, "instances": 10,
                 "extra": {"mean_nodes": float(np.mean(nodes))}})

    # --- Job-shop simulated annealing on FT06 ---------------------------------
    bests = []
    t0 = time.perf_counter()
    for s in range(3):
        res = simulated_annealing_job_shop(FT06, n_iter=6000, seed=seed + s)
        bests.append(res.makespan)
    dt = (time.perf_counter() - t0) * 1000 / 3
    mean_best = float(np.mean(bests))
    rows.append({"model": "job-shop-sa(FT06)", "metric": "mean_makespan", "value": mean_best,
                 "reference": float(FT06_OPTIMUM), "gap": float((mean_best - FT06_OPTIMUM) / FT06_OPTIMUM),
                 "runtime_ms": dt, "instances": 3, "extra": {"runs": bests}})

    # --- Flow-shop NEH vs lower bound ----------------------------------------
    gaps = []
    t0 = time.perf_counter()
    for _ in range(5):
        T = rng.integers(1, 30, (10, 5)).astype(float)
        _, ms = neh(T)
        lb = flowshop_lower_bound(T)
        gaps.append((ms - lb) / lb)
    dt = (time.perf_counter() - t0) * 1000 / 5
    rows.append({"model": "flow-shop-NEH(10x5)", "metric": "mean_gap_to_lower_bound", "value": float(np.mean(gaps)),
                 "reference": 0.0, "gap": float(np.mean(gaps)), "runtime_ms": dt, "instances": 5})

    # --- Two-machine Johnson optimality check --------------------------------
    import itertools

    viol = 0
    for _ in range(6):
        T = rng.integers(1, 15, (6, 2)).astype(float)
        order = johnson(T)
        got, _ = flowshop_makespan(order, T)
        best = min(flowshop_makespan(list(p), T)[0] for p in itertools.permutations(range(6)))
        if abs(got - best) > 1e-9:
            viol += 1
    rows.append({"model": "johnson-2machine", "metric": "optimality_violations", "value": float(viol),
                 "reference": 0.0, "gap": float(viol), "runtime_ms": None, "instances": 6})

    # --- Queueing simulation vs analytics ------------------------------------
    theory = mmc(2.0, 1.5, 3)
    sim = simulate_queue(2.0, 1.5, c=3, n_customers=60000, seed=seed)
    rel = abs(sim["Wq"] - theory.Wq) / theory.Wq
    rows.append({"model": "mmc-simulation(2,1.5,3)", "metric": "rel_error_Wq", "value": float(rel),
                 "reference": 0.0, "gap": float(rel), "runtime_ms": None, "instances": 1,
                 "extra": {"sim_Wq": sim["Wq"], "theory_Wq": theory.Wq}})

    # --- Inventory DP consistency ---------------------------------------------
    demand_vals, demand_probs = [0, 1, 2, 3, 4], [0.1, 0.25, 0.3, 0.2, 0.15]
    solver = SsPolicySolver(1.0, 6.0, 12.0, 2.0, demand_vals, demand_probs, horizon=6, x_max=14)
    pol = solver.solve()
    best_fixed = min(solver.evaluate(s, S) for s in range(-1, 9) for S in range(s + 1, 12))
    improvement = float(best_fixed - pol.expected_cost)
    rows.append({"model": "inventory-(s,S)-DP", "metric": "cost_improvement_over_best_stationary", "value": improvement,
                 "reference": 0.0, "gap": 0.0, "runtime_ms": None, "instances": 1,
                 "extra": {"s": pol.s, "S": pol.S, "dp_cost": pol.expected_cost, "best_stationary_cost": best_fixed}})

    def _sampler(gen):
        return int(gen.choice(demand_vals, p=demand_probs))

    # long-run average cost of the stationary (s, S) policy from a 150-period DP evaluation
    long_horizon = 150
    long_solver = SsPolicySolver(1.0, 6.0, 12.0, 2.0, demand_vals, demand_probs, horizon=long_horizon, x_max=14)
    stationary_avg = long_solver.evaluate(pol.s, pol.S) / long_horizon
    sim_inv = simulate_inventory_ss(pol.s, pol.S, _sampler, n_periods=12000, seed=seed, holding_cost=1.0,
                                    stockout_cost=6.0, fixed_order_cost=12.0, unit_cost=2.0)
    rel_sim = abs(sim_inv["mean_cost_per_period"] - stationary_avg) / stationary_avg
    rows.append({"model": "inventory-simulation", "metric": "rel_error_mean_cost_vs_stationary_DP", "value": float(rel_sim),
                 "reference": 0.0, "gap": float(rel_sim), "runtime_ms": None, "instances": 1,
                 "extra": {"sim_cost": sim_inv["mean_cost_per_period"], "stationary_dp_cost": stationary_avg}})

    # --- Reliability censored Weibull recovery -------------------------------
    ds = machine_failures(n_machines=800, seed=seed)
    f = ds.frame
    fit = weibull_fit(f["time"].to_numpy(), censored=(f["failed"] == 0).to_numpy())
    rows.append({"model": "weibull-mle(censored)", "metric": "abs_error_beta", "value": float(abs(fit.beta - ds.truth["beta"])),
                 "reference": 0.0, "gap": float(abs(fit.beta - ds.truth["beta"])), "runtime_ms": None, "instances": 1,
                 "extra": {"beta_hat": fit.beta, "beta_true": ds.truth["beta"], "eta_hat": fit.eta, "eta_true": ds.truth["eta"],
                           "censoring_rate": ds.truth["censoring_rate"]}})

    rows.append({"model": "machine-repairman", "metric": "sanity_availability", "value": float(machine_repairman(10, 0.05, 1.0, 2).extra["availability"]),
                 "reference": 1.0, "gap": 0.0, "runtime_ms": None, "instances": 1})
    return {"rows": rows}


# ---------------------------------------------------------------------------
# Prescriptive benchmark
# ---------------------------------------------------------------------------
def benchmark_prescriptive(seed: int = 0) -> Dict[str, Any]:
    """Measure the value of causal targeting over blanket and naive policies."""
    rows: List[dict] = []
    rng = np.random.default_rng(seed)

    # --- Maintenance targeting -------------------------------------------------
    ds = load("maintenance_uplift", n=5000, seed=seed + 11)
    X, T, y = ds.as_arrays()
    cate_true = ds.truth["cate"]
    from ..prescriptive import LinearDemandModel, compare_targeting_vs_blanket, schedule_maintenance

    for name, learner in (("t_learner", TLearner()), ("x_learner", XLearner())):
        est = learner.fit(X, T, y)
        cate_hat = est.predict_cate(X)
        cost = rng.integers(3, 13, size=len(T)).astype(float)
        budget_per_period = 60.0
        n_periods = 6
        sched = schedule_maintenance(cate_hat, cost, n_periods, budget_per_period)
        cmp = compare_targeting_vs_blanket(cate_hat, cost, n_periods, budget_per_period, n_random_draws=100, seed=seed)
        rows.append({
            "study": "maintenance_targeting",
            "policy": f"causal_{name}",
            "pehe": pehe(cate_hat, cate_true),
            "qini": float(qini_coefficient(cate_hat, T, y)),
            "benefit": sched.total_benefit,
            "random_expected_benefit": cmp["random_expected_benefit"],
            "blanket_benefit": cmp["blanket_benefit"],
            "lift_vs_random": cmp["targeted_vs_random_lift"],
            "unscheduled": len(sched.unscheduled),
        })
        rows.append({
            "study": "maintenance_targeting",
            "policy": "blanket",
            "pehe": None,
            "qini": None,
            "benefit": cmp["blanket_benefit"],
            "random_expected_benefit": cmp["random_expected_benefit"],
            "blanket_benefit": cmp["blanket_benefit"],
            "lift_vs_random": cmp["blanket_benefit"] / max(cmp["random_expected_benefit"], 1e-9) - 1.0,
            "unscheduled": None,
        })
        # oracle policy (true CATE ranking) as upper reference
        oracle_sched = schedule_maintenance(cate_true, cost, n_periods, budget_per_period)
        rows.append({
            "study": "maintenance_targeting",
            "policy": "oracle_cate",
            "pehe": 0.0,
            "qini": None,
            "benefit": oracle_sched.total_benefit,
            "random_expected_benefit": cmp["random_expected_benefit"],
            "blanket_benefit": cmp["blanket_benefit"],
            "lift_vs_random": oracle_sched.total_benefit / max(cmp["random_expected_benefit"], 1e-9) - 1.0,
            "unscheduled": len(oracle_sched.unscheduled),
        })

    # --- Pricing ---------------------------------------------------------------
    pds = load("pricing_iv", n=6000, seed=seed + 12)
    f = pds.frame
    price, qty = f["price"].to_numpy(), f["demand"].to_numpy()
    controls = f[["season", "income"]].to_numpy()
    z = f["cost_shock"].to_numpy()
    marginal_cost = 10.0
    true_price = pds.truth["optimal_price"]
    true_intercept = 120.0
    true_slope = pds.truth["price_coef"]
    def profit(p):
        return (p - marginal_cost) * (true_intercept + true_slope * p)
    optimal_profit = profit(true_price)
    for method, kwargs in (("ols_no_controls", dict()), ("ols_controls", dict(controls=controls)),
                           ("iv_controls", dict(controls=controls, instrument=z))):
        model = LinearDemandModel().fit(price, qty, **kwargs)
        pr = model.optimal_price(marginal_cost)
        rows.append({
            "study": "pricing",
            "policy": method,
            "pehe": None,
            "qini": None,
            "estimated_slope": model.estimate().slope,
            "price": pr.price,
            "price_error": pr.price - true_price,
            "profit_ratio": profit(pr.price) / optimal_profit,
            "lift_vs_random": None,
            "unscheduled": None,
        })

    # --- Allocation: DP vs greedy ---------------------------------------------
    from ..prescriptive import allocate_indivisible_dp, allocate_indivisible_greedy

    cate = rng.uniform(-1, 10, 120)
    cost = rng.uniform(2, 12, 120)
    budget = 180.0
    dp = allocate_indivisible_dp(cate, cost, budget, units_per_cost=100.0)
    gr = allocate_indivisible_greedy(cate, cost, budget)
    rows.append({
        "study": "allocation",
        "policy": "knapsack_dp_vs_greedy",
        "pehe": None,
        "qini": None,
        "benefit": dp.total_benefit,
        "greedy_benefit": gr.total_benefit,
        "lift_vs_random": dp.total_benefit / max(gr.total_benefit, 1e-9) - 1.0,
        "unscheduled": None,
    })
    return {"rows": rows}


# ---------------------------------------------------------------------------
# Rendering and orchestration
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Extended studies: econometrics, planning, quality and reliability growth
# ---------------------------------------------------------------------------
def _ext_row(domain: str, study: str, metric: str, value: float, reference: Optional[float],
             passed: bool, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    gap = None
    if reference is not None and value is not None and isinstance(value, (int, float)) and np.isfinite(value):
        gap = float(value - reference)
    return {
        "domain": domain, "study": study, "metric": metric,
        "value": None if value is None else float(value),
        "reference": None if reference is None else float(reference),
        "gap": gap, "passed": bool(passed), "extra": extra or {},
    }


def benchmark_extended(seed: int = 0) -> Dict[str, Any]:
    """Cross-checks for the extended estimators, planning and quality modules."""
    rows: List[Dict[str, Any]] = []

    # --- causal extension: Cox PH, RMST, meta-analysis, power, mediation, GPS, CS ---
    from ..causal import (
        CallawaySantAnna,
        GPSDoseResponse,
        MediationAnalysis,
        cox_ph,
        pool_effects,
        rmst_difference,
        sample_size_means,
    )

    ds = load("treated_failures", n_units=1500, seed=seed + 1)
    f = ds.frame
    cox = cox_ph(f[["program", "age"]].to_numpy(), f["time"].to_numpy(), f["event"].to_numpy())
    hr_err = abs(float(cox.hazard_ratio[0]) - ds.truth["hazard_ratio"])
    rows.append(_ext_row("causal-extended", "cox-ph", "abs_error_hazard_ratio", hr_err, 0.0, hr_err < 0.1,
                         {"hr_hat": float(cox.hazard_ratio[0]), "hr_true": ds.truth["hazard_ratio"],
                          "concordance": float(cox.concordance)}))

    ds2 = load("treated_failures", n_units=800, seed=seed + 2, hazard_ratio=0.55)
    f2 = ds2.frame
    rmst_out = rmst_difference(f2["time"].to_numpy(), f2["event"].to_numpy(), f2["program"].to_numpy(), tau=300.0)
    rows.append(_ext_row("causal-extended", "rmst-difference", "p_value", rmst_out["p_value"], 0.0,
                         rmst_out["p_value"] < 0.05,
                         {"rmst_gain": rmst_out["difference"], "ci": [rmst_out["ci_low"], rmst_out["ci_high"]]}))

    rng = np.random.default_rng(seed + 3)
    ses = rng.uniform(0.05, 0.2, size=12)
    effects = 0.5 + rng.normal(scale=ses)
    pooled = pool_effects(effects, ses=ses, method="random")
    meta_err = abs(pooled.estimate - 0.5)
    rows.append(_ext_row("causal-extended", "meta-analysis", "abs_error_pooled_effect", meta_err, 0.0, meta_err < 0.12,
                         {"estimate": pooled.estimate, "se": pooled.se, "i2": pooled.i2}))

    n_arm = sample_size_means(delta=0.5, sigma=1.0, alpha=0.05, power=0.8)["n_control"]
    rng = np.random.default_rng(seed + 4)
    n_sims = 300
    se_diff = float(np.sqrt(2.0 / n_arm))
    diffs = rng.normal(loc=0.5, scale=se_diff, size=n_sims)
    empirical_power = float(np.mean(np.abs(diffs) > 1.959963984540054 * se_diff))
    power_err = abs(empirical_power - 0.8)
    rows.append(_ext_row("causal-extended", "power-calibration", "abs_error_empirical_power_vs_0.8", power_err, 0.0,
                         power_err < 0.07, {"empirical_power": empirical_power, "n_per_arm": int(n_arm)}))

    rng = np.random.default_rng(seed + 5)
    n = 3000
    T = (rng.uniform(size=n) < 0.5).astype(float)
    M = 1.0 + 0.8 * T + rng.normal(size=n)
    yv = 2.0 + 0.4 * T + 0.6 * M + rng.normal(size=n)
    med = MediationAnalysis(n_boot=80, seed=seed).fit(T, M, yv).estimate()
    med_err = abs(med.indirect - 0.48)
    rows.append(_ext_row("causal-extended", "mediation", "abs_error_indirect_effect", med_err, 0.0, med_err < 0.1,
                         {"direct": med.direct, "indirect": med.indirect, "total": med.total}))

    rng = np.random.default_rng(seed + 6)
    n = 3000
    X = rng.normal(size=(n, 2))
    Tc = 0.5 * X[:, 0] + 0.3 * X[:, 1] + rng.normal(scale=0.7, size=n)
    yc = 2.0 + 0.8 * Tc + 1.5 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(scale=0.5, size=n)
    dose = GPSDoseResponse().fit(X, Tc, yc).estimate()
    dose_err = abs(dose.slope - 0.8)
    rows.append(_ext_row("causal-extended", "gps-dose-response", "abs_error_slope", dose_err, 0.0, dose_err < 0.15,
                         {"slope": dose.slope, "se_slope": dose.se_slope}))

    ds3 = load("staggered_rollout", n_units=240, n_periods=10, cohorts=(4, 7), effect_slope=0.5, seed=seed)
    f3 = ds3.frame
    cs = CallawaySantAnna(n_boot=40, seed=seed).fit(f3["outcome"], f3["unit"], f3["period"], f3["first_treat"]).estimate()
    cs_err = abs(cs.overall_att - ds3.truth["overall_att"])
    rows.append(_ext_row("causal-extended", "staggered-did", "abs_error_overall_att", cs_err, 0.0, cs_err < 0.2,
                         {"att_hat": cs.overall_att, "att_true": ds3.truth["overall_att"], "se": cs.overall_se}))

    # --- planning: forecast, lot sizing, MRP, packing, crashing, TSP, VRP, location, MDP ---
    from ..ops import (
        FT06,
        MDP,
        MRP,
        bin_packing_exact,
        bin_packing_lower_bound,
        brute_force_lot_sizing,
        central_composite_design,
        clarke_wright_savings,
        cpm,
        crash_project,
        crow_amsaa,
        cusum_chart,
        first_fit_decreasing,
        full_factorial,
        analyze_factorial,
        geometric_median,
        holt_winters,
        process_capability,
        random_job_shop_instance,
        rolling_origin_eval,
        seasonal_naive,
        singleton_routes_distance,
        solve_tsp,
        wagner_whitin,
    )

    ds4 = load("demand_series", n=220, seed=seed)
    y_series = ds4.frame["demand"].to_numpy()
    hw = rolling_origin_eval(y_series, "holt_winters", initial_window=120, horizon=7, step=7,
                             params={"season_length": 7}, season_length_for_mase=7)
    sn = rolling_origin_eval(y_series, "seasonal_naive", initial_window=120, horizon=7, step=7,
                             params={"season_length": 7}, season_length_for_mase=7)
    ratio = hw["rmse"] / sn["rmse"]
    rows.append(_ext_row("planning", "forecast-backtest", "rmse_ratio_holt_winters_vs_seasonal_naive", ratio, 1.0,
                         ratio < 0.92, {"rmse_hw": hw["rmse"], "rmse_seasonal_naive": sn["rmse"]}))

    rng = np.random.default_rng(seed + 7)
    worst = 0.0
    for _ in range(10):
        d = rng.integers(0, 20, 8).astype(float)
        ww = wagner_whitin(d, 50.0, 2.0)
        bf = brute_force_lot_sizing(d, 50.0, 2.0)
        worst = max(worst, abs(ww.total_cost - bf.total_cost))
    rows.append(_ext_row("planning", "wagner-whitin-dp", "max_abs_gap_vs_bruteforce", worst, 0.0, worst < 1e-7))

    mrp = MRP({"A": [("B", 2), ("C", 1)], "B": [("C", 3)]}, {"A": 1, "B": 2, "C": 1})
    res_mrp = mrp.plan({"A": [0, 10, 0, 20, 0]})
    residual = 0.0
    for rec in res_mrp.records.values():
        prev = 0.0
        for t in range(res_mrp.horizon):
            expect = prev + rec["scheduled"][t] + rec["receipts"][t] - rec["gross"][t]
            residual = max(residual, abs(rec["projected"][t] - expect))
            prev = rec["projected"][t]
    rows.append(_ext_row("planning", "mrp-netting", "max_inventory_identity_residual", residual, 0.0, residual < 1e-9,
                         {"exceptions": len(res_mrp.exceptions), "items": len(res_mrp.records)}))

    rng = np.random.default_rng(seed + 8)
    gaps = []
    for _ in range(6):
        items = rng.integers(2, 10, size=9).astype(float)
        cap = 12.0
        ffd = first_fit_decreasing(items, cap)
        exact = bin_packing_exact(items, cap)
        gaps.append(ffd.gap)
    mean_gap = float(np.mean(gaps))
    rows.append(_ext_row("planning", "bin-packing-exact", "mean_ffd_gap_to_optimum", mean_gap, 0.0, mean_gap < 0.3,
                         {"lower_bound_example": bin_packing_lower_bound([44, 24, 24, 22, 21, 17, 8, 8, 6, 6], 100.0)}))

    acts = {"A": (3, []), "B": (4, []), "C": (2, ["A", "B"]), "D": (3, ["C"])}
    limits = {"A": (2, 5.0), "B": (2, 2.0), "C": (1, 6.0), "D": (1, 9.0)}
    crash = crash_project(acts, limits, target_duration=8.0)
    overshoot = abs(crash.achieved_duration - crash.target_duration)
    rows.append(_ext_row("planning", "cpm-crashing", "abs_achieved_minus_target", overshoot, 0.0, overshoot < 1e-6,
                         {"cost": crash.total_cost, "crashed": {k: v for k, v in crash.crash.items() if v > 1e-8}}))

    rng = np.random.default_rng(seed + 9)
    tsp_gaps = []
    for _ in range(5):
        pts = rng.uniform(0, 100, size=(9, 2))
        approx = solve_tsp(pts, "nn_2opt")
        exact = solve_tsp(pts, "exact")
        tsp_gaps.append((approx.length - exact.length) / exact.length)
    mean_tsp_gap = float(np.mean(tsp_gaps))
    rows.append(_ext_row("planning", "tsp-nn2opt", "mean_gap_to_held_karp_exact", mean_tsp_gap, 0.0, mean_tsp_gap < 0.1,
                         {"instances": 5}))

    rng = np.random.default_rng(seed + 10)
    pts = rng.uniform(0, 100, size=(16, 2))
    from ..ops import distance_matrix

    D = distance_matrix(pts)
    dem = rng.integers(1, 8, size=16).astype(float)
    dem[0] = 0.0
    vrp = clarke_wright_savings(D, dem, capacity=20.0)
    saved_fraction = 1.0 - vrp.total_distance / singleton_routes_distance(D, 0)
    rows.append(_ext_row("planning", "vrp-clarke-wright", "distance_saved_fraction_vs_singletons", saved_fraction, 0.0,
                         saved_fraction > 0.3, {"vehicles": vrp.n_vehicles, "customers": 15}))

    rng = np.random.default_rng(seed + 11)
    P = rng.normal(size=(30, 2))
    w = rng.uniform(0.5, 3.0, size=30)
    gm = geometric_median(P, weights=w)
    # the objective cannot be below the scipy reference beyond numerical tolerance
    from scipy.optimize import minimize

    obj = lambda x: float(np.sum(w * np.sqrt(np.sum((P - x) ** 2, axis=1))))
    ref = minimize(obj, P.mean(axis=0), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000})
    gm_excess = max(0.0, gm.objective - float(ref.fun))
    rows.append(_ext_row("planning", "geometric-median", "objective_excess_over_scipy", gm_excess, 0.0, gm_excess < 1e-2))

    rng = np.random.default_rng(seed + 12)
    S, A = 6, 3
    Pm = rng.uniform(size=(S, A, S))
    Pm /= Pm.sum(axis=2, keepdims=True)
    Rm = rng.normal(size=(S, A))
    mdp = MDP(Pm, Rm, gamma=0.9)
    vi = mdp.value_iteration()
    pi_res = mdp.policy_iteration()
    mdp_diff = float(np.max(np.abs(vi.V - pi_res.V)))
    rows.append(_ext_row("planning", "mdp-value-vs-policy-iteration", "max_abs_value_gap", mdp_diff, 0.0, mdp_diff < 1e-5))

    # --- quality: SPC detection, capability, factorial DOE, Crow-AMSAA ---
    rng = np.random.default_rng(seed + 13)
    base = rng.normal(0.0, 1.0, size=(25, 5))
    shifted = np.vstack([base, rng.normal(2.5, 1.0, size=(10, 5))])
    chart = cusum_chart(shifted.mean(axis=1), target=0.0, sigma=1.0, k=0.5, h=4.0)
    after = [i for i in chart.signal_indices if i >= 25]
    delay = float(after[0] - 25) if after else float("nan")
    rows.append(_ext_row("quality", "cusum-shift-detection", "detection_delay_subgroups", delay, 0.0,
                         bool(after) and delay <= 1.0, {"signals": chart.signal_indices[:5]}))

    rng = np.random.default_rng(seed + 14)
    x_cap = rng.normal(0.0, 1.0, size=4000)
    cap = process_capability(x_cap, lsl=-3.0, usl=3.0)
    cpk_err = abs(cap.cpk - 1.0)
    rows.append(_ext_row("quality", "process-capability", "abs_error_cpk_vs_1", cpk_err, 0.0, cpk_err < 0.1,
                         {"cp": cap.cp, "cpk": cap.cpk, "sigma_within": cap.sigma_within}))

    rng = np.random.default_rng(seed + 15)
    design = full_factorial(3)
    Mx = design.matrix
    y_fact = (10.0 + 3.0 * Mx[:, 0] - 2.0 * Mx[:, 1] + 1.5 * Mx[:, 0] * Mx[:, 1]
              + rng.normal(scale=0.1, size=Mx.shape[0]))
    doe_res = analyze_factorial(design, y_fact)
    coef = dict(zip(doe_res.names, doe_res.coef))
    coef_err = max(abs(coef["x1"] - 3.0), abs(coef["x2"] + 2.0), abs(coef["x1*x2"] - 1.5))
    rows.append(_ext_row("quality", "factorial-doe", "max_abs_coef_error", float(coef_err), 0.0, coef_err < 0.08,
                         {"active_terms": doe_res.active_terms(alpha=0.01)}))

    rng = np.random.default_rng(seed + 16)
    T_end, beta_true, lam_true = 10.0, 1.6, 2.0
    n_fail = int(rng.poisson(lam_true * T_end ** beta_true))
    times = np.sort(T_end * rng.uniform(size=max(n_fail, 5)) ** (1.0 / beta_true))
    growth = crow_amsaa(times, test_end=T_end)
    beta_err = abs(growth.beta - beta_true)
    rows.append(_ext_row("quality", "crow-amsaa-growth", "abs_error_beta", beta_err, 0.0, beta_err < 0.25,
                         {"beta_hat": growth.beta, "n_failures": growth.n_failures}))

    # compact check that the job-shop instance module still imports for planning studies
    _ = random_job_shop_instance(3, 3, seed=seed)
    return {"rows": rows}

def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return f"{v:.4f}"
    return str(v)


def _md_table(rows: List[dict], columns: Sequence[str]) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c)) for c in columns) + " |")
    return "\n".join(lines)


def to_markdown(results: Dict[str, Any]) -> str:
    """Render benchmark results as a Markdown report."""
    meta = results.get("meta", {})
    out = [
        "# causal-or benchmark report",
        "",
        f"- version: `{meta.get('version', '?')}`",
        f"- generated: {meta.get('timestamp', '?')}",
        f"- seed: `{meta.get('seed', '?')}`",
        f"- total runtime: {_fmt(meta.get('runtime_s'))} s",
        "",
        "## 1. Causal estimators (bias, RMSE, CI coverage)",
        "",
    ]
    causal_summary = results["causal"]["summary"]
    out.append(_md_table(causal_summary, ["dataset", "estimator", "bias", "rmse", "coverage", "mean_ci_width", "mean_runtime_ms"]))
    out += ["", "## 2. Operations research solvers", ""]
    or_rows = results["or"]["rows"]
    out.append(_md_table(or_rows, ["model", "metric", "value", "reference", "gap", "runtime_ms", "instances"]))
    out += ["", "## 3. Prescriptive value", ""]
    p_rows = results["prescriptive"]["rows"]
    out.append(_md_table(p_rows, ["study", "policy", "pehe", "qini", "benefit", "price", "lift_vs_random"]))
    ext = results.get("extended", {}).get("rows", [])
    if ext:
        out += ["", "## 4. Extended studies (econometrics, planning, quality)", ""]
        out.append(_md_table(ext, ["domain", "study", "metric", "value", "reference", "gap", "passed"]))
    out.append("")
    return "\n".join(out)


def run_all_benchmarks(
    out_dir: Optional[str] = None,
    seed: int = 0,
    write_markdown: Optional[str] = None,
) -> Dict[str, Any]:
    """Run every benchmark suite, optionally persist JSON and a Markdown report."""
    t0 = time.perf_counter()
    causal = benchmark_causal(seed=seed)
    or_res = benchmark_or(seed=seed)
    presc = benchmark_prescriptive(seed=seed)
    extended = benchmark_extended(seed=seed)
    meta = {
        "version": __version__,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "runtime_s": time.perf_counter() - t0,
    }
    results = {"meta": meta, "causal": causal, "or": or_res, "prescriptive": presc, "extended": extended}
    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        for name in ("causal", "or", "prescriptive", "extended"):
            (d / f"{name}.json").write_text(json.dumps(results[name], indent=2), encoding="utf-8")
        (d / "summary.json").write_text(json.dumps({"meta": meta}, indent=2), encoding="utf-8")
    if write_markdown is not None:
        p = Path(write_markdown)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(to_markdown(results), encoding="utf-8")
    return results
