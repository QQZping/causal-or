"""Synthetic industrial datasets with known ground truth.

Every generator returns a :class:`Dataset` bundling a pandas ``DataFrame`` with the
column roles (treatment / outcome / covariates) and a ``truth`` mapping that includes
the true causal quantities. They are deliberately *confounded* and *heterogeneous* so
that naive estimators fail and the identification strategies in this package matter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    """A synthetic dataset plus its ground truth."""

    name: str
    frame: pd.DataFrame
    treatment: str
    outcome: str
    covariates: List[str]
    truth: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    instrument: str = ""

    def as_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(X, T, y)`` as float arrays ready for the estimators."""
        X = self.frame[self.covariates].to_numpy(dtype=float)
        T = self.frame[self.treatment].to_numpy(dtype=float)
        y = self.frame[self.outcome].to_numpy(dtype=float)
        return X, T, y

    def __len__(self) -> int:
        return len(self.frame)

    def summary(self) -> str:
        return (
            f"Dataset({self.name}): n={len(self)}, treatment={self.treatment!r}, "
            f"outcome={self.outcome!r}, covariates={self.covariates}, truth keys={sorted(self.truth)}"
        )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def factory_energy(n: int = 3000, seed: int = 0) -> Dataset:
    """Energy consumption of a production line under a high set-point regime.

    Confounding: lines running at high load are more likely to be assigned the high
    set-point and also consume more energy. Effect is heterogeneous in load, age and shift.
    """
    rng = np.random.default_rng(seed)
    load = rng.normal(size=n)
    temp = rng.normal(size=n)
    age = rng.normal(size=n)
    speed = rng.normal(size=n)
    shift = (rng.uniform(size=n) < 0.4).astype(float)
    e = _sigmoid(0.8 * load - 0.5 * age + 0.4 * shift)
    T = (rng.uniform(size=n) < e).astype(float)
    cate = 3.0 + 1.2 * load - 0.8 * age + 1.5 * shift
    y0 = 55.0 + 4.0 * load + 1.5 * temp + 0.8 * age - 2.0 * speed + 2.5 * shift
    y = y0 + cate * T + rng.normal(scale=1.5, size=n)
    frame = pd.DataFrame(
        {
            "load": load,
            "ambient_temp": temp,
            "machine_age": age,
            "line_speed": speed,
            "shift": shift,
            "high_setpoint": T,
            "energy_kwh": y,
        }
    )
    truth = {
        "ate": float(cate.mean()),
        "att": float(cate[T == 1].mean()),
        "cate": cate,
        "propensity": e,
        "naive_diff": float(y[T == 1].mean() - y[T == 0].mean()),
    }
    return Dataset(
        name="factory_energy",
        frame=frame,
        treatment="high_setpoint",
        outcome="energy_kwh",
        covariates=["load", "ambient_temp", "machine_age", "line_speed", "shift"],
        truth=truth,
        description="Observational plant data: set-point assignment confounded by load and age.",
    )


def maintenance_uplift(n: int = 5000, seed: int = 0) -> Dataset:
    """Proactive maintenance programme with heterogeneous downtime-avoided effects."""
    rng = np.random.default_rng(seed)
    age = rng.normal(size=n)
    criticality = rng.normal(size=n)
    utilisation = rng.normal(size=n)
    past_failures = rng.poisson(1.2, size=n).astype(float)
    any_failure = (past_failures > 0).astype(float)
    e = _sigmoid(-0.5 + 0.9 * criticality + 0.5 * utilisation - 0.4 * age)
    T = (rng.uniform(size=n) < e).astype(float)
    cate = 1.5 + 1.2 * criticality - 0.5 * age + 0.6 * any_failure
    baseline = 10.0 + 3.0 * age + 4.0 * criticality - 2.0 * utilisation + 1.0 * any_failure
    y = baseline + cate * T + rng.normal(scale=1.0, size=n)
    frame = pd.DataFrame(
        {
            "age": age,
            "criticality": criticality,
            "utilisation": utilisation,
            "past_failures": past_failures,
            "past_failure_flag": any_failure,
            "program": T,
            "uptime_index": y,
        }
    )
    truth = {
        "ate": float(cate.mean()),
        "att": float(cate[T == 1].mean()),
        "cate": cate,
        "propensity": e,
        "naive_diff": float(y[T == 1].mean() - y[T == 0].mean()),
    }
    return Dataset(
        name="maintenance_uplift",
        frame=frame,
        treatment="program",
        outcome="uptime_index",
        covariates=["age", "criticality", "utilisation", "past_failures", "past_failure_flag"],
        truth=truth,
        description="Observational maintenance programme with strongly heterogeneous uplift.",
    )


def pricing_iv(n: int = 4000, seed: int = 0, true_slope: float = -1.8, endogeneity: float = 0.7) -> Dataset:
    """Linear demand with an endogenous price and a cost-shock instrument.

    ``p = 20 + 1.2 z + 0.5 season + u`` and ``q = 120 - 1.8 p + 0.8 income + 0.6 season + v``
    where ``corr(u, v) = endogeneity``; OLS on price is biased toward zero, 2SLS using the
    cost shock ``z`` identifies the slope.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    season = rng.normal(size=n)
    income = rng.normal(size=n)
    shared = rng.normal(size=n)
    u = shared
    v = endogeneity * shared + np.sqrt(max(1.0 - endogeneity ** 2, 0.0)) * rng.normal(size=n)
    price = 20.0 + 1.2 * z + 0.5 * season + u
    demand = 120.0 + true_slope * price + 0.8 * income + 0.6 * season + v
    frame = pd.DataFrame(
        {
            "price": price,
            "demand": demand,
            "cost_shock": z,
            "season": season,
            "income": income,
        }
    )
    truth = {
        "price_coef": float(true_slope),
        "endogeneity": float(endogeneity),
        "instrument_strength": 1.2,
        "optimal_price": float((120.0 + 0.0 - true_slope * 10.0) / (2.0 * (-true_slope))),
    }
    return Dataset(
        name="pricing_iv",
        frame=frame,
        treatment="price",
        outcome="demand",
        covariates=["season", "income"],
        truth=truth,
        description="Endogenous price, cost-shock instrument, linear demand curve.",
        instrument="cost_shock",
    )


def line_yield_did(n_units: int = 60, n_periods: int = 10, first_treat: int = 5,
                   effect: float = 2.4, seed: int = 0) -> Dataset:
    """Staggered-free two-group panel: half the lines upgrade at ``first_treat``."""
    rng = np.random.default_rng(seed)
    treated_units = n_units // 2
    unit_fe = rng.normal(scale=2.0, size=n_units)
    time_fe = 10.0 + np.linspace(0.0, 1.0, n_periods)
    rows = []
    for i in range(n_units):
        upgraded = 1.0 if i < treated_units else 0.0
        for t in range(n_periods):
            post = 1.0 if (upgraded and t >= first_treat) else 0.0
            y = 5.0 + unit_fe[i] + time_fe[t] + effect * post + rng.normal(scale=0.6)
            rows.append((i, t, upgraded, float(t >= first_treat), post, y))
    frame = pd.DataFrame(rows, columns=["unit", "period", "upgraded", "post_period", "did", "yield"])
    truth = {"att": float(effect), "first_treat": int(first_treat), "n_units": int(n_units)}
    return Dataset(
        name="line_yield_did",
        frame=frame,
        treatment="did",
        outcome="yield",
        covariates=["unit", "period"],
        truth=truth,
        description="Two-group panel DiD: line upgrade rollout with parallel trends.",
    )


def threshold_rdd(n: int = 4000, seed: int = 0, cutoff: float = 65.0, jump: float = 4.0) -> Dataset:
    """Sharp RD: energy audits assigned when an efficiency score exceeds ``cutoff``."""
    rng = np.random.default_rng(seed)
    centered = rng.normal(0.0, 12.0, size=n)
    score = cutoff + centered
    T = (score >= cutoff).astype(float)
    y = 20.0 + 0.3 * centered + 0.02 * centered ** 2 + jump * T + rng.normal(scale=2.0, size=n)
    frame = pd.DataFrame(
        {
            "efficiency_score": score,
            "audit": T,
            "savings_pct": y,
            "plant_size": rng.normal(size=n),
        }
    )
    truth = {"tau": float(jump), "cutoff": float(cutoff)}
    return Dataset(
        name="threshold_rdd",
        frame=frame,
        treatment="audit",
        outcome="savings_pct",
        covariates=["plant_size"],
        truth=truth,
        description="Sharp regression discontinuity in an efficiency-score threshold.",
    )


def synthetic_control_panel(n_donors: int = 20, n_pre: int = 15, n_post: int = 8,
                            effect: float = 3.0, seed: int = 0) -> Dataset:
    """Single treated region, many donor regions, one intervention at ``n_pre``."""
    rng = np.random.default_rng(seed)
    T = n_pre + n_post
    donors = np.cumsum(rng.normal(scale=0.5, size=(T, n_donors)), axis=0) + rng.normal(size=(1, n_donors))
    donors += 20.0
    treated = 0.55 * donors[:, 0] + 0.45 * donors[:, 1] + rng.normal(scale=0.25, size=T)
    treated[n_pre:] += effect
    rows = []
    for t in range(T):
        rows.append((t, "treated_region", treated[t], 1.0))
        for j in range(n_donors):
            rows.append((t, f"donor_{j:02d}", donors[t, j], 0.0))
    frame = pd.DataFrame(rows, columns=["period", "unit", "outcome", "treated_region"])
    truth = {"att": float(effect), "n_pre": int(n_pre), "n_donors": int(n_donors)}
    return Dataset(
        name="synthetic_control_panel",
        frame=frame,
        treatment="treated_region",
        outcome="outcome",
        covariates=["period"],
        truth=truth,
        description="Synthetic control panel: treated unit is a mixture of two donors plus an effect.",
    )


def sc_panel_matrix(ds: Dataset) -> Tuple[np.ndarray, List[str]]:
    """Pivot a synthetic-control :class:`Dataset` into a ``(periods x (1 + n_donors))`` matrix.

    The treated unit is column 0. Returns ``(Y, donor_names)``.
    """
    frame = ds.frame
    periods = sorted(frame["period"].unique())
    donors = sorted(u for u in frame["unit"].unique() if u != "treated_region")
    cols = ["treated_region"] + donors
    pivot = frame.pivot(index="period", columns="unit", values="outcome").loc[periods, cols]
    return pivot.to_numpy(dtype=float), donors


def demand_series(n: int = 365, seed: int = 0) -> Dataset:
    """Daily demand with trend, weekly and annual seasonality and promotion spikes."""
    rng = np.random.default_rng(seed)
    day = np.arange(n, dtype=float)
    promo = (rng.uniform(size=n) < 0.08).astype(float)
    weekly = 12.0 * np.sin(2.0 * np.pi * day / 7.0)
    annual = 18.0 * np.sin(2.0 * np.pi * day / 365.0)
    demand = 100.0 + 0.08 * day + weekly + annual + 25.0 * promo + rng.normal(scale=6.0, size=n)
    demand = np.maximum(demand, 0.0)
    frame = pd.DataFrame({"day": day, "demand": demand, "promo": promo,
                          "weekday": (day % 7).astype(int)})
    truth = {"mean": float(demand.mean()), "noise_sd": 6.0, "promo_lift": 25.0}
    return Dataset(
        name="demand_series",
        frame=frame,
        treatment="promo",
        outcome="demand",
        covariates=["day", "weekday"],
        truth=truth,
        description="Daily demand series for inventory / stochastic experiments.",
    )


def machine_failures(n_machines: int = 300, seed: int = 0, beta: float = 2.2, eta: float = 400.0,
                     censor_time: float = 320.0) -> Dataset:
    """Right-censored Weibull lifetimes of a machine fleet (reliability ground truth)."""
    rng = np.random.default_rng(seed)
    lifetimes = eta * (-np.log1p(-rng.uniform(size=n_machines))) ** (1.0 / beta)
    observed = np.minimum(lifetimes, censor_time)
    failed = (lifetimes <= censor_time).astype(int)
    frame = pd.DataFrame({"machine": np.arange(n_machines), "time": observed, "failed": failed})
    truth = {
        "beta": float(beta),
        "eta": float(eta),
        "mttf": float(eta * math.gamma(1.0 + 1.0 / beta)),
        "censor_time": float(censor_time),
        "censoring_rate": float(1.0 - failed.mean()),
    }
    return Dataset(
        name="machine_failures",
        frame=frame,
        treatment="failed",
        outcome="time",
        covariates=[],
        truth=truth,
        description="Right-censored Weibull failure times for maintenance planning.",
    )



def staggered_rollout(
    n_units: int = 150,
    n_periods: int = 10,
    cohorts: Tuple[int, ...] = (4, 7),
    shares: Optional[Tuple[float, ...]] = None,
    effect_slope: float = 0.5,
    noise: float = 0.6,
    seed: int = 0,
) -> Dataset:
    """Panel with staggered adoption: units start treatment at different cohort times.

    The treatment effect grows with exposure: for a unit in cohort ``g`` the effect at
    period ``t >= g`` is ``effect_slope * (t - g + 1)``; never-treated units keep 0.
    Outcomes include unit and time fixed effects, so static TWFE is inconsistent under
    this dynamic heterogeneity while Callaway-Sant'Anna group-time ATTs are identified.
    """
    rng = np.random.default_rng(seed)
    cohorts = tuple(int(g) for g in cohorts)
    if len(cohorts) == 0:
        raise ValueError("cohorts must not be empty")
    if any((g <= 0 or g >= n_periods) for g in cohorts):
        raise ValueError("cohorts must lie strictly inside the panel periods")
    if shares is None:
        treated_share = 0.7
        shares = tuple(treated_share / len(cohorts) for _ in cohorts)
    shares = tuple(float(s) for s in shares)
    if len(shares) != len(cohorts) or any(s < 0 for s in shares) or sum(shares) > 1.0 + 1e-9:
        raise ValueError("shares must have one non-negative entry per cohort with sum <= 1")
    probs = list(shares) + [max(0.0, 1.0 - sum(shares))]
    choices = list(cohorts) + [np.inf]
    cohort_of = rng.choice(len(choices), size=n_units, p=np.array(probs) / sum(probs))
    first = np.array([choices[i] for i in cohort_of], dtype=float)
    unit_fe = rng.normal(scale=1.5, size=n_units)
    time_fe = np.linspace(0.0, 1.0, n_periods)
    rows = []
    att_gt: Dict[Tuple[int, int], float] = {}
    for i in range(n_units):
        for t in range(n_periods):
            treated = 1.0 if (np.isfinite(first[i]) and t >= first[i]) else 0.0
            effect = 0.0
            if treated:
                effect = effect_slope * (t - int(first[i]) + 1)
                att_gt[(int(first[i]), int(t))] = float(effect)
            y = 2.0 + unit_fe[i] + time_fe[t] + effect + rng.normal(scale=noise)
            rows.append((i, t, treated, float(first[i]), y))
    frame = pd.DataFrame(rows, columns=["unit", "period", "treated", "first_treat", "outcome"])
    finite = first[np.isfinite(first)]
    counts = {int(g): int(np.sum(finite == g)) for g in cohorts}
    total = max(sum(counts.values()), 1)
    overall = 0.0
    for g in cohorts:
        vals = [v for (gg, _), v in att_gt.items() if gg == g]
        if vals:
            overall += counts[g] / total * float(np.mean(vals))
    event: Dict[int, float] = {}
    for rel in sorted({t - g for (g, t) in att_gt}):
        nums = [att_gt[(g, g + rel)] * counts[g] for g in cohorts if (g, g + rel) in att_gt]
        dens = [counts[g] for g in cohorts if (g, g + rel) in att_gt]
        if dens:
            event[int(rel)] = float(sum(nums) / sum(dens))
    truth = {
        "overall_att": float(overall),
        "att_gt": att_gt,
        "event_study": event,
        "cohorts": cohorts,
        "cohort_sizes": counts,
        "effect_slope": float(effect_slope),
    }
    return Dataset(
        name="staggered_rollout",
        frame=frame,
        treatment="treated",
        outcome="outcome",
        covariates=["unit", "period"],
        truth=truth,
        description="Staggered adoption panel with dynamic treatment effects and two-way fixed effects.",
    )


def treated_failures(
    n_units: int = 500,
    seed: int = 0,
    hazard_ratio: float = 0.6,
    beta_age: float = 0.5,
    baseline_mean_life: float = 300.0,
    admin_censor: float = 600.0,
    loss_followup_mean: float = 1200.0,
) -> Dataset:
    """Randomised maintenance programme with time-to-failure outcomes (Cox / RMST).

    Unit ``i`` has an exponential baseline hazard with linear predictor
    ``log(hazard_ratio) * T + beta_age * age`` (age is standardised). Failures are subject
    to administrative censoring at ``admin_censor`` and random loss to follow-up.
    """
    rng = np.random.default_rng(seed)
    if hazard_ratio <= 0 or baseline_mean_life <= 0 or admin_censor <= 0 or loss_followup_mean <= 0:
        raise ValueError("hazard_ratio, baseline_mean_life, admin_censor and loss_followup_mean must be positive")
    T = (rng.uniform(size=n_units) < 0.5).astype(float)
    age = rng.normal(size=n_units)
    criticality = rng.normal(size=n_units)
    rate0 = 1.0 / baseline_mean_life
    lp = np.log(hazard_ratio) * T + beta_age * age
    latent = rng.exponential(scale=1.0, size=n_units) / (rate0 * np.exp(lp))
    loss = rng.exponential(scale=loss_followup_mean, size=n_units)
    time = np.minimum(np.minimum(latent, admin_censor), loss)
    event = (latent <= np.minimum(admin_censor, loss)).astype(int)
    frame = pd.DataFrame(
        {
            "unit": np.arange(n_units),
            "program": T,
            "age": age,
            "criticality": criticality,
            "time": time,
            "event": event,
        }
    )
    truth = {
        "hazard_ratio": float(hazard_ratio),
        "log_hazard_ratio": float(np.log(hazard_ratio)),
        "beta_age": float(beta_age),
        "lambda_control": float(rate0),
        "trial_duration": float(admin_censor),
        "censoring_rate": float(1.0 - event.mean()),
        "n_events": int(event.sum()),
    }
    return Dataset(
        name="treated_failures",
        frame=frame,
        treatment="program",
        outcome="time",
        covariates=["age", "criticality"],
        truth=truth,
        description="Randomised maintenance trial with right-censored time-to-failure outcomes.",
    )




def intermittent_demand(n: int = 180, zero_prob: float = 0.7, mean_size: float = 6.0, seed: int = 0) -> Dataset:
    """Intermittent spare-parts demand: mostly zero periods with lumpy positive orders."""
    rng = np.random.default_rng(seed)
    if not (0.0 < zero_prob < 1.0):
        raise ValueError("zero_prob must lie in (0, 1)")
    if n < 10:
        raise ValueError("n must be >= 10")
    occurs = rng.uniform(size=n) >= zero_prob
    sizes = rng.gamma(shape=2.0, scale=mean_size / 2.0, size=n)
    demand = np.where(occurs, np.round(sizes), 0.0)
    frame = pd.DataFrame({"period": np.arange(n), "demand": demand, "occurred": occurs.astype(float)})
    truth = {
        "mean_demand": float(demand.mean()),
        "nonzero_rate": float(occurs.mean()),
        "mean_positive_size": float(demand[occurs].mean()) if occurs.any() else 0.0,
    }
    return Dataset(
        name="intermittent_demand",
        frame=frame,
        treatment="occurred",
        outcome="demand",
        covariates=["period"],
        truth=truth,
        description="Intermittent demand series for Croston-type forecasting.",
    )


GENERATORS = {
    "factory_energy": factory_energy,
    "maintenance_uplift": maintenance_uplift,
    "pricing_iv": pricing_iv,
    "line_yield_did": line_yield_did,
    "threshold_rdd": threshold_rdd,
    "synthetic_control_panel": synthetic_control_panel,
    "demand_series": demand_series,
    "machine_failures": machine_failures,
    "staggered_rollout": staggered_rollout,
    "treated_failures": treated_failures,
    "intermittent_demand": intermittent_demand,
}


def load(name: str, **kwargs: Any) -> Dataset:
    """Load a registered synthetic dataset by name, forwarding keyword arguments."""
    if name not in GENERATORS:
        raise KeyError(f"unknown dataset '{name}'; available: {sorted(GENERATORS)}")
    return GENERATORS[name](**kwargs)
