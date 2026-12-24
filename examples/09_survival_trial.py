#!/usr/bin/env python3
"""Example 09: time-to-failure analysis of a maintenance trial (Cox, RMST, log-rank).

Run: python examples/09_survival_trial.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_or.causal import cox_ph, kaplan_meier, logrank_test, rmst_difference
from causal_or.datasets import load


def main() -> None:
    ds = load("treated_failures", n_units=1000, seed=0)
    f = ds.frame
    time, event, program = f["time"].to_numpy(), f["event"].to_numpy(), f["program"].to_numpy()
    print(f"{ds.name}: n={len(f)}, events={int(event.sum())}, censoring {100 * ds.truth['censoring_rate']:.1f}%")
    print(f"true hazard ratio {ds.truth['hazard_ratio']}, beta(age) {ds.truth['beta_age']}")

    km = kaplan_meier(time, event)
    print("\n" + km.summary())

    cox = cox_ph(f[["program", "age"]].to_numpy(), time, event, names=["program", "age"])
    print("\n" + cox.summary())

    rmst = rmst_difference(time, event, program, tau=300.0)
    print(f"\nRMST gain up to tau=300 days: {rmst['difference']:.1f} days "
          f"(95% CI [{rmst['ci_low']:.1f}, {rmst['ci_high']:.1f}], p={rmst['p_value']:.2g})")
    print(logrank_test(time, event, program).summary())


if __name__ == "__main__":
    main()
