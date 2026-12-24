#!/usr/bin/env python3
"""Example 15: meta-analysis across plant trials with Egger's test and a forest table.

Run: python examples/15_meta_analysis.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from causal_or.causal import (
    cohens_d_from_means,
    egger_test,
    leave_one_out,
    pool_effects,
    risk_ratio_2x2,
)


def main() -> None:
    # five line trials reporting a reduction in defect rate as a risk ratio
    tables = [(12, 88, 20, 80), (9, 91, 18, 82), (15, 85, 22, 78), (7, 93, 14, 86), (11, 89, 19, 81)]
    logs, ses = [], []
    print("trial  risk_ratio  95% CI")
    for i, (a, b, c, d) in enumerate(tables, start=1):
        est = risk_ratio_2x2(a, b, c, d)
        logs.append(est["log_risk_ratio"])
        ses.append(est["se_log_rr"])
        print(f"  {i}      {est['risk_ratio']:.3f}    [{est['rr_ci_low']:.3f}, {est['rr_ci_high']:.3f}]")
    logs, ses = np.array(logs), np.array(ses)
    fixed = pool_effects(logs, ses=ses, method="fixed")
    random = pool_effects(logs, ses=ses, method="random")
    print("\n" + fixed.summary())
    print(random.summary())
    print("pooled risk ratio (random):", round(float(np.exp(random.estimate)), 3),
          "CI", [round(float(np.exp(random.ci_low)), 3), round(float(np.exp(random.ci_high)), 3)])
    print(egger_test(logs, ses=ses).summary())
    print("leave-one-out estimates:", [round(r["estimate"], 3) for r in leave_one_out(logs, ses=ses)])

    d = cohens_d_from_means(5.5, 2.0, 50, 4.5, 2.0, 50)
    print("\nCohen's d example:", {k: round(v, 3) for k, v in d.items()})


if __name__ == "__main__":
    main()
