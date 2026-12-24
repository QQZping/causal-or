#!/usr/bin/env python3
"""Example 13: SPC charts, Nelson rules and process capability.

Run: python examples/13_spc_quality.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from causal_or.ops import nelson_rules, process_capability, xbar_r_chart


def main() -> None:
    rng = np.random.default_rng(0)
    subgroups = rng.normal(10.0, 1.0, size=(30, 5))
    subgroups[20:] += 2.0  # sustained mean shift of 2 sigma on the last 10 subgroups
    charts = xbar_r_chart(subgroups)
    print(charts["xbar"].summary())
    print(charts["r"].summary())
    means = subgroups.mean(axis=1)
    rules = nelson_rules(means, center=float(charts["xbar"].center), sigma=float(charts["xbar"].sigma))
    print("Nelson rule hits (rule, subgroup index):", [(r["rule"], r["index"]) for r in rules][:8])
    cap = process_capability(subgroups, lsl=7.0, usl=13.0)
    print(cap.summary())
    print("interpretation: Cp > 1 means the spread fits the specification; Cpk < Cp shows the shift.")

    # capability of a clean process on the same specification
    clean = rng.normal(10.0, 0.8, size=(30, 5))
    print(process_capability(clean, lsl=7.0, usl=13.0).summary())


if __name__ == "__main__":
    main()
