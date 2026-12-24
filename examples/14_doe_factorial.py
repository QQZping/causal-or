#!/usr/bin/env python3
"""Example 14: factorial experiment and response-surface analysis.

Run: python examples/14_doe_factorial.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from causal_or.ops import (
    alias_structure,
    analyze_factorial,
    central_composite_design,
    fractional_factorial,
    full_factorial,
    response_surface,
)


def main() -> None:
    rng = np.random.default_rng(0)
    design = full_factorial(3)
    M = design.matrix
    y = 10.0 + 3.0 * M[:, 0] - 2.0 * M[:, 1] + 1.5 * M[:, 0] * M[:, 1] + rng.normal(scale=0.15, size=8)
    res = analyze_factorial(design, y)
    print(res.summary())
    print("active terms (alpha=0.05):", res.active_terms())

    half = fractional_factorial(["A", "B", "C", "D"], ["ABCDE"])
    print("\n2^(5-1) fraction:", half.matrix.shape, "resolution", half.meta["resolution"],
          "defining relation", half.meta["defining_relation"])
    print("aliases of A:", alias_structure(half)["A"])

    ccd = central_composite_design(2, alpha="rotatable", n_center=4)
    M2 = ccd.matrix
    y2 = (5.0 + 2.0 * M2[:, 0] - 1.0 * M2[:, 1] + 0.5 * M2[:, 0] * M2[:, 1]
          - 1.5 * M2[:, 0] ** 2 - 0.8 * M2[:, 1] ** 2 + rng.normal(scale=0.05, size=M2.shape[0]))
    rsm = response_surface(ccd, y2)
    print("\n" + rsm.summary())


if __name__ == "__main__":
    main()
