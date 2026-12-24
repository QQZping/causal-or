#!/usr/bin/env python3
"""Example 03: job-shop scheduling on FT06 with simulated annealing.

Run: python examples/03_jobshop_sa_ft06.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_or.ops import FT06, FT06_OPTIMUM, giffler_thompson, simulated_annealing_job_shop


def main() -> None:
    baseline = giffler_thompson(FT06, rule="mwkr")
    print(f"FT06 (6x6), best known makespan = {FT06_OPTIMUM}")
    print(f"Giffler-Thompson (MWKR) baseline: {baseline.makespan:.0f}")
    for seed in (0, 1, 2):
        res = simulated_annealing_job_shop(FT06, n_iter=6000, seed=seed)
        gap = 100.0 * (res.makespan - FT06_OPTIMUM) / FT06_OPTIMUM
        print(f"SA seed {seed}: makespan {res.makespan:.0f} (gap {gap:.1f}%), {res.iterations} iterations, "
              f"{len(res.history) - 1} improvements")
    best = simulated_annealing_job_shop(FT06, n_iter=6000, seed=0)
    print("sequence:", best.sequence)


if __name__ == "__main__":
    main()
