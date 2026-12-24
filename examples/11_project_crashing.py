#!/usr/bin/env python3
"""Example 11: CPM, PERT and minimum-cost project crashing.

Run: python examples/11_project_crashing.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_or.ops import cpm, crash_project, pert_estimate


def main() -> None:
    acts = {"A": (3, []), "B": (4, []), "C": (2, ["A", "B"]), "D": (3, ["C"])}
    res = cpm(acts)
    print(res.summary())
    print("total float:", res.total_float)
    print("free float :", res.free_float)

    pert = {
        "A": {"optimistic": 2, "most_likely": 3, "pessimistic": 7, "predecessors": []},
        "B": {"optimistic": 2, "most_likely": 4, "pessimistic": 9, "predecessors": []},
        "C": {"optimistic": 1, "most_likely": 2, "pessimistic": 5, "predecessors": ["A", "B"]},
        "D": {"optimistic": 2, "most_likely": 3, "pessimistic": 7, "predecessors": ["C"]},
    }
    out = pert_estimate(pert, deadline=11.0)
    print(f"\nPERT expected duration {out['expected_duration']:.2f} (sd {out['std_dev']:.2f}); "
          f"P(on time by 11) = {out['probability_on_time']:.3f}")

    limits = {"A": (2, 5.0), "B": (2, 2.0), "C": (1, 6.0), "D": (1, 9.0)}
    for target in (8.0, 7.0, 9.0):
        crash = crash_project(acts, limits, target)
        print(" " + crash.summary())


if __name__ == "__main__":
    main()
