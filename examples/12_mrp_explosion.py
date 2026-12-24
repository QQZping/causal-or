#!/usr/bin/env python3
"""Example 12: MRP explosion with netting, lead times and past-due exceptions.

Run: python examples/12_mrp_explosion.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causal_or.ops import MRP, low_level_codes


def main() -> None:
    # A = end product (2 x B, 1 x C); B = sub-assembly (3 x C)
    bom = {"A": [("B", 2), ("C", 1)], "B": [("C", 3)]}
    lead = {"A": 1, "B": 2, "C": 1}
    print("low-level codes:", low_level_codes(bom))
    mrp = MRP(bom, lead, lot_policy="lot_for_lot")
    res = mrp.plan({"A": [0, 10, 0, 20, 0]})
    print(res.summary())
    print("\ntime-phased records (periods 0..4):")
    for item in ("A", "B", "C"):
        rec = res.item(item)
        print(f"  {item}: gross     {rec['gross'].astype(int).tolist()}")
        print(f"     receipts  {rec['receipts'].astype(int).tolist()}")
        print(f"     releases  {rec['releases'].astype(int).tolist()}")
        print(f"     projected {rec['projected'].astype(int).tolist()}")
    print("\nexceptions:")
    for ex in res.exceptions:
        print(f"  {ex['item']} period {ex['period']}: {ex['type']} {ex['quantity']:.0f} units "
              f"(lead time {ex['required_lead_time']}) -> release clamped to period 0")

    # fixed lot size policy on a single item
    single = MRP({"X": []}, {"X": 0}, lot_policy="fixed", lot_size=50.0).plan({"X": [0, 30, 0, 80, 0]})
    print("\nfixed lot size 50:", single.item("X")["receipts"].tolist(), "projected", single.item("X")["projected"].tolist())


if __name__ == "__main__":
    main()
