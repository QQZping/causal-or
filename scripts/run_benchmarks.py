#!/usr/bin/env python3
"""Run the full causal-or benchmark suite and write results + a Markdown report.

Usage:
    python scripts/run_benchmarks.py --out benchmarks/results --markdown benchmarks/REPORT.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_or.eval import run_all_benchmarks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "results"))
    parser.add_argument("--markdown", default=str(ROOT / "benchmarks" / "REPORT.md"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results = run_all_benchmarks(out_dir=args.out, seed=args.seed, write_markdown=args.markdown)
    meta = results["meta"]
    print(f"causal-or {meta['version']} benchmarks finished in {meta['runtime_s']:.2f}s (seed {meta['seed']})")
    print("\nCausal estimator summary (bias / RMSE / coverage):")
    for row in results["causal"]["summary"]:
        print(
            f"  {row['dataset']:<20s} {row['estimator']:<22s} "
            f"bias={row['bias']:+.4f} rmse={row['rmse']:.4f} coverage={row['coverage']}"
        )
    print("\nOR solvers:")
    for row in results["or"]["rows"]:
        print(f"  {row['model']:<32s} {row['metric']:<42s} {row['value']:.5g}")
    print("\nPrescriptive policies:")
    for row in results["prescriptive"]["rows"]:
        shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if v is not None}
        print("  " + str(shown))
    print(f"\nJSON written to {args.out}/; Markdown report at {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
