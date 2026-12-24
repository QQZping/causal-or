#!/usr/bin/env python3
"""Build the static HTML dashboard from benchmark JSON results.

Usage:
    python scripts/build_dashboard.py --results benchmarks/results --out docs/dashboard.html
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_or.report import load_results, write_dashboard  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default=str(ROOT / "benchmarks" / "results"))
    parser.add_argument("--out", default=str(ROOT / "docs" / "dashboard.html"))
    args = parser.parse_args()
    results = load_results(args.results)
    if not results.get("causal", {}).get("summary"):
        print(f"no benchmark results found in {args.results}; run scripts/run_benchmarks.py first", file=sys.stderr)
        return 1
    path = write_dashboard(results, args.out)
    print(f"dashboard written to {path} ({Path(path).stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
