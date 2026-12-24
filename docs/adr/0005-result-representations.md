# ADR 0005 — Rich result objects for humans, flat dict rows for machines

- Status: accepted
- Date: 2026-12-24

## Context

A result such as "the effect is 2.1 ± 0.2" carries extra structure: estimand name,
method name, CI bounds, p-value, diagnostics. Downstream consumers have conflicting
needs: notebooks and the CLI want rich objects with `summary()` methods; benchmarks and
dashboards want flat, JSON-serialisable rows that diff nicely and tabulate easily.

## Decision

Use two representations and convert explicitly:

- **Rich dataclasses** for interactive use: `CausalEstimate`, `WeibullFit`, `RDResult`,
  `SsPolicy`, `SyntheticControlResult`, `EventStudyResult`, `QueueMetrics`,
  `MaintenanceSchedule`, `PricingResult`, `UpliftAllocationResult`, `RefutationResult`.
  Each provides `summary()` and, where relevant, `to_dict()`.
- **Flat dict rows** for the benchmark layer: `{"dataset", "estimator", "estimate",
  "truth", "error", "se", "ci_low", "ci_high", "covered", "runtime_ms"}` and similar for
  OR checks and prescriptive studies. Only plain Python scalars are stored so
  `json.dumps` works without custom encoders. Where numpy scalars can leak (for example
  `np.float64` from `qini_coefficient`), the producer casts with `float()`.

The dashboard and Markdown report are pure functions of those flat rows.

## Consequences

- Dashboards and reports are deterministic renderings; bugs are isolated to rendering.
- Every benchmark result JSON is diffable between commits and releases.
- Adding a metric means adding a key to both the row producer and the renderer; the
  renderer ignores unknown keys and displays missing keys as `-`.
