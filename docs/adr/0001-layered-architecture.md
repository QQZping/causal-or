# ADR 0001 — Layered architecture around a single estimate contract

- Status: accepted
- Date: 2026-12-24

## Context

The repository mixes two disciplines that usually live in separate codebases: causal
inference (statistical estimation) and operations research (optimisation, scheduling,
queueing, reliability). Without a boundary, optimisation code tends to grow statistical
helpers and estimation code tends to grow solver calls, and neither can be tested or
reused independently.

## Decision

We structure the package into five layers with a one-directional dependency graph:
`ops` (independent) -> `causal` (independent of ops) -> `prescriptive` (depends on both)
-> `datasets` (independent, consumed by tests, benchmarks and prescriptive) -> `eval` /
`report` / `cli` (composition roots).

Every causal estimator returns the same `CausalEstimate` dataclass. The prescriptive
layer consumes either `CausalEstimate` objects or per-unit effect arrays (`cate`), never
estimator internals. The OR layer consumes plain arrays and cost/budget parameters.

## Consequences

- `ops` can be read as a standalone library and tested without statistical concepts.
- The dashboard, benchmarks and refutations are written once against `CausalEstimate`.
- Prescriptive code must document the sign convention of the effect it consumes (for
  example "downtime avoided" is positive in `maintenance_uplift`).
- Some duplication is accepted: for example `causal_or.prescriptive.pricing` fits 2SLS
  directly instead of importing `IV2SLS`, because it needs the covariance of the
  intercept and the slope rather than a single LATE coefficient.
