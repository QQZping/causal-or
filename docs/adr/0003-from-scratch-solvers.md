# ADR 0003 — From-scratch OR solvers with independent reference checks

- Status: accepted
- Date: 2026-12-24

## Context

For a project whose value proposition is "understandable, auditable industrial OR", the
quick path would be to wrap `scipy.optimize.linprog`, `scipy.optimize.milp` and
`networkx.max_flow`. That hides the algorithms and makes the package a thin facade. On
the other hand, writing production-grade solvers from scratch carries correctness risk.

## Decision

Implement the core algorithms from first principles in `causal_or.ops`:

- two-phase simplex with an automatic Bland fallback for degenerate cycling,
  dual extraction from the final tableau, and a known cycling counterexample (Beale) as
  a regression test;
- depth-first branch-and-bound over the simplex relaxation for MILP;
- Edmonds-Karp max flow, successive-shortest-path min-cost flow, Hungarian assignment;
- knapsack by both branch-and-bound and exact DP, facility location as a MILP;
- single-machine rules, Johnson, NEH, LPT, Giffler-Thompson and simulated annealing;
- EOQ/EPQ/newsvendor, finite-horizon (s, S) backward induction, queueing formulas,
  Weibull MLE with analytic gradient, renewal function by discrete convolution;
- risk measures and the CVaR newsvendor LP.

Every solver is validated in tests against an *independent* reference: scipy's HiGHS on
random LP/MILP instances, brute-force enumeration for small assignment/facility
instances, closed-form queueing identities and Little's law, Poisson renewal counts for
the exponential case, finite-difference checks of dual prices, and simulated vs analytic
throughput on the same instances.

## Consequences

- The test suite doubles as a correctness specification (285 tests at v0.9).
- Performance is adequate for teaching-sized instances, not for large industrial LPs.
  The README states this explicitly; `scipy` is intentionally not a drop-in fallback.
- When a solver is mathematically fragile (degenerate LP, zero-variance columns, tiny
  bandwidth windows) it returns a status or raises a specific `ValueError` rather than
  returning silently wrong numbers.
