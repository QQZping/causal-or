# Roadmap

This file records what is intentionally in scope for the 1.0 line and what is left for
later. For what already exists see [CHANGELOG.md](CHANGELOG.md) and [docs/api.md](docs/api.md).

## In scope for 1.0

- Causal estimation: IPW, matching, regression adjustment, meta-learners, AIPW, DML PLR,
  DiD (2x2 / TWFE / event study), IV/2SLS, sharp RDD, synthetic control, uplift metrics,
  policy value, sensitivity analysis, refutation tests, balance diagnostics, PC algorithm.
- OR: simplex LP, branch-and-bound MILP, network flows, scheduling (single machine, flow
  shop, job shop), inventory, queueing, reliability, risk measures, discrete-event
  simulation.
- Prescriptive: uplift allocation, causal pricing, maintenance scheduling.
- Evaluation: metrics, three benchmark suites, Markdown report, HTML dashboard, CLI.
- Documentation: architecture, math notes, tutorials, API overview, ADRs, release notes.

## Explicitly out of scope (documented limitations, not bugs)

- **Large-scale optimisation.** Dense simplex and DFS branch-and-bound are teaching-grade;
  there is no cut generation, no interior point method, no warm starts. Use HiGHS/Gurobi
  for real-scale models.
- **General causal graphs with latent variables.** The PC algorithm assumes causal
  sufficiency and linear-Gaussian tests; FCI/RFCI and non-Gaussian CI tests are not
  implemented.
- **Time-series causal inference.** No synthetic DiD, no synthetic control with staggered
  adoption, no Toda-Yamamoto/Granger machinery.
- **Real datasets.** Only synthetic generators ship; loading your own CSV is one line of
  pandas but no data adapters are provided.

## Possible next steps

- Instrumented causal forest / honest causal trees (`experiment/causal-forest` branch has
  an unfinished prototype).
- Reinforcement learning for dynamic scheduling (`experiment/rl-scheduling` branch).
- Gaussian-process / kernel DML (`experiment/gp-dml` branch).
- Staggered DiD estimators (Callaway–Sant'Anna, Sun–Abraham).
- Sensitivity analysis: Oster's delta, matching-based Rosenbaum bounds beyond the sign test.
- Optional plotting helpers (`viz` extra) for love plots and Qini curves.
- Packaging: publish to PyPI, add pre-commit hooks.

## Versioning

Semantic versioning. Breaking API changes only at major versions; the 0.x series may
change function signatures with a changelog note. Every release is tagged on `main` with
annotated notes in `docs/releases/`.
