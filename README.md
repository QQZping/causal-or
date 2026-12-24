# causal-or

**Industrial Operations Research x Causal Inference** — a from-scratch Python workbench that
estimates causal effects from observational plant data and feeds them into optimization,
scheduling, inventory, reliability and simulation models.

> Status: bootstrapping. The package structure, estimators and benchmarks land incrementally
> across the v0.x -> v1.0 release train. See `CHANGELOG.md` and `ROADMAP.md`.

## Why

Most industrial analytics stacks stop at prediction. A predictive-maintenance score tells you
*who* will fail; it does not tell you whether an intervention *causes* a failure to be avoided,
nor how to allocate a limited maintenance budget across a fleet. `causal-or` closes that loop:

1. **Causal layer** — propensity scores, IPW, matching, doubly robust AIPW, double/debiased ML,
   DiD, IV, RDD, synthetic control, uplift modelling, sensitivity analysis and refutation tests.
2. **OR layer** — LP / MILP, network flows, scheduling, inventory, queueing, reliability and
   stochastic programming, all implemented from first principles (numpy/scipy for numerics only).
3. **Prescriptive layer** — turns causal estimates into decisions: budget-constrained uplift
   allocation, causal price optimization, set-point optimization and maintenance scheduling.

## Quick start

```bash
pip install -e ".[viz]"
python -m unittest discover -s tests -v
```

## License

MIT — see `LICENSE`.
