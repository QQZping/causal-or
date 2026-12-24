# Experiments (not part of the causal_or package)

This directory exists only on the `experiment/causal-forest` branch. It contains an
unfinished prototype of a randomized causal-tree ensemble ("causal forest") used to test
whether a from-scratch implementation is worth adding to the 1.x line.

Status: prototype, not imported by the package, no API stability, no test coverage.

## Findings (first prototype)

On `maintenance_uplift` (n=4000, 1000 held out):

```
holdout PEHE  causal forest: 0.8426   T-learner: 0.0929
holdout Qini  causal forest: -37.70   T-learner: 24.11
```

The naive leaf estimator (raw treated-minus-control mean difference) leaves the baseline
outcome `mu0(x)` inside the leaf value, so splits spend their budget on the prognostic
part of `y` instead of treatment-effect heterogeneity, and leaf estimates are noisy at
min_leaf=25. A usable implementation needs honesty, a centred outcome (e.g. residuals from
an outcome model), propensity weighting and a variance estimator. Complexity does not look
justified yet: the T-learner on the same features already reaches PEHE 0.09, and the
cross-fitted AIPW / DML estimators cover the ATE side. Parked.
