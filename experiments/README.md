# Experiments (not part of the causal_or package)

Exists only on the `experiment/bayesopt-setpoints` branch. A compact Bayesian optimization
prototype (Gaussian process + expected improvement) for tuning process set-points with
very few expensive plant trials. Status: prototype, no package integration.

## Findings

Three seeds, 40 evaluations per run on a noisy anisotropic 4-D quadratic (optimum 10.0 at
`(0.8, -0.6, 0.5, -0.4)`):

```
seed 0: BO best 9.542 | random(32) best 6.809
seed 1: BO best 9.382 | random(32) best 6.808
seed 2: BO best 8.511 | random(32) best 8.226
mean best: BO 9.145 vs random 7.281
```

A plain GP with fixed length scale already beats random search substantially at 40 noisy
evaluations in 4-D. On a multimodal surface with a narrow global peak the same prototype
gets trapped in the broad local optimum (tried during development), so a production
version would need hyperparameter marginal-likelihood fitting, multi-start, local
refinement and safety constraints (operating envelope, ramp limits, step-size penalties).
Parked until the prescriptive layer supports sequential design.
