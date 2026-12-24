# Experiments (not part of the causal_or package)

Exists only on the `experiment/gp-dml` branch. Kernel-ridge (Gaussian process) nuisance
learners for the partially linear DML estimator, compared against the linear ridge DML on
a nonlinear DGP. Status: prototype.

## Findings

12 replications on `y = 1.2 T + 2 cos(x0) + 1.5 x1^2 + eps`, `T = 0.5 sin(1.5 x0) + 0.4 x1^2 + v`
(n = 600, 5-fold cross-fitting):

```
ridge DML : bias +1.9832  rmse 1.9856
kernel DML: bias -0.0069  rmse 0.0544
```

Linear ridge nuisance learners cannot partial out the nonlinear g(x) and m(x); the
orthogonality of the DML score does not rescue a first stage that misses most of the
signal. A closed-form RBF kernel ridge (O(n^3) per fold, fine up to n ~ 1500) fixes it
almost completely. Strong candidate for 1.1: ship `KernelRidge` as an optional nuisance
learner with a subsample/inducing-point approximation for larger n. Kept on an experiment
branch until the scaling story is designed.
