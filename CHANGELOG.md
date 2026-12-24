# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-24

### Added
- Repository bootstrap: package metadata, MIT license, Makefile, citation file.
- `causal_or.causal.base`: `CausalEstimate` result object (SE, CI, p-value, summary, serialisation),
  input validation, bootstrap helper.
- `causal_or.causal.propensity`: Newton-Raphson logistic propensity model, overlap diagnostics,
  propensity trimming, Kish effective sample size, `IPWEstimator` for ATE/ATT with Hajek or
  Horvitz-Thompson weights and influence-function standard errors.
- `causal_or.causal.outcome`: OLS with HC1 robust errors, ridge regression, regression adjustment
  (with optional treatment-covariate interactions and delta-method SE), and the T-, S- and
  X-learners for heterogeneous treatment effects.
- `causal_or.causal.matching`: k-nearest-neighbour matching on the propensity score or
  standardised covariates (with/without replacement, calipers, pair bootstrap SE).
- 33 unit tests covering identification, numerical agreement with closed-form OLS and
  statistical consistency on synthetic DGPs.

[Unreleased]: https://github.com/QQZping/causal-or/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/QQZping/causal-or/releases/tag/v0.1.0
