"""Evaluation: metrics for causal estimates and the reproducible benchmark suite."""

from .metrics import (
    absolute_error,
    ate_error,
    coverage,
    interval_width,
    pehe,
    policy_regret,
    policy_value_from_cate,
    summarize_estimates,
)
from .benchmark import (
    benchmark_causal,
    benchmark_extended,
    benchmark_or,
    benchmark_prescriptive,
    estimator_registry,
    run_all_benchmarks,
    to_markdown,
)

__all__ = [
    "ate_error",
    "absolute_error",
    "pehe",
    "policy_value_from_cate",
    "policy_regret",
    "coverage",
    "interval_width",
    "summarize_estimates",
    "benchmark_causal",
    "benchmark_extended",
    "benchmark_or",
    "benchmark_prescriptive",
    "estimator_registry",
    "run_all_benchmarks",
    "to_markdown",
]
