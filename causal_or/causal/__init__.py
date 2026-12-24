"""Causal inference primitives: estimates, validation helpers, propensity and estimators."""

from .base import CausalEstimate, as_2d, check_inputs, add_intercept, bootstrap_se
from .propensity import (
    PropensityModel,
    IPWEstimator,
    overlap_summary,
    clip_propensity,
    effective_sample_size,
)
from .outcome import (
    OLSResult,
    ols_fit,
    RidgeRegressor,
    RegressionAdjustment,
    TLearner,
    SLearner,
    XLearner,
)
from .matching import NearestNeighborMatching
from .dr import AIPWEstimator, naive_difference
from .dml import DoubleMLPLR
from .did import DiD2x2, EventStudyResult, TwoWayFixedEffects, event_study
from .iv import IV2SLS, wald_iv_estimate
from .rdd import LocalLinearRDD, RDResult, bandwidth_loocv, density_balance_test, kernel_weights, local_linear_at
from .synth import SyntheticControl, SyntheticControlResult
from .sensitivity import (
    RosenbaumResult,
    e_value_rr,
    e_value_standardized,
    minimum_detectable_bias,
    rosenbaum_bounds,
)
from .refute import (
    RefutationResult,
    refute_placebo_outcome,
    refute_placebo_treatment,
    refute_random_confounder,
    refute_subset,
    run_refutations,
    summarize_refutations,
)
from .diagnostics import (
    balance_summary,
    overlap_histogram,
    smd_table,
    standardized_mean_difference,
    weighted_smd_table,
)
from .discovery import (
    CausalGraph,
    partial_correlation,
    pc_algorithm,
    structural_hamming_distance,
)
from .uplift import (
    UpliftModel,
    PolicyValue,
    auuc,
    best_threshold,
    evaluate_policy,
    qini_coefficient,
    qini_curve,
    random_auuc,
    uplift_at_k,
)

__all__ = [
    "CausalEstimate",
    "as_2d",
    "check_inputs",
    "add_intercept",
    "bootstrap_se",
    "PropensityModel",
    "IPWEstimator",
    "overlap_summary",
    "clip_propensity",
    "effective_sample_size",
    "OLSResult",
    "ols_fit",
    "RidgeRegressor",
    "RegressionAdjustment",
    "TLearner",
    "SLearner",
    "XLearner",
    "NearestNeighborMatching",
    "AIPWEstimator",
    "naive_difference",
    "DoubleMLPLR",
    "DiD2x2",
    "EventStudyResult",
    "TwoWayFixedEffects",
    "event_study",
    "IV2SLS",
    "wald_iv_estimate",
    "LocalLinearRDD",
    "RDResult",
    "bandwidth_loocv",
    "density_balance_test",
    "kernel_weights",
    "local_linear_at",
    "SyntheticControl",
    "SyntheticControlResult",
    "RosenbaumResult",
    "e_value_rr",
    "e_value_standardized",
    "minimum_detectable_bias",
    "rosenbaum_bounds",
    "RefutationResult",
    "refute_placebo_outcome",
    "refute_placebo_treatment",
    "refute_random_confounder",
    "refute_subset",
    "run_refutations",
    "summarize_refutations",
    "balance_summary",
    "overlap_histogram",
    "smd_table",
    "standardized_mean_difference",
    "weighted_smd_table",
    "CausalGraph",
    "partial_correlation",
    "pc_algorithm",
    "structural_hamming_distance",
    "UpliftModel",
    "PolicyValue",
    "auuc",
    "best_threshold",
    "evaluate_policy",
    "qini_coefficient",
    "qini_curve",
    "random_auuc",
    "uplift_at_k",
]
