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
]
