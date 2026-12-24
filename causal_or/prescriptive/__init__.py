"""Prescriptive layer: turn causal estimates into decisions.

Modules
-------
- :mod:`allocation`  budget-constrained targeting from heterogeneous effect estimates
- :mod:`pricing`     causal demand estimation (OLS / IV) and optimal pricing
- :mod:`maintenance` maintenance portfolio selection and multi-period scheduling
"""

from .allocation import (
    UpliftAllocationResult,
    allocate_divisible,
    allocate_indivisible_dp,
    allocate_indivisible_greedy,
    compare_allocation_policies,
)
from .pricing import DemandEstimate, LinearDemandModel, PricingResult
from .maintenance import (
    MaintenanceSchedule,
    compare_targeting_vs_blanket,
    schedule_maintenance,
    select_maintenance_portfolio,
)

__all__ = [
    "UpliftAllocationResult",
    "allocate_divisible",
    "allocate_indivisible_dp",
    "allocate_indivisible_greedy",
    "compare_allocation_policies",
    "DemandEstimate",
    "LinearDemandModel",
    "PricingResult",
    "MaintenanceSchedule",
    "compare_targeting_vs_blanket",
    "schedule_maintenance",
    "select_maintenance_portfolio",
]
