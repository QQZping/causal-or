"""Synthetic industrial datasets with known ground truth."""

from .generators import (
    GENERATORS,
    Dataset,
    demand_series,
    factory_energy,
    line_yield_did,
    load,
    machine_failures,
    maintenance_uplift,
    pricing_iv,
    sc_panel_matrix,
    synthetic_control_panel,
    threshold_rdd,
)

__all__ = [
    "GENERATORS",
    "Dataset",
    "load",
    "factory_energy",
    "maintenance_uplift",
    "pricing_iv",
    "line_yield_did",
    "threshold_rdd",
    "synthetic_control_panel",
    "sc_panel_matrix",
    "demand_series",
    "machine_failures",
]
