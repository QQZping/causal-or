"""Operations research layer: LP, MILP, networks, scheduling, inventory, queueing, reliability.

Note: the subpackage is named ``ops`` (not ``or``) because ``or`` is a Python keyword and
could not be imported with dotted notation.
"""

from .lp import LPResult, solve_lp
from .milp import MILPResult, branch_and_bound, facility_location, knapsack, knapsack_dp
from .network import (
    MaxFlowResult,
    MinCostFlowResult,
    hungarian,
    max_flow,
    min_cost_flow,
    transportation,
)
from .scheduling import (
    FT06,
    FT06_OPTIMUM,
    JobShopResult,
    completion_times,
    decode_job_sequence,
    edd,
    flowshop_lower_bound,
    flowshop_makespan,
    giffler_thompson,
    job_shop_makespan,
    johnson,
    lpt,
    moore_hodgson,
    neh,
    random_job_shop_instance,
    simulated_annealing_job_shop,
    single_machine_metrics,
    spt,
    validate_job_shop,
    wspt,
)
from .inventory import (
    NewsvendorResult,
    SsPolicy,
    SsPolicySolver,
    eoq,
    eoq_total_cost,
    eoq_with_backorders,
    epq,
    newsvendor_cost,
    newsvendor_critical_fraction,
    newsvendor_empirical,
    newsvendor_normal,
    newsvendor_optimal_empirical,
    reorder_point,
    safety_stock,
)
from .reliability import (
    WeibullFit,
    age_replacement_interval,
    block_replacement_interval,
    expected_renewals,
    maintenance_plan_summary,
    mtbf,
    residual_life,
    weibull_fit,
)
from .stochastic import (
    RiskAverseNewsvendorResult,
    cvar,
    cvar_newsvendor,
    cvar_ru,
    mean_cvar_frontier,
    minimax_regret,
    risk_averse_frontier,
    value_at_risk,
    worst_case_expected_value,
)
from .sim import simulate_flowshop, simulate_inventory_ss, simulate_queue
from .forecast import (
    ForecastResult,
    bias,
    compare_forecasters,
    croston,
    error_summary,
    holt,
    holt_winters,
    mae,
    mape,
    mase,
    moving_average,
    rmse,
    rolling_origin_eval,
    seasonal_naive,
    ses,
)
from .lotsizing import (
    LotSizingResult,
    brute_force_lot_sizing,
    least_unit_cost,
    lot_for_lot,
    silver_meal,
    wagner_whitin,
)
from .mrp import MRP, MRPResult, low_level_codes
from .packing import (
    PackingResult,
    best_fit_decreasing,
    bin_packing_exact,
    bin_packing_lower_bound,
    cut_stock,
    first_fit_decreasing,
)
from .project import (
    CrashingResult,
    ProjectResult,
    cpm,
    crash_project,
    pert_estimate,
)
from .routing import (
    TSPResult,
    VRPResult,
    clarke_wright_savings,
    distance_matrix,
    held_karp_exact,
    mst_lower_bound,
    nearest_neighbour_tour,
    path_length,
    singleton_routes_distance,
    solve_tsp,
    sweep_algorithm,
    two_opt,
)
from .location import (
    KMedianResult,
    LocationResult,
    geometric_median,
    k_median,
    p_median_exact,
)
from .mdp import MDP, MDPResult
from .spc import (
    CapabilityResult,
    ControlChartResult,
    CusumResult,
    SHEWHART_CONSTANTS,
    c_chart,
    cusum_chart,
    ewma_chart,
    nelson_rules,
    p_chart,
    process_capability,
    u_chart,
    xbar_r_chart,
)
from .sampling import (
    acceptance_probability,
    aoql,
    average_outgoing_quality,
    average_total_inspection,
    find_single_sampling_plan,
    oc_curve,
    single_sampling_risks,
)
from .doe import (
    DOEResult,
    Design,
    alias_structure,
    analyze_factorial,
    central_composite_design,
    fractional_factorial,
    full_factorial,
    response_surface,
)
from .reliability_growth import (
    CrowAmsaaResult,
    crow_amsaa,
    duane,
    laplace_test,
    projected_failures,
    projected_mtbf,
)
from .queueing import (
    QueueMetrics,
    erlang_c,
    machine_repairman,
    mg1,
    mm1,
    mm1k,
    mmc,
    optimal_servers,
)

__all__ = [
    "LPResult", "solve_lp",
    "MILPResult", "branch_and_bound", "facility_location", "knapsack", "knapsack_dp",
    "MaxFlowResult", "MinCostFlowResult", "hungarian", "max_flow", "min_cost_flow", "transportation",
    "FT06", "FT06_OPTIMUM", "JobShopResult", "completion_times", "decode_job_sequence", "edd",
    "flowshop_lower_bound", "flowshop_makespan", "giffler_thompson", "job_shop_makespan", "johnson",
    "lpt", "moore_hodgson", "neh", "random_job_shop_instance", "simulated_annealing_job_shop",
    "single_machine_metrics", "spt", "validate_job_shop", "wspt",
    "NewsvendorResult", "SsPolicy", "SsPolicySolver", "eoq", "eoq_total_cost", "eoq_with_backorders",
    "epq", "newsvendor_cost", "newsvendor_critical_fraction", "newsvendor_empirical",
    "newsvendor_normal", "newsvendor_optimal_empirical", "reorder_point", "safety_stock",
    "QueueMetrics", "erlang_c", "machine_repairman", "mg1", "mm1", "mm1k", "mmc", "optimal_servers",
    "WeibullFit", "age_replacement_interval", "block_replacement_interval", "expected_renewals",
    "maintenance_plan_summary", "mtbf", "residual_life", "weibull_fit",
    "RiskAverseNewsvendorResult", "cvar", "cvar_newsvendor", "cvar_ru", "mean_cvar_frontier",
    "minimax_regret", "risk_averse_frontier", "value_at_risk", "worst_case_expected_value",
    "simulate_flowshop", "simulate_inventory_ss", "simulate_queue",
    "ForecastResult", "bias", "compare_forecasters", "croston", "error_summary", "holt",
    "holt_winters", "mae", "mape", "mase", "moving_average", "rmse", "rolling_origin_eval",
    "seasonal_naive", "ses",
    "LotSizingResult", "brute_force_lot_sizing", "least_unit_cost", "lot_for_lot",
    "silver_meal", "wagner_whitin",
    "MRP", "MRPResult", "low_level_codes",
    "PackingResult", "best_fit_decreasing", "bin_packing_exact", "bin_packing_lower_bound",
    "cut_stock", "first_fit_decreasing",
    "CrashingResult", "ProjectResult", "cpm", "crash_project", "pert_estimate",
    "TSPResult", "VRPResult", "clarke_wright_savings", "distance_matrix", "held_karp_exact",
    "mst_lower_bound", "nearest_neighbour_tour", "path_length", "singleton_routes_distance",
    "solve_tsp", "sweep_algorithm", "two_opt",
    "KMedianResult", "LocationResult", "geometric_median", "k_median", "p_median_exact",
    "MDP", "MDPResult",
    "CapabilityResult", "ControlChartResult", "CusumResult", "SHEWHART_CONSTANTS", "c_chart",
    "cusum_chart", "ewma_chart", "nelson_rules", "p_chart", "process_capability", "u_chart",
    "xbar_r_chart",
    "acceptance_probability", "aoql", "average_outgoing_quality", "average_total_inspection",
    "find_single_sampling_plan", "oc_curve", "single_sampling_risks",
    "DOEResult", "Design", "alias_structure", "analyze_factorial", "central_composite_design",
    "fractional_factorial", "full_factorial", "response_surface",
    "CrowAmsaaResult", "crow_amsaa", "duane", "laplace_test", "projected_failures", "projected_mtbf",
]
