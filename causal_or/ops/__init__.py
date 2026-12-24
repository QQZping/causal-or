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
]
