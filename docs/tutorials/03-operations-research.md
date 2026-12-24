# Tutorial 3 — The operations research layer

The `causal_or.ops` subpackage contains from-scratch solvers for the optimisation and
dynamic models an industrial engineer meets daily. Every example below can be run as-is.

## 1. Linear programming with duals

```python
from causal_or.ops import solve_lp

# maximise 3x + 5y  s.t.  x <= 4, 2y <= 12, 3x + 2y <= 18
r = solve_lp([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])
print(r.status, r.x, r.objective, r.duals, r.iterations)
# optimal [2, 6] objective 36, duals [0, 1.5, 1.0]
```

`duals[k]` is the shadow price of constraint `k` (change in the optimal objective per unit
relaxation of `b_k`). The solver supports `<=`, `>=`, `=` rows, minimisation with
`maximize=False`, and switches to Bland's rule automatically when degenerate pivots stall
(try Beale's cycling LP from `tests/test_lp.py`).

## 2. Integer programming

```python
from causal_or.ops import knapsack, knapsack_dp, branch_and_bound

values  = [10, 7, 15, 8, 9]
weights = [4, 2, 6, 3, 4]
r = knapsack(values, weights, 10)
print(r.objective, r.nodes, r.x)
print(knapsack_dp(values, weights, 10))   # exact DP reference
```

Both return the optimal value; `knapsack_dp` also returns the chosen items and is the
reference used by the tests. `branch_and_bound` solves general binary/integer programs with
inequality constraints and bounds.

## 3. Networks

```python
import numpy as np
from causal_or.ops import max_flow, min_cost_flow, transportation, hungarian

cap = np.zeros((6, 6))
for (u, v), c in {(0, 1): 16, (0, 2): 13, (1, 2): 10, (2, 1): 4, (1, 3): 12,
                  (3, 2): 9, (2, 4): 14, (4, 3): 7, (3, 5): 20, (4, 5): 4}.items():
    cap[u, v] = c
flow = max_flow(cap, 0, 5)
print(flow.value, flow.min_cut_capacity)      # 23.0 23.0

cost, shipment = transportation([[4, 8, 8], [2, 5, 5], [6, 3, 3]], [30, 40, 30], [20, 30, 50])
print(cost, shipment)

total, assign = hungarian([[8, 3, 9], [5, 6, 2], [7, 4, 6]])
print(total, assign)
```

## 4. Scheduling FT06 with simulated annealing

```python
from causal_or.ops import FT06, FT06_OPTIMUM, simulated_annealing_job_shop, giffler_thompson

base = giffler_thompson(FT06, rule="mwkr")
print("GT baseline:", base.makespan)
res = simulated_annealing_job_shop(FT06, n_iter=6000, seed=0)
print("SA:", res.makespan, "optimum:", FT06_OPTIMUM, "history points:", len(res.history))
```

With 6000 iterations the SA usually reaches 55 (the known optimum). Other single-machine
and flow-shop rules (`spt`, `edd`, `moore_hodgson`, `johnson`, `neh`, `lpt`) are in the
same module: see `docs/math/scheduling.md` for optimality arguments.

## 5. Inventory: newsvendor and (s, S) DP

```python
from causal_or.ops import newsvendor_normal, SsPolicySolver, eoq

res = newsvendor_normal(mu=100, sigma=20, cu=8, co=3)
print(res.quantity, res.expected_cost)        # ~113.3, expected cost

solver = SsPolicySolver(holding_cost=1.0, stockout_cost=6.0, fixed_order_cost=12.0, unit_cost=2.0,
                        demand_values=[0, 1, 2, 3, 4], demand_probs=[0.1, 0.25, 0.3, 0.2, 0.15],
                        horizon=6, x_max=14)
pol = solver.solve()
print("s =", pol.s, "S =", pol.S, "expected cost =", pol.expected_cost)
print("best fixed (s,S):", min(solver.evaluate(s, S) for s in range(-1, 9) for S in range(s + 1, 12)))
```

## 6. Queueing and staffing

```python
from causal_or.ops import mm1, mmc, mg1, machine_repairman, optimal_servers, simulate_queue

for name, m in [("M/M/1", mm1(2.0, 3.0)),
                ("M/M/3", mmc(4.0, 1.5, 3)),
                ("M/G/1", mg1(2.0, 3.0, sigma_service=0.5)),
                ("repairman", machine_repairman(10, 0.05, 1.0, 2))]:
    print(f"{name:10s}", m.summary())

best = optimal_servers(lam=4.0, mu=1.5, c_min=1, c_max=10, cost_server=1.0, cost_wait=10.0)
print("best servers:", best["best_c"], "cost:", round(best["best_cost"], 2))

sim = simulate_queue(4.0, 1.5, c=3, n_customers=40000, seed=0)
print("simulated Wq:", round(sim["Wq"], 4), "theory:", round(mmc(4.0, 1.5, 3).Wq, 4))
```

## 7. Reliability and maintenance intervals

```python
from causal_or.datasets import load
from causal_or.ops import weibull_fit, maintenance_plan_summary

ds = load("machine_failures", n_machines=400, seed=0)
f = ds.frame
fit = weibull_fit(f["time"].to_numpy(), censored=(f["failed"] == 0).to_numpy())
print(fit.summary())
plan = maintenance_plan_summary(fit, cost_corrective=400.0, cost_preventive=100.0)
print("age replacement:", {k: round(v, 2) for k, v in plan["age_replacement"].items()})
print("block replacement:", {k: round(v, 2) for k, v in plan["block_replacement"].items()})
```

## 8. Risk and simulation

```python
from causal_or.ops import cvar_newsvendor, risk_averse_frontier, minimax_regret, simulate_inventory_ss
import numpy as np

rng = np.random.default_rng(0)
demand = rng.gamma(shape=4.0, scale=15.0, size=1000)
for row in risk_averse_frontier(demand, cu=8.0, co=3.0, alphas=[0.5, 0.9, 0.99]):
    print(row)

print(minimax_regret([[100, 80, 40], [70, 90, 50], [30, 60, 70]]))
```

## Where the numbers come from

`docs/math/optimization.md`, `scheduling.md`, `inventory-queueing.md` and
`reliability-stochastic.md` derive every formula and point to the test that verifies it.
