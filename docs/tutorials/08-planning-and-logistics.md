# Tutorial 8 — Planning, forecasting, MRP, projects and routing

Walk through the planning chain of `causal_or.ops`: demand signal → lot sizes → material
plan → execution constraints (packing, projects, routes, locations, decisions).

## 1. Forecast the demand signal

```python
from causal_or.datasets import load
from causal_or.ops import compare_forecasters

ds = load("demand_series", n=220, seed=0)
y = ds.frame["demand"].to_numpy()
rows = compare_forecasters(
    y, ["ses", "holt", "seasonal_naive", "holt_winters"], initial_window=120, horizon=7, step=7,
    method_params={"holt_winters": {"season_length": 7}, "seasonal_naive": {"season_length": 7}},
    season_length_for_mase=7,
)
for r in rows:
    print(f"{r['method']:14s} RMSE {r['rmse']:7.3f}  MASE {r['mase']:.3f}")
```

Holt-Winters captures trend and weekly seasonality and beats seasonal naive and SES on
rolling-origin RMSE (ratio ≈ 0.886). For spare parts with many zero periods use
`croston` / SBA on `intermittent_demand`.

## 2. Turn demand into lot sizes

```python
from causal_or.ops import wagner_whitin, silver_meal, least_unit_cost, brute_force_lot_sizing
import numpy as np

d = np.array([10.0, 20.0, 0.0, 30.0, 40.0, 15.0])
ww = wagner_whitin(d, setup_cost=50.0, holding_cost=2.0)
print(ww.summary())
print("Silver-Meal:", silver_meal(d, 50.0, 2.0).total_cost, "LUC:", least_unit_cost(d, 50.0, 2.0).total_cost)
print("brute force:", brute_force_lot_sizing(d, 50.0, 2.0).total_cost)
```

Wagner-Whitin is exact for the uncapacitated problem and matches brute force; the
heuristics are upper bounds and useful when the horizon is long.

## 3. Explode the BOM (MRP)

```python
from causal_or.ops import MRP, low_level_codes

bom = {"A": [("B", 2), ("C", 1)], "B": [("C", 3)]}
print(low_level_codes(bom))                    # {'A': 0, 'B': 1, 'C': 2}
mrp = MRP(bom, lead_time={"A": 1, "B": 2, "C": 1})
plan = mrp.plan({"A": [0, 10, 0, 20, 0]})      # independent demand for end item A
print(plan.summary())
```

Things to notice: B and C are netted after A because of low-level codes; B's period-0
requirement needs a release in period -2, which is reported as a `past_due` exception and
clamped to period 0 so component requirements stay visible. Use
`MRP(..., lot_policy="fixed", lot_size=50)` for fixed order quantities, and
`safety_stock=...` to trigger earlier orders.

## 4. Fit the physical constraints

```python
from causal_or.ops import first_fit_decreasing, bin_packing_exact, cut_stock

items = [44, 24, 24, 22, 21, 17, 8, 8, 6, 6]
print(first_fit_decreasing(items, 100.0).summary())
print(bin_packing_exact(items, 100.0).summary())          # optimal, gap 0
print(cut_stock([40, 30, 20, 10], stock_length=100.0, kerf=2.0)["n_stock"])   # 2 bars with kerf
```

## 5. Plan the project

```python
from causal_or.ops import cpm, pert_estimate, crash_project

acts = {"A": (3, []), "B": (4, []), "C": (2, ["A", "B"]), "D": (3, ["C"])}
print(cpm(acts).summary())
print(crash_project(acts, {"A": (2, 5.0), "B": (2, 2.0), "C": (1, 6.0), "D": (1, 9.0)}, 8.0).summary())
```

CPM gives the critical path `B-C-D` (9 periods). To finish in 8, crash one period of the
cheapest critical activity: B at cost 2. The crashing LP respects parallel paths.

## 6. Route and locate

```python
import numpy as np
from causal_or.ops import (distance_matrix, solve_tsp, clarke_wright_savings, geometric_median, k_median)

rng = np.random.default_rng(0)
pts = rng.uniform(0, 100, size=(12, 2))
print(solve_tsp(pts, "nn_2opt").summary())
print(solve_tsp(pts, "exact").summary())          # Held-Karp reference for 12 nodes

dem = rng.integers(1, 8, size=12).astype(float); dem[0] = 0.0
print(clarke_wright_savings(distance_matrix(pts), dem, capacity=25.0).summary())

print(geometric_median(pts, weights=dem + 1.0).summary())
print(k_median(pts, 3, demands=dem + 1.0, seed=0).summary())
```

## 7. Decide under uncertainty (MDP)

```python
from causal_or.ops import MDP
import numpy as np

P = np.zeros((3, 2, 3))
P[0, 0, 1] = 1.0; P[1, 0, 2] = 1.0; P[2, 0, 2] = 1.0
for s in range(3):
    P[s, 1, s] = 1.0
R = np.zeros((3, 2)); R[2, 0] = 1.0
mdp = MDP(P, R, gamma=0.95)
print(mdp.value_iteration().summary())
print(mdp.policy_iteration().summary())
```

Both solvers recover the analytic values `(18.05, 19.0, 20.0)` and the same optimal policy.

## 8. Reproduce the checks

```bash
causal-or forecast --dataset demand_series
causal-or project --target 8
causal-or mrp
python scripts/run_benchmarks.py    # sections 2 and 4 of the report
```
