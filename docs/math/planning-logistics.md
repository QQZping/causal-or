# Planning, logistics and decision models

Code: `causal_or/ops/{forecast,lotsizing,mrp,packing,project,routing,location,mdp}.py`.

## 1. Demand forecasting (`forecast.py`)

Notation: series `y_1..y_n`, level `l_t`, trend `b_t`, seasonal factor `s_t` with period
`m`, smoothing parameters `alpha, beta, gamma in [0, 1]`.

| Method | Recursion | Forecast `h` steps ahead |
| --- | --- | --- |
| SES | `l_t = a y_t + (1-a) l_{t-1}` | `l_n` |
| Holt | `l_t = a y_t + (1-a)(l_{t-1}+b_{t-1})`, `b_t = b (l_t-l_{t-1}) + (1-b) b_{t-1}` | `l_n + h b_n` |
| Holt-Winters additive | `l_t = a(y_t - s_{t-m}) + (1-a)(l_{t-1}+b_{t-1})`, `s_t = g(y_t - l_t) + (1-g) s_{t-m}` | `l_n + h b_n + s_{n+h-m}` |
| Holt-Winters multiplicative | same with `y_t / s_{t-m}` and `s_t = g(y_t / l_t) + (1-g) s_{t-m}` | `(l_n + h b_n) s_{n+h-m}` |
| Seasonal naive | — | `y_{n+h-m}` |
| Moving average | mean of last `w` values | last mean |
| Croston | on non-zero demands only: `z_t = a y_t + (1-a) z_{t-1}`, `p_t = a q_t + (1-a) p_{t-1}` (`q_t` interval since last demand) | `z_n / p_n` (SBA: times `1 - a/2`) |

Holt-Winters initialisation uses the first two seasons: level = mean of season 1, trend =
average seasonal difference, seasonal indices = deviations (additive) or ratios
(multiplicative; data must be positive).

Metrics (pairs with `nan` are skipped): `MAE`, `RMSE`, `bias = mean(f - y)`,
`MAPE` (skips zero actuals), `MASE = MAE / mean(|y_t - y_{t-m}|)`.

`rolling_origin_eval` fits on `y[:origin]` for origins `initial_window, initial_window +
step, ...` up to `n - horizon`, aggregates errors over the test windows and returns MAE,
RMSE, bias, MAPE, MASE and fold count. `compare_forecasters` runs several methods on the
same folds, sorted by RMSE.

## 2. Dynamic lot sizing (`lotsizing.py`)

Demand `d_1..d_T`, setup cost `K`, unit holding cost `h` per period, unit purchase cost
`c` (constant; adds `c sum d` to every schedule). Cost of one order at period `j` covering
demand through `t`:

```
C(j, t) = K + h sum_{i=j}^{t} (i - j) d_i + c sum_{i=j}^{t} d_i     (0 if the quantity is 0)
```

**Wagner-Whitin.** `f[0] = 0`, `f[t] = min_{0 <= j < t} f[j] + C(j, t-1)`; backtracking
gives the optimal orders. Exact without capacity constraints; `O(T^2)`. Validated against
brute-force enumeration of all `2^(T-1)` lot partitions.

**Silver-Meal.** Starting at `j`, extend `t = j, j+1, ...` while `C(j, t)/(t-j+1)`
decreases; order the resulting lot.

**Least unit cost.** Same structure, extending while `C(j, t) / sum_{i=j}^t d_i` does not
increase.

**Lot-for-lot.** Order each period's demand; the classic cost benchmark.

## 3. Material requirements planning (`mrp.py`)

- **Low-level codes**: end items (not a component of anything) have level 0; a component
  has level `1 + max(level(parents))`. Items are planned in ascending level order so all
  gross requirements of a shared component are known before netting. Cycles raise.
- For item `i` and period `t` (ascending):
  `before = available + scheduled_receipt[t] - gross[t]`; if `before < safety_stock[t]`
  (shortage `need = safety_stock[t] - before`), a receipt is planned:
  `lot_for_lot` → `need`; `fixed` → `ceil(need / Q) * Q`. `available = before + receipt`.
  Else `available = before`. `projected[t] = available`.
- Receipts at `t` become planned order **releases** at `t - L_i` (lead time `L_i`). A
  release before period 0 is recorded as a `past_due` exception and clamped to period 0.
- Explosion: each parent's releases `r_p[t]` add `qty_per * r_p[t]` to the child's gross
  requirements at the same period.
- Invariant tested everywhere: `projected[t] = projected[t-1] + scheduled[t] +
  receipts[t] - gross[t]` for every item and period.

## 4. Bin packing and cutting stock (`packing.py`)

- Lower bound `LB = max(ceil(sum items / capacity), #{items > capacity/2})`.
- **FFD**: sort descending, first bin with room; **BFD**: tightest bin with room.
- **Exact**: DFS with items sorted descending; try each distinct current bin load that
  fits plus opening a new bin; prune when bins used ≥ incumbent (seeded by FFD). Returns
  `optimal=True`; reference: brute-force assignment in tests.
- **Cutting stock**: apply FFD to `length + kerf`; report patterns, waste per bar, total
  waste and utilisation.

## 5. Project scheduling (`project.py`)

Activity-on-node network with durations `d_i` and predecessors.

Forward pass `ES_i = max(EF_p)`, `EF_i = ES_i + d_i`, `T = max EF`. Backward pass
`LF_i = min(LS_s)` (or `T` if no successor), `LS_i = LF_i - d_i`. Total float
`LS - ES`; free float `min(ES_successors) - EF`; critical activities have zero total
float. Cycles are detected by Kahn's algorithm.

**PERT**: `te = (o + 4m + p)/6`, `var = ((p - o)/6)^2`; project duration is the CPM
length on expected durations, project variance the sum over critical activities, and
`P(finish <= D) = Phi((D - T) / sqrt(var))` (degenerate variance handled as a step).

**Time-cost crashing** as a linear programme with variables `s_i >= 0` (start times) and
`0 <= x_i <= u_i` (crash amounts, unit cost `c_i`):

```
min  sum_i c_i x_i
s.t. s_i >= s_p + (d_p - x_p)        for every p -> i
     s_i + (d_i - x_i) <= target     for every i
     x_i <= u_i
```

Solved with the package simplex; the achieved duration is recomputed with CPM. Infeasible
targets (below the fully crashed network) return `status="infeasible"`.

## 6. Routing (`routing.py`)

- Distances: Euclidean matrix from coordinates or a given symmetric matrix.
- **Nearest neighbour** then **2-opt**: repeatedly reverse a segment `[i..k]` when
  `d(a,c) + d(b,d) < d(a,b) + d(c,d)`; terminates at a 2-opt local optimum (asserted in
  tests).
- **Held-Karp exact**: `dp[mask][j]` shortest path from 0 visiting `mask` ending at `j`,
  `O(n^2 2^n)`; reference for heuristics on small instances.
- **MST lower bound**: any closed tour is at least the MST weight.
- **Clarke-Wright savings** for CVRP: start with singleton routes; savings
  `s(i, j) = d(0, i) + d(0, j) - d(i, j)` sorted descending; merge two routes through
  their endpoint customers when the combined demand fits the vehicle capacity.
- **Sweep**: order customers by polar angle around the depot, fill routes by capacity.

## 7. Continuous facility location (`location.py`)

**Geometric median**: minimise `sum w_i ||x - p_i||` by Weiszfeld iterations
`x <- sum (w_i/d_i) p_i / sum w_i/d_i`. If an iterate hits a data point `p_i` (weight
`w_i`), the Vardi-Zhang modification uses `R = sum_{j != i} w_j (p_j - p_i)/||p_j - p_i||`:
`p_i` is optimal when `||R|| <= w_i`, otherwise
`x <- (1 - w_i/||R||) T + (w_i/||R||) p_i` with `T` the regular Weiszfeld step. In 1-D the
optimum is the weighted median. Objective is reported with the original (un-normalised)
weights.

**Continuous k-median**: Lloyd-style alternation — assign each demand point to the nearest
centre, then move each centre to the weighted geometric median of its cluster (not the
mean, which would be k-means); multiple k-means++-like restarts weighted by demand.

**Discrete p-median** (`p_median_exact`): enumerate all `k`-subsets of candidate sites,
cost `sum_i w_i min_{j in S} ||p_i - p_j||`; reference for small instances. Continuous
centres are free to lie anywhere, so the continuous heuristic can be (slightly) better
than the discrete optimum.

## 8. Markov decision processes (`mdp.py`)

Discounted MDP `(S, A, P, R, gamma)`, `gamma in [0, 1)`. Bellman optimality:

```
V(s) = max_a [ R(s, a) + gamma sum_{s'} P(s'|s,a) V(s') ]
```

- Value iteration: iterate `V <- max_a Q(s, a; V)` until the sup-norm residual `< tol`.
- Policy iteration: evaluate `(I - gamma P_pi) V = r_pi` by linear solve, improve
  greedily keeping the current action on ties (guarantees termination), repeat.
- `evaluate_policy` solves the linear system for any deterministic policy.

Tests: a 3-state chain with analytic `V = (gamma^2, gamma, 1) / (1 - gamma)`; random MDPs
require value iteration and policy iteration to agree to `1e-6` and Q-values to satisfy
the Bellman equation.
