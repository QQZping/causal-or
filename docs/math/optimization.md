# Mathematical programming: LP, MILP, networks

Code: `causal_or/ops/lp.py`, `milp.py`, `network.py`. Every algorithm here is implemented
from scratch; scipy is used in tests as an independent reference.

## 1. Linear programming: two-phase simplex (`lp.py`)

Problem: `max c'x` subject to `A_ub x ≤ b_ub`, `A_eq x = b_eq`, `x ≥ 0`
(minimisation is handled by negating the cost row internally).

### Standard form

Each row is normalised so its right-hand side is non-negative (rows with `b < 0` are
multiplied by `-1`, which flips `≤` into `≥`). Then:

- `a x ≤ b` (b ≥ 0): add slack `s ≥ 0`, basis = `s`.
- `a x ≥ b` (b ≥ 0): subtract surplus `s ≥ 0` and add artificial `a ≥ 0`, basis = artificial.
- `a x = b` (b ≥ 0): add artificial, basis = artificial.

Columns are `[x (n) | one slack/surplus per inequality row | artificials]`.

### Phase I

Minimise the sum of artificial variables with the same simplex engine. If the optimum is
positive the problem is infeasible. Otherwise any artificial still in the basis at value
zero is pivoted out (a row with no non-artificial non-zero entry is redundant and
dropped).

### Phase II

Drop the artificial columns, install the user objective (negated for `max`), and continue
pivoting from the Phase-I basis. Each iteration:

1. Reduced costs `r = c - c_B' B⁻¹ A` from the tableau (the basis columns of the
   tableau are the identity, so `c_B' B⁻¹ A` is a row vector combination of tableau rows).
2. Entering column: most negative `r_j` (Dantzig) or first `r_j < -tol` (Bland).
3. Ratio test over rows with `d_i = T[i, j] > tol`: `min T[i, rhs]/d_i`. Ties are broken
   by the smallest basic-variable index under Bland. No positive entry → unbounded.
4. Pivot `T[i, j]`: scale the row, eliminate the column from the other rows.

### Anti-cycling

Dantzig's rule can cycle on degenerate LPs. The solver tracks the length of the runtime
row of consecutive degenerate pivots (pivot row rhs ≤ tol): after 20 the run switches to
Bland's smallest-index rule for the remainder, which guarantees finite termination. Test
instance: Beale's classic cycling LP (`max 0.75x₁ - 150x₂ + 0.02x₃ - 6x₄`), optimum 0.05,
which previously exhausted the 500-pivot budget.

### Duals

For a `max` problem with `≤` rows, the shadow price of row `k` is
`y_k = c_B' B⁻¹ e_k`, read from the tableau column of its slack variable:
`y_k = c_B' T[:, slack_col]`. General rows: the tableau column of a surplus variable is
`-B⁻¹e_k` (extra sign) and rows flipped during normalisation have `b' = -b` (another
sign). The general formula implemented is

```
dual_k = sense_sign · flip_sign · sigma · (c_B' T[:, col_k])
sense_sign = -1 for max else +1,  flip_sign = -1 if row was negated else +1,
sigma = +1 for slack column, -1 for surplus column
```

Equality rows do not get a dual in the result (it would live in the dropped artificial
columns). Tests verify duals against central finite differences of the optimal value with
respect to `b`.

Complexity: `O(m·N)` per pivot; adequate for teaching-sized problems.

## 2. Mixed-integer linear programming: branch-and-bound (`milp.py`)

`max c'x`, `A_ub x ≤ b_ub`, `x_j ∈ Z` for `j ∈ I`, finite bounds. Shift `y = x - lo ≥ 0`
and append upper-bound rows `y_j ≤ hi_j - lo_j`; the root node is the LP relaxation.

Depth-first search with a stack:

1. Solve the relaxation. Non-optimal (infeasible) → prune.
2. Bound pruning: if an incumbent exists and the relaxation bound is not strictly better,
   prune.
3. If all integer variables are within `int_tol` of an integer, round and update the
   incumbent.
4. Otherwise branch on the most fractional variable `x_j`: push the `x_j ≤ ⌊v⌋` and
   `x_j ≥ ⌈v⌉` child problems.

Returns the best incumbent, node count, root bound and relative gap
`|root_bound - best|/|best|`. Node budget exhaustion returns `status="node_limit"`.
Tests compare against brute force and against `knapsack_dp` on random instances.

### Classic models

- **0/1 knapsack**: one `≤` row, binary variables. `knapsack_dp` gives the exact optimum
  by dynamic programming `dp[i][w] = max(dp[i-1][w], dp[i-1][w-w_i] + v_i)`; it is the
  reference for the B&B solver and for the prescriptive allocation layer (with costs
  scaled to integers).
- **Facility location**: `y_i` binary open, `x_ij ≥ 0` flow. Demand satisfaction is
  written as two inequalities (`Σ_i x_ij ≤ d_j` and `≥ d_j`), capacity coupling
  `Σ_j x_ij ≤ cap_i y_i`, objective minimise `Σ f_i y_i + Σ c_ij x_ij`.

## 3. Network flows (`network.py`)

- **Maximum flow** (Edmonds-Karp): BFS finds shortest augmenting paths in the residual
  graph, `O(V E²)`. After termination the residual reachable set from the source defines
  the minimum cut; `value == cut capacity` (max-flow min-cut), asserted in tests on
  CLRS's 6-node example (value 23).
- **Min-cost flow** (successive shortest augmenting paths): residual graph with reverse
  arcs; each iteration finds a shortest path with SPFA (Bellman-Ford with queue), augments
  along it, and stops when the required flow is sent (or the node balance is satisfied
  via super-source/sink edges). Dinic-style potentials are unnecessary at these sizes.
- **Transportation**: bipartite min-cost flow with `S → plants (supply) → markets
  (costs) → T (demand)`; returns total cost and the shipment matrix. Balance is checked.
- **Assignment** (Hungarian / Jonker-Volgenant potentials): `O(n²m)` for `n ≤ m`,
  works on a transposed problem when rows exceed columns. Tests compare against
  `itertools.permutations` on 5×5 instances and check rectangular cases.
