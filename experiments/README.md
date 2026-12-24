# Experiments (not part of the causal_or package)

Exists only on the `experiment/column-generation` branch. A column-generation prototype
for the 1-D cutting stock problem: restricted master LP over cutting patterns plus a
knapsack pricing subproblem, compared with the FFD heuristic from `causal_or.ops.packing`.
Status: prototype, no package integration.

## Findings

Instance: 10 item lengths `45,36,31,28,24,20,18,14,11,8`, demands summing to 262 items,
stock length 100.

```
column generation: 12 pricing rounds, 21 patterns, LP bound = 50.680 -> at least 51 bars
ceiling rounding of master : 55 bars (feasible)
FFD heuristic              : 52 bars (volume lower bound 51)
```

The LP relaxation proves the integer optimum is at least 51; FFD already gives 52 (within
1 bar of the bound), while naively rounding the fractional master solution wastes 3 bars.
A production version would solve an integer programme on the generated patterns
(restricted master MILP) or apply residual rounding with re-optimisation. The gap
between FFD and the LP bound is already tiny on this instance, so column generation only
pays off on instances with many item types and tight waste — worth revisiting together
with `branch_and_bound` once pattern counts grow. Parked.
