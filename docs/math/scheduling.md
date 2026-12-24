# Scheduling theory and heuristics

Code: `causal_or/ops/scheduling.py`. Notation: jobs `j = 1..n`, processing time `p_j`,
weight `w_j`, due date `d_j`, completion time `C_j`, lateness `L_j = C_j - d_j`,
tardiness `T_j = max(L_j, 0)`.

## 1. Single machine

| Problem | Rule | Optimal because |
| --- | --- | --- |
| `1 || Σ C_j` | **SPT** (`spt`) | pairwise interchange: for `p_i < p_j`, ordering `i` before `j` reduces the sum of the two completion times by `p_j - p_i` |
| `1 || Σ w_j C_j` | **WSPT / Smith** (`wspt`) | interchange: order by increasing `p_j / w_j` |
| `1 || L_max` | **EDD** (`edd`) | interchange: `max(L_i, L_j)` is minimised by earlier due date first |
| `1 || Σ U_j` | **Moore–Hodgson** (`moore_hodgson`) | EDD order; whenever the prefix is late, drop the longest job in it (keeps a maximum-cardinality on-time subset) |

`moore_hodgson` returns `(order, n_tardy, tardy_jobs)` with on-time jobs first in EDD
order and the tardy jobs appended. Tests verify SPT, EDD and Moore–Hodgson against
brute-force enumeration on small instances.

## 2. Parallel identical machines: `P || C_max`

**LPT** (`lpt`): sort jobs by decreasing `p_j`, assign each to the least-loaded machine.
Guarantee: `C_max^LPT ≤ (4/3 - 1/(3m)) C_max*`. Returns the per-machine assignment and the
makespan.

## 3. Flow shop

Permutation flow shop `Fm || C_max`: `n` jobs visit `m` machines in the same order. For a
sequence `π`, completion times follow the recursion

```
C[i, k] = max(C[i-1, k], C[i, k-1]) + p_{π(i), k}
```

(`flowshop_makespan` returns `C_max = C[n-1, m-1]` and the full matrix `C`).

- **Two machines** (`johnson`): repeatedly take the job with the smallest processing time
  among all unscheduled jobs; if it is on machine 1 place it at the front, otherwise at
  the back. Optimal in `O(n log n)`. Tested against all `6!` permutations.
- **`m` machines** (`neh`): order jobs by decreasing total processing time and insert
  each job at the position that minimises the partial makespan. It is a heuristic with no
  worst-case guarantee; the benchmark reports its mean gap to the machine lower bound
  (`flowshop_lower_bound`: max over machines of `load_k + min prefix before k + min
  suffix after k`). NEH is compared against the descending-total-work order, which it
  must never be worse than for the tested instances (not a theorem, just a sanity check).

## 4. Job shop

Instance: list of jobs; each job is a list of `(machine, duration)` operations, each
machine visited at most once per job.

**Representation.** A sequence of job ids of length `Σ ops`, where job `j` appears
`len(job_j)` times. Decoding (`decode_job_sequence`) is a serial schedule generation
scheme producing a *semi-active* schedule: the `k`-th occurrence of job `j` schedules its
`k`-th operation at

```
start = max(job_ready[j], machine_ready[m])
```

This always yields a feasible schedule with respect to precedence and machine capacity;
the permutation of job ids is the search space.

**Simulated annealing** (`simulated_annealing_job_shop`):

- state: job-id sequence, initialised by a random shuffle (later restarts perturb the
  best sequence);
- move: remove the element at a random position and reinsert it at another random
  position (insertion neighbourhood, preserves the multiset);
- acceptance: `Δ ≤ 0` always, otherwise `exp(-Δ/T)`;
- cooling: geometric from `T₀ = 0.05·C_max(initial)` to `T_end = 0.001·C_max(initial)`
  over the iteration budget;
- returns the best sequence, its makespan, and the monotone improving history.

On the Fisher–Thompson `FT06` instance (6×6, optimum 55) the benchmark averages
makespan 55 over three seeds with 6000 iterations (`benchmarks/REPORT.md`), and unit
tests assert ≤ 62 with 3000 iterations.

**Giffler–Thompson** (`giffler_thompson`): an active-schedule constructor used as a
deterministic baseline. At each step find the candidate operation with the earliest
completion time `e*` on machine `m*`; among operations on `m*` that can start before
`e*`, pick one by a dispatching rule (`mwkr` most work remaining, `spt`, `lpt`, `fcfs`).

**Instance validation** (`validate_job_shop`) rejects repeated machines within a job, empty
jobs and negative durations. `random_job_shop_instance` generates random routes that
permute all machines.

## 5. Simulation check

`causal_or.ops.sim.simulate_flowshop` re-implements schedule evaluation with optional
exponential breakdowns (preemptive-resume). With `failures=None` it must reproduce the
deterministic recursion exactly; this is asserted in tests, which guards against
off-by-one errors in the event logic.
