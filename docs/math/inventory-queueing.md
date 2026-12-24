# Inventory and queueing models

Code: `causal_or/ops/inventory.py`, `queueing.py`.

## 1. Deterministic lot sizing

- **EOQ**: minimise `K D / Q + h Q / 2` → `Q* = √(2KD/h)`, annual cost
  `√(2KDh)`. `eoq_total_cost(D, K, h, Q)` evaluates the cost for any `Q`.
- **EOQ with planned backorders**: with backorder cost `b` per unit per period,

  ```
  Q* = √( 2KD (h + b) / (h b) ),     B* = Q* · h / (h + b)
  ```

  As `b → ∞`, `Q* → EOQ` and `B* → 0` (checked in tests).
- **EPQ** (finite production rate `p > D`): `Q* = √(2KD / (h(1 - D/p)))`.

## 2. Newsvendor

Order `Q` for a demand distribution, underage cost `c_u` (shortage) and overage cost
`c_o` (leftover). The optimal in-stock probability (critical fractile) is

```
F(Q*) = c_u / (c_u + c_o)
```

- Normal demand: `Q* = μ + σ Φ⁻¹(c_u/(c_u+c_o))`; expected cost via the loss function
  `E[(D-Q)⁺] = σ[φ(z) - z(1-Φ(z))]`, `E[(Q-D)⁺] = Q - μ + E[(D-Q)⁺]`.
- Empirical demand (SAA): `Q*` is the order statistic at the critical fractile,
  `d_(⌈F*·n⌉)`. `newsvendor_optimal_empirical` exhaustively searches candidate order
  quantities and is the test reference for `newsvendor_empirical` (they must agree).
- `newsvendor_cost(Q, sample, c_u, c_o)` evaluates any `Q` on a sample.

Cycle service level / safety stock: `SS = z_α σ_d √L`, `ROP = μ_d L + SS`.

## 3. Finite-horizon `(s, S)` policy (lost sales)

State: on-hand inventory `x ∈ {0, ..., x_max}` at the start of a period, demand `D` on
the integers with probability mass `p_d`. Each period: optionally order up to `y > x`
paying `K + c(y - x)`, then demand realises with holding cost `h` per leftover and
penalty `p` per unmet unit (lost sale, no backlogging).

Backward induction with terminal value `V_{T+1} ≡ 0`:

```
G_t(y) = Σ_d p_d [ h (y-d)⁺ + p (d-y)⁺ + V_{t+1}((y-d)⁺) ]
V_t(x)  = min( G_t(x),  min_{y > x} [ K + c(y - x) + G_t(y) ] )
```

The inner minimum is computed for all `x` simultaneously via suffix minima of
`H_t(y) = c y + G_t(y)`: `V_t(x) = min(G_t(x), K - c x + min_{y > x} H_t(y))`.
The optimal policy is of `(s, S)` type in each period; the solver reports the first-period
`s`, `S` and the full `order_up_to[x]` table, plus `V_0(0)` as the expected cost.
Complexity `O(T · x_max · |support(D)|)`.

`evaluate(s, S)` computes the cost of any fixed `(s, S)` policy over the same horizon,
which gives two checks: (i) the DP value is ≤ the best stationary `(s, S)` policy
(finite-horizon DP can be time-varying), and (ii) writing the DP's own `(s, S)` into
`evaluate` reproduces the DP value when the policy is stationary. `simulate_inventory_ss`
runs the same policy under a periodic-review simulator; its long-run average cost must
match a long-horizon DP evaluation (benchmark reports ~1.9% error).

## 4. Queueing

Notation: arrival rate `λ`, service rate `μ` per server, `c` servers, `ρ = λ/(cμ)`,
`a = λ/μ`.

### M/M/1

```
L = ρ/(1-ρ),  Lq = ρ²/(1-ρ),  W = 1/(μ-λ),  Wq = λ/[μ(μ-λ)],  P0 = 1-ρ,  P(N=n) = (1-ρ)ρⁿ
```

### M/M/c (Erlang C)

```
P0 = [ Σ_{n=0}^{c-1} aⁿ/n! + a^c/(c!(1-ρ)) ]⁻¹
C  = P(wait) = [a^c/(c!(1-ρ))] · P0        (Erlang C)
Lq = C · ρ/(1-ρ),   L = Lq + a,   Wq = Lq/λ,   W = Wq + 1/μ
```

The implementation evaluates the sums by stable recursion from `a^{c-1}/(c-1)!`.

### M/M/1/K (finite buffer, blocking)

`ρ = λ/μ`. `ρ ≠ 1`: `P0 = (1-ρ)/(1-ρ^{K+1})`, `P(N=n) = P0 ρⁿ`; `ρ = 1`: uniform on
`{0..K}`. Blocking `P_K`, effective arrival rate `λ_eff = λ(1-P_K)`, `L = Σ n P_n`,
`Lq = L - (1-P0)`, `W = L/λ_eff`, `Wq = Lq/λ_eff`.

### M/G/1 (Pollaczek–Khinchine)

```
Lq = (λ²σ_s² + ρ²) / (2(1-ρ)),   Wq = Lq/λ,   W = Wq + 1/μ,   L = λW
```

With exponential service (`σ_s = 1/μ`) this reduces algebraically to M/M/1; tested to 1e-9.

### Machine repairman (M/M/c//N)

`N` machines, failure rate `λ` per running machine, `c` repairmen at rate `μ`. State
`n` = failed machines, birth `(N-n)λ`, death `min(n, c)μ`; the stationary distribution is
computed by the detailed-balance recursion and normalised. Metrics: `E[n]` failed
machines (`L`), `Lq = E[(n-c)⁺]`, availability `1 - E[n]/N`, `p_wait = Σ_{n=c}^{N-1} π_n`
(an arrival only waits if all repairmen are busy while at least one machine still runs),
effective failure rate `λ_eff = λ(N - E[n])`, `Wq = Lq/λ_eff`.

### Staffing optimisation

`optimal_servers` scans `c` from `c_min` to `c_max`, skips unstable levels (`λ ≥ cμ`),
evaluates `cost_server·c + cost_wait·Lq(c)` and returns the argmin plus the cost table.
The choice is a convex function of `c` in the tested regimes.

### Simulation consistency

`simulate_queue` is an event-driven FCFS simulator returning customer-average `Wq`, `W`
and time-average `L`, `Lq` (areas integrated between events). It is validated against
M/M/1, M/M/c and the repairman model; tests allow Monte Carlo error and check Little's
law `L = λW` on the simulated paths.
