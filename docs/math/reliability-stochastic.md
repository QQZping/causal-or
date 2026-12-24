# Reliability, risk and stochastic decisions

Code: `causal_or/ops/reliability.py`, `stochastic.py`, `sim.py`.

## 1. Weibull life distribution and censored MLE

```
R(t) = exp(-(t/η)^β),   F(t) = 1 - R(t),   h(t) = (β/η)(t/η)^{β-1},   MTTF = η Γ(1 + 1/β)
```

Parameters `β > 0` (shape), `η > 0` (scale). With right-censoring indicators
`δ_i = 1` (failure observed) and `0` (censored at `t_i`), the log-likelihood is

```
ℓ(β, η) = Σ_{δ_i=1} [ ln β - ln η + (β-1) ln(t_i/η) ] - Σ_i (t_i/η)^β
```

Parameterise `a = ln β`, `b = ln η` and maximise with L-BFGS-B using the analytic
gradient of `-ℓ` (`ln(t_i/η)` clipped to `[-60, 60]` to avoid overflow on line-search
steps):

```
∂(-ℓ)/∂a = -Σ_{δ=1} [1 + β ln(t/η)] + Σ_i z_i β ln(t/η)
∂(-ℓ)/∂b = β (n_failed - Σ_i z_i),        z_i = (t_i/η)^β
```

Bounds: `β ∈ [1e-3, 1e3]`, `η ∈ [1e-3·min(t), 1e3·max(t)]`. Tests check parameter
recovery on uncensored and censored samples and that the MLE log-likelihood is at least
the log-likelihood at the true parameters.

### Derived quantities

- **Residual life** at age `t`: `E[T - t | T > t] = ∫_t^∞ R(u) du / R(t)` (adaptive
  quadrature up to a far upper bound).
- **Renewal function** `E[N(t)] = Σ_{k≥1} F^{*k}(t)` by discrete convolution on a grid:
  let `p_j = F(jh) - F((j-1)h)` be the inter-renewal mass in cell `j`; then
  `F^{*1} = p`, `F^{*(k)} = F^{*(k-1)} * p` (truncated at `t`), and
  `E[N(t)] = Σ_k Σ_j F^{*(k)}_j`, stopping when the increment is below `1e-12`.
  For the exponential case this reproduces `E[N(t)] = t/η` (Poisson process), tested to
  3 decimals.

### Age replacement

Replace at failure (cost `c_f`) or preventively at age `T` (cost `c_p < c_f`). Long-run
cost per unit time:

```
C(T) = [ c_p + (c_f - c_p) F(T) ] / ∫_0^T R(u) du
```

- If `β ≤ 1` the hazard is constant/decreasing and preventive replacement never pays:
  `C(T)` decreases to `c_f / MTTF`, so the solver returns `interval = inf`,
  `savings = 0`. (For the exponential case one can check this analytically: with
  `q = e^{-T/η}`, `C = [c_f - (c_f - c_p) q]/(η(1-q))` is increasing in `q` and `q` falls
  with `T`.)
- If `β > 1`, `C` is unimodal; the solver scans a 200-point grid from `10⁻³` to the
  0.995 quantile and refines the best cell with bounded scalar minimisation.

### Block replacement

Replace the whole fleet every `T`; failures in between are minimally repaired at `c_f`:

```
C_block(T) = [ c_p + c_f E[N(T)] ] / T
```

minimised over a grid with a bounded local refinement. The exponential case has
`C_block(T) = c_p/T + c_f/η`, minimised as `T → ∞` (no preventive replacement); for
wear-out (`β > 1`) a finite optimum exists.

## 2. Risk measures

For a loss sample `L_1..L_n` and level `α`:

- `VaR_α =` smallest order statistic covering `α` of the mass: with sorted losses,
  index `⌈α n⌉`.
- `CVaR_α =` mean of the `k = ⌈(1-α) n⌉` largest losses (`cvar`, guarded against
  floating point noise such as `(1-0.95)·1000 = 50.00000000000004`).
- Rockafellar–Uryasev representation `CVaR_α = min_η η + 1/((1-α)n) Σ (L_i - η)⁺`
  (`cvar_ru`). For discrete samples with `(1-α)n ∉ ℕ` the RU value is the lower
  ("convex") CVaR and can differ slightly from the top-k mean; tests check the ordering
  and closeness.

### Risk-averse newsvendor (LP)

Minimise `CVaR_α[ cost(Q, D) ]` over `Q ≥ 0`, where
`cost(Q, d) = c_u(d-Q)⁺ + c_o(Q-d)⁺` on a demand sample `d_1..d_S`. With auxiliary
variables `η ∈ ℝ`, `u_s ≥ 0` (Rockafellar–Uryasev):

```
min  η + 1/((1-α)S) Σ_s u_s
s.t. u_s ≥ c_u (d_s - Q) - η      ⇔  -c_u Q - η - u_s ≤ -c_u d_s
     u_s ≥ c_o (Q - d_s) - η      ⇔   c_o Q - η - u_s ≤  c_o d_s
     Q ≥ 0, u_s ≥ 0, η free
```

solved with HiGHS through `scipy.optimize.linprog` (the LP is a modelling convenience; the
simplex implementation is exercised elsewhere). The optimal `Q` increases with `α`; as
`α → 0.5⁻` it approaches (but is not identical to) the risk-neutral critical-fractile
order. `risk_averse_frontier` tabulates `Q(α)`, CVaR and mean cost.

## 3. Decision rules under ambiguity

- **Minimax regret** (`minimax_regret`): payoff matrix `P` (scenarios × actions), regret
  `R_sj = max_k P_sk - P_sj`; choose the action minimising `max_s R_sj`, breaking ties by
  smaller mean regret.
- **Worst-case CVaR** (`worst_case_expected_value`): choose the action maximising the
  lower-tail CVaR of payoffs across scenarios.

## 4. Discrete-event simulation (`sim.py`)

- **Queue**: event loop over sorted arrival epochs and a departure heap; customers are
  tracked by id, service starts immediately if fewer than `c` busy or at the next
  departure otherwise. Areas under `N(t)` and `N_q(t)` are integrated between events.
- **Flow shop with breakdowns**: each machine gets a calendar of exponential
  breakdown/repair intervals over a horizon; a job interrupted by a breakdown resumes
  after the repair (preemptive-resume) via `advance(machine, start, duration)`. With no
  breakdowns it equals the deterministic recursion exactly.
- **Inventory `(s, S)`**: periodic review, deterministic lead time, lost sales; tracks
  fill rate, cycle service level, mean on-hand, order count and cost components whose sum
  equals the reported total cost.
