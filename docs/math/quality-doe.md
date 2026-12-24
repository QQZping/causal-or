# Quality engineering: SPC, acceptance sampling, DOE and reliability growth

Code: `causal_or/ops/{spc,sampling,doe,reliability_growth}.py`.

## 1. Statistical process control (`spc.py`)

### Shewhart X-bar and R charts

For `m` subgroups of size `n` (2..10), with subgroup means `xbar_i`, grand mean `Xbarbar`,
ranges `R_i`, mean range `Rbar`:

```
X-bar limits:  Xbarbar +- A2 * Rbar
R limits:      [D3 * Rbar, D4 * Rbar]   (D3 = 0 for n <= 6, lower limit clipped at 0)
sigma_within = Rbar / d2
```

Constants (A2, D3, D4, d2) for `n = 2..10` are tabulated in `SHEWHART_CONSTANTS`
(e.g. `n=5: 0.577, 0, 2.115, 2.326`; `n=10: 0.308, 0.223, 1.777, 3.078`). Points outside a
limit are flagged; for the R chart upper violations are always checked and lower
violations only when `D3 > 0`.

### Attribute charts

- **p-chart** (proportion defective, varying sample sizes):
  `pbar = sum d_i / sum n_i`, limits `pbar +- z sqrt(pbar(1-pbar)/n_i)`, lower clipped at 0
  (`z = Phi^{-1}(1 - alpha/2)`, default `alpha = 0.0027`).
- **c-chart** (counts per unit, constant size): `cbar +- z sqrt(cbar)`.
- **u-chart** (counts per unit, varying size): `ubar = sum d_i / sum units_i`, limits
  `ubar +- z sqrt(ubar / units_i)`.

### EWMA

`z_t = lam x_t + (1 - lam) z_{t-1}`, `z_0 = mu0`; exact standardised limits

```
mu0 +- L sigma sqrt( (lam / (2 - lam)) * (1 - (1 - lam)^{2t}) ),   t = 1..m
```

which widen from `L sigma sqrt(lam/(2-lam))` at `t=1` toward the asymptotic
`L sigma sqrt(lam/(2-lam))`.

### CUSUM (tabular)

```
C+_t = max(0, C+_{t-1} + (x_t - target) - k sigma)
C-_t = max(0, C-_{t-1} + (target - x_t) - k sigma)
```

Signal when either exceeds `h sigma`; the statistic on the signalling side resets to zero.
Defaults `k = 0.5` (half-sigma shift), `h = 5`.

### Nelson rules (`nelson_rules`)

Series standardised about `center` by `sigma`. Rules: (1) one point beyond 3 sigma;
(2) 9 consecutive points on one side of the centre line; (3) 6 consecutive strictly
increasing/decreasing points; (4) 14 consecutive alternating up/down points; (5) 2 of 3
consecutive points beyond 2 sigma on the same side; (6) 4 of 5 consecutive points beyond
1 sigma on the same side. Each hit reports the rule, the 0-based index of the point
completing the pattern, and the side/direction.

### Process capability

With within-subgroup sigma `sigma_w` (2-D subgroups: `Rbar / d2`; 1-D data: mean moving
range / 1.128; or explicit) and overall sample sigma `sigma_o`:

```
Cp  = (USL - LSL) / (6 sigma_w)          Cpk = min(USL - mu, mu - LSL) / (3 sigma_w)
Pp  = (USL - LSL) / (6 sigma_o)          Ppk = min(USL - mu, mu - LSL) / (3 sigma_o)
```

`Cp = Cpk` when the process is centred; `Cpk < Cp` shows a mean shift that the spread-only
index hides.

## 2. Acceptance sampling (`sampling.py`)

Single sampling plan `(n, c)`: accept the lot when the number of defectives in the sample
is `<= c`. For defective rate `p`:

```
Pa(p) = P(Binomial(n, p) <= c),        AOQ(p) = p * Pa(p),        AOQL = max_p AOQ(p)
producer risk alpha = 1 - Pa(AQL),     consumer risk beta = Pa(RQL)
average total inspection ATI = n + (1 - Pa(p)) (N - n)
```

**Plan design.** For each `c = 0..c_max`, `Pa(RQL)` decreases monotonically in `n`, so
binary search finds the smallest `n_min(c)` with `Pa(RQL) <= beta`. A plan is admissible
only if `Pa(AQL) >= 1 - alpha` at that same `n_min(c)` (a larger `n` would only lower it).
The admissible plan with the smallest `n` is returned. Examples: AQL 0.01 / RQL 0.06 /
alpha 5% / beta 10% → `n = 110, c = 3` (producer risk 2.5%, consumer risk 9.8%); AQL 0.01 /
RQL 0.08 → `n = 65, c = 2`.

## 3. Design of experiments (`doe.py`)

Coded two-level factors take values `-1, +1`. The columns of a full `2^k` factorial are
orthogonal (`X'X = 2^k I`), so main-effect coefficients estimate half the effect of moving
a factor from -1 to +1:

```
effect_j = 2 * coef_j  (coded units)
```

**Factorial analysis** (`analyze_factorial`): OLS on intercept, main effects and all
two-factor interactions; coded coefficients, classical SE/t/p, R^2; effects = 2 x
coefficients for non-intercept terms.

**Fractional factorials** (`fractional_factorial`): generator words such as `ABCDE` mean
`E = A B C D` and the defining relation `I = ABCDE`. The design is the `2^(k-p)` full
factorial on the base factors with new columns computed as products. The defining contrast
subgroup is the set of all GF(2) products of generator words; the **resolution** is the
length of its shortest word (III: main effects alias with two-factor interactions; IV:
main with three-factor; V: main with four-factor, two-factor with three-factor).
`alias_structure` lists, for each factor, the products of that factor with every subgroup
word that contains it (e.g. `2^(5-1)` with `I = ABCDE`: `A` alias `BCDE`).

**Central composite design** (`central_composite_design`): `2^k` factorial points at
`+-1`, `2k` axial points at `+-alpha`, `n_center` centre points; `alpha = (2^k)^(1/4)` for
rotatability, `1` for face-centred, or custom. k = 2 rotatable → `alpha = sqrt(2)`.

**Response surface** (`response_surface`): OLS on `[1, x_i, x_i x_j (i<j), x_i^2]`. With
`k=2` this is 6 parameters; a 12-run CCD leaves 6 residual df.

## 4. Reliability growth (`reliability_growth.py`)

Power-law non-homogeneous Poisson process (Crow-AMSAA):

```
E[N(t)] = lam * t^beta,        rho(t) = lam * beta * t^(beta - 1)
```

MTBF at time `t` is `1 / rho(t) = t^(1-beta) / (lam beta)`. `beta > 1` means improving
reliability (inter-failure times grow), `beta < 1` deterioration.

**MLE** with sorted failure times `t_1 < ... < t_n`:

- time-terminated at `T > t_n`: `beta = n / sum_i ln(T / t_i)`, `lam = n / T^beta`;
  95% interval from `2 n beta / beta_hat ~ chi2_{2n}`:
  `[2n b / chi2_{1-a/2}, 2n b / chi2_{a/2}]`;
- failure-terminated (`T = t_n`): `beta = n / sum_{i=1}^{n-1} ln(t_n / t_i)`,
  `lam = n / t_n^beta` (no closed-form interval reported).

**Laplace trend test** on the window `[0, T]`:

```
U = (mean(t_i) - T/2) / (T * sqrt(1 / (12 n)))  ~ N(0, 1) under H0 (HPP)
```

`U > 0` indicates increasing failure intensity; the test returns one-sided p-values and a
trend label at level `alpha`.

**Duane**: OLS of `ln(cumulative failures i)` on `ln(t_i)`; slope estimates `beta`,
`exp(intercept)` estimates `lam`.
