# Optimal Execution with ML Slippage Forecasting — Report

## 1. Problem

We must execute a parent order of `Q` shares over a fixed horizon (here a 6.5h
session split into 78 five-minute buckets) while minimizing total trading cost.
The lever is the **schedule** `x_1,…,x_T` (shares per bucket) subject to
completion (`Σ x_t = Q`), non-negativity, a per-bucket participation cap
(`x_t ≤ ρ V_t`) and the deadline. The objective trades expected execution cost
against the price risk of holding unexecuted inventory.

## 2. Data-generating process

A synthetic but realistic intraday market (`src/data/simulate.py`) is the single
source of ground truth, shared by the labels and the backtest:

- **Volume** follows a U-shaped intraday curve (heavy at open/close) with
  day-level and bucket-level lognormal noise.
- **Half-spread** (bps) is U-shaped: wide at the open/close, tight midday.
- **Volatility** (per-bucket return σ) is U-shaped, highest at the open.
- **Mid price** is a driftless random walk with the bucket's σ.
- **Cost law (Almgren-Chriss, discrete).** Trading participation `p = x/V` costs,
  per share, `half_spread + η · p · m(spread)` bps, where the impact multiplier
  `m = 1 + κ(spread/spread_ref − 1)` makes impact steeper in wide-spread
  (illiquid) buckets. A permanent impact `γ · shares/ADV` shifts the mid for
  later fills. Temporary cost stays linear in `p` within a bucket → the optimizer
  is a clean QP; the spread×participation interaction rewards a non-linear model.

## 3. Features and labels

For each (day, bucket) we form features that are knowable at the **start** of the
bucket — no look-ahead:

- *Time*: minute of day, fraction of day, buckets remaining, open/close flags.
- *Liquidity*: expected log-volume and expected half-spread (expanding mean over
  **prior** days), recent and previous-bucket volume ratios (buckets `< t`).
- *Risk*: expected σ, recent realized vol, short momentum, last return.
- *Execution*: the candidate participation rate.

Labels are realized temporary cost in bps, sampled at several random
participation rates per bucket (`src/data/labels.py`). The realized half-spread
enters the label but **not** the features, so the model must forecast cost.

## 4. Slippage model

A gradient-boosted regressor (LightGBM, or sklearn `HistGradientBoostingRegressor`
fallback) maps (features, participation) → cost (bps). Validated with
`TimeSeriesSplit` on the training window, then scored on held-out days.

| model                    | CV MAE | CV R² | Test MAE | Test R² |
|--------------------------|--------|-------|----------|---------|
| Baseline (mean / bucket) | 3.03   | 0.39  | 3.03     | 0.40    |
| Ridge                    | 1.16   | 0.90  | 1.15     | 0.91    |
| **Gradient boosting**    | 0.80   | 0.96  | **0.78** | **0.96** |

The ridge benchmark already does well (the cost law is near-linear in its inputs);
gradient boosting captures the spread×participation interaction the linear model
misses, and the mean-by-bucket baseline — blind to participation — lags badly.

## 5. Optimizer

The learned cost curve is linearized per bucket into `cost(p) ≈ c0 + slope·p`
(evaluating the model at `p=0` and `p=ρ`). The schedule solves

```
min  (1/Q) Σ x_t (c0_t + slope_t x_t/V_t) + λ Σ (R_t/Q)² σ_t²
s.t. Σ x_t = Q,  0 ≤ x_t ≤ ρ V_t,  R_t = Q − cumsum(x)_t
```

a convex QP (SciPy SLSQP with analytic gradient; `trust-constr` fallback;
water-filling projection to enforce the constraints exactly). `V_t`, `σ_t` are
the expected profiles estimated on the training window.

## 6. Backtest methodology

All strategies (TWAP, VWAP, front-loaded, back-loaded, ML+optimizer) build their
schedule from **expected** profiles up front, then are replayed on each realized
held-out day through one common fill simulator (`src/backtest/simulator.py`),
which applies temporary + permanent impact, enforces participation caps (rolling
over excess as carry), and force-liquidates any deadline leftover with a penalty.

Implementation shortfall is decomposed as `IS = execution_cost + timing`:

- **execution_cost** — spread + temporary + permanent impact; controllable, low
  variance across days; this is what we rank on.
- **timing** — the schedule-weighted drift of the mid vs the arrival price;
  exogenous, mean ≈ 0 but high variance. Its standard deviation is the execution
  *risk* that λ trades against.

## 7. Results

Held-out backtest (`buy 100,000`, ρ=10%, ranked by execution cost):

| strategy        | exec cost | exec σ | timing σ | vs TWAP | vs VWAP |
|-----------------|-----------|--------|----------|---------|---------|
| ML+Optimizer (λ→0) | 5.11   | 0.70   | 66       | +0.24   | +0.90   |
| TWAP            | 5.35      | 0.65   | 63       | 0.00    | +0.66   |
| VWAP            | 6.01      | 0.71   | 61       | −0.66   | 0.00    |
| Front-loaded    | 6.11      | 0.70   | 56       | −0.76   | −0.10   |
| Back-loaded     | 6.70      | 2.32   | 73       | −1.35   | −0.69   |

The execution-cost standard deviation is ~0.7 bps over 40 days (SE ≈ 0.11), so
the optimizer's edge over VWAP (~0.9 bps) is ~8σ — a real effect, not noise.

**Cost/risk frontier.** Sweeping λ ∈ {0, 3e-4, 1e-3, 3e-3, 1e-2} moves execution
from ~50% in the first half (λ=0) to ~88% (λ=1e-2), cutting timing σ from ~66 to
~50 bps while execution cost rises from ~5.1 to ~7.4 bps. Plotting the frontier
against the benchmark points shows the optimizer line lies **below every
benchmark**: for any timing-risk budget it executes at lower cost.

## 8. Crowded execution

Beating VWAP in isolation is unsurprising on a self-defined cost law. The
question studied here is whether the edge **survives adoption**. We model a crowd of competing
look-alike traders whose flow per bucket is `C·[φ·ŝ + (1−φ)·w]` (C = `crowd_mult·Q`
total shares, ŝ = consensus optimal schedule, w = VWAP weights, φ = adoption).
The focal trader pays impact on *total* flow `(own + crowd)/V`, so the crowd
congests whatever buckets it concentrates in (`src/backtest/crowd.py`).

Findings (`python scripts/run_crowding.py`, `buy 100k`, crowd = 3×Q):

- **Adoption decay.** Edge over VWAP falls +1.7 → −0.8 bps as φ: 0→1, crossing
  zero at **φ\* ≈ 0.67**. Beyond it, the ML crowd herds and underperforms VWAP.
  (Left panel even shows VWAP getting *cheaper* as the crowd leaves its buckets
  to chase the smart schedule.)
- **Contrarian best-response.** As the crowd grows, the optimal reply moves away
  from crowded buckets — first-half share 61% → 46%. The augmented cost floor
  `c0 + slope·crowd/V` is linear in `x`, so the problem stays a convex QP.
- **Nash equilibrium.** Damped fixed-point iteration over symmetric executors
  converges in ≈6 iterations; the equilibrium schedule moves **toward VWAP**
  (L2 distance to the volume curve 0.067 → 0.049). The *price of crowding*
  (naive herding cost ÷ equilibrium cost) is ≈**1.09×**.
- **Sensitivity.** φ\* ∈ [0.60, 0.79] as the impact coefficient η varies ±40%, so
  the deliverable is the *mechanism and decay curve*, not a universal number.

Takeaway: the individually-optimal policy is not collectively optimal —
modeling *who else is trading* matters as much as modeling cost.

## 9. Adaptive (closed-loop) execution — when does adapting pay?

A receding-horizon policy (`src/backtest/adaptive.py`) re-optimizes the QP over
the remaining horizon every few buckets from realized volume and remaining
inventory, instead of committing to the open schedule. Execution cost (bps) on
held-out days by order size (`python scripts/run_adaptive.py`):

| order size (% capacity) | static | naive adaptive | completion-aware |
|-------------------------|--------|----------------|------------------|
| 45%                     | 5.29   | 5.38           | 5.39             |
| 70%                     | 6.96   | 7.29           | 7.23             |
| 90%                     | 9.66   | 10.51          | 10.40            |

**Adaptive does not beat the static schedule at any size**, and the gap widens as
participation caps bind. On thin days the optimal completion play is to max out
every bucket — exactly what the static schedule's greedy `carry` does — whereas
the cost-optimal QP defers and leaves more unfilled at the deadline (at 90%
capacity ~11.7k shares vs static ~8.2k, penalized). A completion discipline
(cumulative trading never below the consensus) recovers a little but only trails.

The reason is structural: the only surprise in this market is a near-uniform
daily volume scale plus noise (schedule-invariant), and the price is a random
walk (no momentum to time). There is simply no intraday structure for a
closed-loop policy to exploit. **Adaptation pays only under structured,
detectable deviations** — regime shifts, autocorrelated intraday volume shape,
or trending prices — which a static plan cannot anticipate but an adaptive one
can. Demonstrating that (a richer DGP plus a shape-/momentum-aware policy) is the
natural next step; the result here is the boundary of when adaptation adds
value.

## 10. Limitations and extensions

Linear-in-participation impact (square-root law is a natural next step); a static
schedule decided up front (an adaptive/RL agent could re-optimize intraday);
single asset; simulated liquidity without a real order book. The architecture is
modular so a real data loader, order-book features, quantile/robust objectives or
an RL agent can be added behind the existing interfaces.

*Reproduce: `python scripts/run_mvp.py` (figures land in `reports/figures/`).*
