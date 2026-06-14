# Optimal Execution with ML Slippage Forecasting

Execute a large order while minimizing hidden costs. The system forecasts
short-term execution **slippage** from intraday liquidity features, optimizes
the order's **execution schedule** under participation and deadline constraints,
and backtests the result against **TWAP / VWAP** and naive front/back-loaded
strategies using a common fill simulator.

> The goal is not to predict the market. It is to make a **better decision under
> constraints** — which is exactly what an execution desk does.

```
Market data → ML slippage forecasting → execution optimizer → backtest → dashboard
```

Everything runs on a **reproducible simulated market** (no API keys, no network),
so the ground-truth cost function is known and we can verify the optimizer
actually exploits liquidity structure instead of overfitting noise. A real data
loader can be swapped in behind the same feature interface.

---

## Results

120 simulated days · `buy 100,000` shares · 5-min buckets · max participation 10%
(`python scripts/run_mvp.py`, held-out test window):

**Slippage model** (predict execution cost in bps from features + participation):

| model                    | MAE (bps) | RMSE | R²    |
|--------------------------|-----------|------|-------|
| Baseline (mean / bucket) | 3.03      | 3.68 | 0.40  |
| Ridge                    | 1.15      | 1.47 | 0.91  |
| **Gradient boosting**    | **0.78**  | 0.98 | **0.96** |

**Execution backtest** — ranked by *execution cost* (spread + impact, the part a
scheduler controls). Implementation shortfall is decomposed into this
controllable cost and an exogenous, mean-zero **timing** term whose dispersion is
the execution *risk*:

| strategy        | exec cost (bps) | timing risk σ (bps) | vs TWAP | vs VWAP |
|-----------------|-----------------|---------------------|---------|---------|
| **ML+Optimizer** (λ→0) | **5.11** | 66 | **+0.24** | **+0.90** |
| TWAP            | 5.35            | 63                  | 0.00    | +0.66   |
| VWAP            | 6.01            | 61                  | −0.66   | 0.00    |
| Front-loaded    | 6.11            | 56                  | −0.76   | −0.10   |
| Back-loaded     | 6.70            | 73                  | −1.35   | −0.69   |

At minimal risk aversion the optimizer has the **lowest controllable cost**. As
λ rises it executes earlier, trading cost for lower timing risk — and across λ
it achieves a **lower cost than every benchmark at equal timing risk** (see the
frontier chart).

<p align="center"><img src="reports/figures/07_frontier.png" width="520"></p>

---

## Crowded Execution: the edge is reflexive

Beating VWAP in isolation is one thing. The question this study asks is:
**what happens when everyone runs the same ML execution schedule?**
Their aggregate child orders congest the very buckets the schedule favours, so
the edge is *reflexive* — it erodes as it gets adopted. Only a simulator can
measure this (on historical data your own order leaves no footprint), which
turns "it's just simulation" into the reason the study is possible.

Run `python scripts/run_crowding.py` (`buy 100k`, crowd = 3×Q):

<p align="center"><img src="reports/figures/09_crowd_decay.png" width="820"></p>

1. **Adoption decay.** The edge over VWAP falls from +1.7 bps to **−0.8 bps** as
   adoption φ goes 0→1, crossing zero at **φ\* ≈ 0.67**. Past that point the ML
   crowd herds into the same buckets and does *worse* than naive VWAP.
2. **The best response turns contrarian.** As the crowd grows, the optimal reply
   shifts *away* from crowded buckets (front-loaded share 61% → 46%).
3. **Nash equilibrium.** With every executor best-responding, the fixed point
   converges (≈6 iterations) **back toward VWAP**, and the *price of crowding*
   (naive herding vs equilibrium) is ≈**1.09×** — competition erases the edge.

Caveat: φ\* depends on the impact regime (φ\* ≈ 0.60–0.79 as the impact
coefficient η ranges ±40%), so the contribution is the *mechanism and the decay
curve*, not a universal threshold.

> **Takeaway:** the individually-optimal execution policy is not collectively
> optimal. Modeling *who else is trading* matters as much as modeling cost.

---

## Adaptive (closed-loop) execution

The static schedule is decided at the open. A natural upgrade is a
**receding-horizon** policy that re-optimizes every few buckets from realized
volume and remaining inventory (`src/backtest/adaptive.py`). Run
`python scripts/run_adaptive.py`.

The finding is a clean negative result — execution cost (bps) by order size
(% of executable capacity):

| order size | static (plan + greedy carry) | naive adaptive | completion-aware |
|------------|------------------------------|----------------|------------------|
| 45%        | **5.29**                     | 5.38           | 5.39             |
| 70%        | **6.96**                     | 7.29           | 7.23             |
| 90%        | **9.66**                     | 10.51          | 10.40            |

Adaptive **does not beat** the static schedule at any size, and the gap widens
as participation caps bind. The mechanism: on thin days the optimal completion
play is to max out every bucket, which the static schedule's greedy `carry`
already does; the cost-optimal QP instead *defers* and leaves more unfilled at
the deadline (at 90% capacity ~11.7k shares vs static's ~8.2k — penalized). A
completion discipline (never trade below the consensus cumulative) recovers a
little but still trails.

Why: this market's only surprise is a near-uniform daily volume scale plus
noise — *schedule-invariant*, so there is no intraday structure for re-planning
to exploit, and the price is a pure random walk (no momentum to time). **Closed-
loop control pays only under structured, detectable deviations** (regime shifts,
autocorrelated intraday patterns); absent them, a well-built static plan with
greedy completion is hard to beat. That is the real answer to "when does
adaptation help vs fail?"

<p align="center"><img src="reports/figures/12_adaptive_vs_static.png" width="820"></p>

---

## How it fits together

```
User order (side, quantity Q, horizon, risk aversion λ, max participation ρ)
        │
        ▼
Market simulator ──► features (time / liquidity / risk / participation)
        │                         │
        │                         ▼
        │                 ML slippage model  ──► predicted cost curve per bucket
        │                                            │ linearize → (c0_t, slope_t)
        ▼                                            ▼
expected volume / spread / σ profiles ────────► execution optimizer (convex QP)
                                                     │  schedule x_t
                                                     ▼
                          execution simulator (ground-truth fills) ──► metrics
                                                     │
                                                     ▼
                                   TWAP / VWAP / front / back  ◄─ benchmarks
```

### The optimization problem

Choose shares `x_t` per bucket to minimize expected cost plus price risk:

```
minimize   (1/Q) Σ_t x_t (c0_t + slope_t · x_t / V_t)        # expected cost (bps)
         +  λ Σ_t (R_t / Q)² σ_t²                            # inventory price risk
subject to Σ_t x_t = Q                                       # finish the order
           0 ≤ x_t ≤ ρ · V_t                                 # max participation
           R_t = Q − cumsum(x)_t                             # remaining inventory
```

`c0_t` (spread floor) and `slope_t` (impact slope) come from **linearizing the
learned cost curve** at each bucket (`model(p=0)` and `model(p=ρ)`), so the
gradient-boosted model drives a clean convex QP. `V_t` and `σ_t` come from the
expected intraday profiles estimated on the training window. Solved with SciPy
SLSQP (analytic gradient), `trust-constr` fallback.

### Why decompose implementation shortfall

`IS = execution_cost + timing`. The execution cost (spread + temporary +
permanent impact) is what we control and forecast — it has low variance across
days. The timing term (the day's price drift weighted by the schedule) is
exogenous and mean-zero but has *huge* variance, so on a handful of days it
swamps the cost signal. Ranking strategies on raw IS measures luck; ranking on
the execution-cost component measures skill. λ trades cost against timing risk.

---

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

python scripts/run_mvp.py                       # full pipeline → tables + reports/figures
python scripts/run_mvp.py --lam 0 --quantity 150000 --side sell
python scripts/run_crowding.py                  # crowding study → φ*, price of crowding
python scripts/run_adaptive.py                  # static vs adaptive (closed-loop) execution
streamlit run src/dashboard/app.py              # interactive dashboard (+ Crowding tab)
pytest                                          # tests
```

`scripts/run_mvp.py` prints the model and backtest tables and writes
`reports/backtest_summary.csv`, `reports/backtest_runs.csv` and eight figures to
`reports/figures/`. LightGBM is used if installed; otherwise the pipeline falls
back to scikit-learn's `HistGradientBoostingRegressor` automatically.

---

## Repository layout

```
src/
  config.py                 # all tunables (market, order, training) in one place
  pipeline.py               # run_pipeline(): wires every stage end-to-end
  data/
    simulate.py             # ground-truth intraday market + cost law
    labels.py               # supervised slippage-cost training table
  features/
    build_features.py       # leakage-safe feature engineering (+ optimizer frame)
    volume_curve.py          # expected volume / spread / σ profiles
  models/
    slippage_model.py       # LightGBM / sklearn model + cost-curve linearization
    baseline.py             # mean-by-time-bucket baseline
    evaluate.py             # TimeSeriesSplit CV, regression + calibration metrics
  optimization/
    objective.py            # convex cost + risk objective and analytic gradient
    constraints.py          # completion, participation caps, feasibility
    execution_optimizer.py  # SLSQP solver + schedule_from_model()
  backtest/
    simulator.py            # common fill engine (impact, caps, IS decomposition)
    strategies.py           # TWAP / VWAP / front / back / ML+optimizer schedules
    metrics.py              # per-strategy aggregation
    benchmark.py            # run all strategies across held-out days
    crowd.py                # crowded execution: decay sweep, best-response, Nash
    adaptive.py             # closed-loop receding-horizon execution + policies
  dashboard/app.py          # Streamlit UI
  utils/plotting.py         # figures
tests/                      # optimizer / simulator / features / crowd / adaptive tests
scripts/run_mvp.py          # CLI entry point (pipeline + backtest)
scripts/run_crowding.py     # CLI entry point (crowding / reflexivity study)
scripts/run_adaptive.py     # CLI entry point (static vs adaptive execution)
reports/                    # generated CSVs and figures
```

---

## Design decisions

- **Simulated data.** Lets the project run anywhere and, crucially, lets us
  *validate* the optimizer against a known cost law. The cost model is a discrete
  Almgren-Chriss form: temporary cost `half_spread + η·participation` (amplified
  in wide-spread/illiquid buckets — a spread×participation interaction that
  rewards gradient boosting over a linear model) plus a permanent impact that
  scales with shares/ADV.
- **No look-ahead.** Expected profiles use an expanding mean over *prior* days;
  intraday features use only buckets `< t`; the model trains on early days and is
  validated walk-forward with `TimeSeriesSplit`, then tested on held-out days.
- **One model, clean QP.** The slippage model is the single ML deliverable; the
  optimizer consumes a per-bucket linearization of it so the schedule comes from
  a convex program with a unique optimum.

## Extensions

Order-book features · non-linear (square-root) impact · quantile regression for
worst-case slippage · robust optimization · an RL execution agent (PPO/SAC)
benchmarked against this classical optimizer · multi-asset execution · a live
paper-trading loop behind the same interface.

---

*Built an ML-driven optimal execution engine that forecasts short-term slippage
from intraday liquidity features and optimizes order slicing under market impact,
participation, and deadline constraints. Benchmarked against TWAP/VWAP with
walk-forward backtesting and implementation-shortfall decomposition, then showed
the ML edge is **reflexive** — it decays to zero at a critical adoption level and
the Nash equilibrium of competing executors converges back toward VWAP.*
