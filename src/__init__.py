"""Optimal Execution with ML Slippage Forecasting.

A reproducible research pipeline that:
  1. simulates realistic intraday market data (price, volume, spread, volatility),
  2. forecasts short-term execution slippage with a machine-learning model,
  3. optimizes an order-execution schedule under participation/deadline constraints,
  4. backtests the strategy against TWAP / VWAP / front- / back-loaded benchmarks.

The core idea is *decision quality under constraints*, not price prediction.
"""

__version__ = "0.1.0"
