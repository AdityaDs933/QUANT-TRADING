"""
Friction-Aware Vectorized Backtesting Engine (Day 12)
Authored by: Aditya (70%) & Anhum (15% Benchmark)

Simulates realistic portfolio equity evolution with:
1. Strict t+1 execution lag (signal generated at close of t executes at t+1)
2. Proportional brokerage commissions (commission_bps)
3. Linear market-impact slippage (slippage_bps)
4. Turnover accounting & Buy-and-Hold benchmark comparison
"""

from typing import Dict
import numpy as np
import pandas as pd


class VectorizedBacktester:
    """
    Event-aware vectorized backtester enforcing realistic market microstructure friction.
    """

    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission_bps: float = 10.0,
        slippage_bps: float = 5.0,
        execution_lag: int = 1,
    ) -> None:
        self.initial_capital = initial_capital
        self.commission_rate = commission_bps / 10000.0
        self.slippage_rate = slippage_bps / 10000.0
        self.total_friction_rate = self.commission_rate + self.slippage_rate
        self.execution_lag = execution_lag

    def run(
        self,
        prices: pd.Series,
        target_weights: pd.Series,
    ) -> pd.DataFrame:
        """
        Executes backtest over aligned price and target weight series.
        Returns DataFrame containing gross returns, friction costs, net returns,
        strategy equity, benchmark equity, and turnover.
        """
        aligned_idx = target_weights.index.intersection(prices.index)
        p = prices.loc[aligned_idx]
        w_target = target_weights.loc[aligned_idx]

        # Simple arithmetic asset returns: R_t = (P_t / P_{t-1}) - 1
        asset_returns = p.pct_change().fillna(0.0)

        # Shift target weights by execution_lag (t -> t+1) to prevent lookahead bias
        executed_weights = w_target.shift(self.execution_lag).fillna(0.0)

        # Turnover at t: |w_t - w_{t-1}|
        turnover = executed_weights.diff().abs().fillna(executed_weights.abs())

        # Gross strategy return
        gross_returns = executed_weights * asset_returns

        # Transaction cost + slippage deducted on every weight change
        friction_costs = turnover * self.total_friction_rate

        # Net strategy return
        net_returns = gross_returns - friction_costs

        # Portfolio Equity Curves
        strategy_equity = self.initial_capital * (1.0 + net_returns).cumprod()
        benchmark_equity = self.initial_capital * (1.0 + asset_returns).cumprod()

        return pd.DataFrame(
            {
                "price": p,
                "asset_return": asset_returns,
                "position_weight": executed_weights,
                "turnover": turnover,
                "gross_return": gross_returns,
                "friction_cost": friction_costs,
                "net_return": net_returns,
                "strategy_equity": strategy_equity,
                "benchmark_equity": benchmark_equity,
            },
            index=aligned_idx,
        )
