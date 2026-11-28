"""
Target Variable Engineering (Forward Returns & Triple-Barrier Labeling)
Authored by: Aditya (70% Component)

Implements strictly labeled predictive targets:
1. Forward k-day Log Return (for regression models)
2. Binary Directional Label (for standard classification)
3. Triple-Barrier Method (Marcos López de Prado, AFML Chapter 3):
   Sets dynamic volatility-scaled upper (profit-take), lower (stop-loss),
   and vertical (time-expiration) barriers, labeling {-1, 0, +1} based on
   which barrier is touched first.
"""

from typing import Optional
import numpy as np
import pandas as pd


class TargetEngineer:
    """
    Constructs forward-looking ML targets aligned at decision time t.
    Note: Targets inherently look forward [t+1, t+h]; therefore, rows near the
    end of the dataset where t+h exceeds available data are NaN.
    """

    @staticmethod
    def forward_returns(prices: pd.Series, horizon: int = 5) -> pd.Series:
        """
        Computes forward h-day log return:
            y_t = ln(P_{t+h} / P_t)
        """
        if horizon <= 0:
            raise ValueError("Horizon must be strictly positive.")
        fwd = np.log(prices.shift(-horizon) / prices)
        fwd.name = f"target_fwd_ret_{horizon}d"
        return fwd

    @staticmethod
    def binary_direction(
        prices: pd.Series, horizon: int = 5, threshold: float = 0.0
    ) -> pd.Series:
        """
        Binary directional classification target:
            1 if forward h-day return > threshold, else 0.
        Preserves NaNs at the tail where future price is unknown.
        """
        fwd = TargetEngineer.forward_returns(prices, horizon=horizon)
        labels = pd.Series(np.nan, index=prices.index, name=f"target_dir_{horizon}d")
        valid_mask = fwd.notna()
        labels.loc[valid_mask] = (fwd.loc[valid_mask] > threshold).astype(float)
        return labels

    @staticmethod
    def triple_barrier_labels(
        prices: pd.Series,
        horizon: int = 5,
        pt_mult: float = 1.5,
        sl_mult: float = 1.5,
        vol_window: int = 20,
    ) -> pd.Series:
        """
        Marcos López de Prado's Triple-Barrier Labeling Method:
        At each decision timestamp t:
          - Daily volatility sigma_t is estimated causally up to t.
          - Horizon-scaled barrier width: delta_t = sigma_t * sqrt(horizon)
          - Upper Profit-Take Barrier: P_t * (1 + pt_mult * delta_t)
          - Lower Stop-Loss Barrier:   P_t * (1 - sl_mult * delta_t)
          - Vertical Expiration:       t + horizon

        Returns Series with values in {-1.0, 0.0, 1.0} (and NaN where insufficient
        future data or insufficient history for volatility).
        """
        log_ret = np.log(prices / prices.shift(1))
        daily_vol = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

        labels = pd.Series(np.nan, index=prices.index, name=f"target_tb_{horizon}d")
        price_vals = prices.values
        vol_vals = daily_vol.values
        n = len(prices)
        sqrt_h = np.sqrt(horizon)

        for i in range(vol_window, n - horizon):
            sigma_t = vol_vals[i]
            p_t = price_vals[i]
            if np.isnan(sigma_t) or sigma_t <= 0 or p_t <= 0:
                continue

            delta = sigma_t * sqrt_h
            upper_barrier = p_t * (1.0 + pt_mult * delta)
            lower_barrier = p_t * (1.0 - sl_mult * delta)

            label = 0.0  # Default if vertical barrier is reached first
            for step in range(1, horizon + 1):
                future_p = price_vals[i + step]
                if future_p >= upper_barrier:
                    label = 1.0
                    break
                elif future_p <= lower_barrier:
                    label = -1.0
                    break

            labels.iloc[i] = label

        return labels

    @staticmethod
    def build_targets(prices: pd.Series, horizon: int = 5) -> pd.DataFrame:
        """Generates all standard target columns aligned in a DataFrame."""
        return pd.DataFrame(
            {
                f"target_fwd_ret_{horizon}d": TargetEngineer.forward_returns(prices, horizon=horizon),
                f"target_dir_{horizon}d": TargetEngineer.binary_direction(prices, horizon=horizon),
                f"target_tb_{horizon}d": TargetEngineer.triple_barrier_labels(prices, horizon=horizon),
            },
            index=prices.index,
        )
