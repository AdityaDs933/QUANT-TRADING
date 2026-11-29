"""
Dynamic Position Sizing Engine (Day 11)
Authored by: Aditya (70% Component)

Implements institutional position sizing algorithms:
1. Fixed Fractional Sizing
2. Volatility Targeting: w_t = min(max_leverage, target_vol / realized_vol_t)
3. Fractional Kelly Criterion: f* = kelly_fraction * (p * b - q) / b
"""

from typing import Optional
import numpy as np
import pandas as pd


class PositionSizer:
    """
    Scales raw trading signals [-1, 1] into capital allocation weights [0, max_leverage].
    """

    def __init__(
        self,
        method: str = "vol_target",
        target_annual_vol: float = 0.20,
        max_leverage: float = 1.0,
        kelly_fraction: float = 0.25,
        win_loss_ratio: float = 1.15,
    ) -> None:
        self.method = method.lower()
        self.target_annual_vol = target_annual_vol
        self.max_leverage = max_leverage
        self.kelly_fraction = kelly_fraction
        self.win_loss_ratio = win_loss_ratio

    def size_positions(
        self,
        signals: pd.Series,
        realized_vol: Optional[pd.Series] = None,
        prob_up: Optional[pd.Series] = None,
    ) -> pd.Series:
        """
        Computes target portfolio weight w_t in [-max_leverage, +max_leverage].
        """
        if self.method == "fixed":
            weights = signals * self.max_leverage

        elif self.method == "vol_target":
            if realized_vol is None:
                raise ValueError("realized_vol is required for volatility targeting.")
            vol_aligned = realized_vol.reindex(signals.index).ffill().bfill()
            # Prevent division by zero
            safe_vol = np.maximum(vol_aligned.values, 0.05)
            vol_scalar = np.minimum(self.max_leverage, self.target_annual_vol / safe_vol)
            weights = signals * vol_scalar

        elif self.method == "kelly":
            if prob_up is None:
                raise ValueError("prob_up is required for Kelly Criterion sizing.")
            p = np.clip(prob_up.reindex(signals.index).values, 0.01, 0.99)
            q = 1.0 - p
            b = self.win_loss_ratio
            # Full Kelly: f* = (p*b - q) / b
            full_kelly = np.maximum(0.0, (p * b - q) / b)
            frac_kelly = np.minimum(self.max_leverage, self.kelly_fraction * full_kelly)
            weights = signals * frac_kelly

        else:
            raise ValueError(f"Unknown position sizing method: {self.method}")

        return pd.Series(weights, index=signals.index, name="position_weight").clip(
            -self.max_leverage, self.max_leverage
        )
