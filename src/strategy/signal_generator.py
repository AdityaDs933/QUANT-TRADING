"""
Trading Signal Generation Engine (Day 11)
Authored by: Aditya (70%) & Anhum (15% Signal Validation)

Translates ML probability forecasts and HMM regime states into discrete
trading signals (-1, 0, +1) or continuous confidence-weighted signals,
enforcing regime filters and deadband thresholds to prevent overtrading.
"""

from typing import Optional
import numpy as np
import pandas as pd


class MLSignalGenerator:
    """
    Converts out-of-sample ML directional probabilities into actionable trading signals.
    """

    def __init__(
        self,
        long_threshold: float = 0.52,
        short_threshold: float = 0.45,
        allow_short: bool = False,
        crisis_regime_id: int = 2,
        crisis_scale: float = 0.25,
    ) -> None:
        self.long_threshold = long_threshold
        self.short_threshold = short_threshold
        self.allow_short = allow_short
        self.crisis_regime_id = crisis_regime_id
        self.crisis_scale = crisis_scale

    def generate_signals(
        self,
        prob_up: pd.Series,
        regimes: Optional[pd.Series] = None,
    ) -> pd.Series:
        """
        Generates signals in [-1, 1]:
          - prob_up >= long_threshold  -> +1.0 (Long)
          - prob_up <= short_threshold -> -1.0 (Short if allow_short, else 0.0 Flat)
          - Otherwise (deadband)       ->  0.0 (Cash / Flat)
        If HMM regimes are provided, scales down exposure during Crisis Regime.
        """
        signals = pd.Series(0.0, index=prob_up.index, name="signal")
        signals.loc[prob_up >= self.long_threshold] = 1.0
        if self.allow_short:
            signals.loc[prob_up <= self.short_threshold] = -1.0

        # Regime-aware risk overlay
        if regimes is not None:
            aligned_regimes = regimes.reindex(signals.index).fillna(1)
            crisis_mask = aligned_regimes == self.crisis_regime_id
            signals.loc[crisis_mask] *= self.crisis_scale

        self.validate_signals(signals)
        return signals

    @staticmethod
    def validate_signals(signals: pd.Series) -> None:
        """Sanity check: no NaNs, bounded in [-1.0, 1.0]."""
        if signals.isna().any():
            raise ValueError("Generated signals contain NaN values.")
        if (signals.abs() > 1.0 + 1e-9).any():
            raise ValueError("Signals exceed [-1.0, 1.0] bounds.")
