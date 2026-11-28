"""
Unit Tests for Feature Engineering & Target Labeling
Authored by: Tanveer (15% Component)

Verifies:
1. Zero Lookahead Bias (future price perturbation leaves past features identical)
2. Indicator bounds (RSI in [0, 100], CMF in [-1, 1])
3. Parkinson and Garman-Klass volatility estimators positivity
4. Triple-Barrier labeling accuracy on deterministic price paths
"""

import numpy as np
import pandas as pd
import pytest

from src.features.indicators import rsi, macd, bollinger_bands, cmf, atr
from src.features.alpha_factors import AlphaFactorEngine
from src.features.targets import TargetEngineer


@pytest.fixture
def synthetic_ohlcv():
    """Generates a deterministic 300-bar OHLCV DataFrame."""
    np.random.seed(42)
    n = 300
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    returns = np.random.normal(0.0005, 0.015, size=n)
    close = 100.0 * np.exp(np.cumsum(returns))
    open_p = close * (1.0 + np.random.normal(0, 0.002, size=n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(np.random.normal(0.005, 0.003, size=n)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(np.random.normal(0.005, 0.003, size=n)))
    volume = np.random.lognormal(mean=14.0, sigma=0.3, size=n)

    return pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": volume,
        },
        index=dates,
    )


def test_zero_lookahead_bias_in_features(synthetic_ohlcv):
    """
    CRITICAL QUANT TEST:
    Perturbing prices AFTER index t0 (e.g. t > 250) must leave EVERY feature
    at t <= 250 bit-for-bit identical.
    """
    engine = AlphaFactorEngine(frac_diff_d=0.35)
    feat_orig = engine.build_features(synthetic_ohlcv)

    # Corrupt future prices after bar 250
    df_perturbed = synthetic_ohlcv.copy()
    cutoff = 250
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("Adj Close")] *= 5.0
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("High")] *= 5.0
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("Low")] *= 5.0
    df_perturbed.iloc[cutoff + 1 :, df_perturbed.columns.get_loc("Volume")] *= 10.0

    feat_pert = engine.build_features(df_perturbed)

    # Assert exact equality up to cutoff
    pd.testing.assert_frame_equal(
        feat_orig.iloc[: cutoff + 1],
        feat_pert.iloc[: cutoff + 1],
    )


def test_indicator_bounds(synthetic_ohlcv):
    """Verifies RSI in [0, 100] and CMF in [-1, 1]."""
    rsi_vals = rsi(synthetic_ohlcv["Adj Close"], period=14).dropna()
    assert (rsi_vals >= 0.0).all() and (rsi_vals <= 100.0).all()

    cmf_vals = cmf(
        synthetic_ohlcv["High"],
        synthetic_ohlcv["Low"],
        synthetic_ohlcv["Adj Close"],
        synthetic_ohlcv["Volume"],
        period=20,
    ).dropna()
    assert (cmf_vals >= -1.0 - 1e-9).all() and (cmf_vals <= 1.0 + 1e-9).all()


def test_range_volatility_estimators(synthetic_ohlcv):
    """Parkinson and Garman-Klass estimators should be strictly positive."""
    p_vol = AlphaFactorEngine.parkinson_volatility(
        synthetic_ohlcv["High"], synthetic_ohlcv["Low"], window=21
    ).dropna()
    gk_vol = AlphaFactorEngine.garman_klass_volatility(
        synthetic_ohlcv["Open"],
        synthetic_ohlcv["High"],
        synthetic_ohlcv["Low"],
        synthetic_ohlcv["Adj Close"],
        window=21,
    ).dropna()

    assert (p_vol > 0).all()
    assert (gk_vol > 0).all()


def test_triple_barrier_deterministic_triggers():
    """
    Tests Triple-Barrier labeling on a controlled sequence where profit-take
    and stop-loss are explicitly triggered.
    """
    # 25 days of steady slight oscillation to stabilize vol, then a sharp rally, then sharp crash
    np.random.seed(123)
    base = 100.0 + np.random.normal(0, 0.5, size=25)
    # Index 25 is 100.0 -> Index 26 jumps to 115.0 (hits upper profit take)
    # Index 27 is 100.0 -> Index 28 drops to 85.0 (hits lower stop loss)
    prices = pd.Series(np.concatenate([base, [100.0, 115.0, 100.0, 85.0, 86.0, 87.0, 88.0, 89.0, 90.0]]))
    labels = TargetEngineer.triple_barrier_labels(prices, horizon=3, pt_mult=1.5, sl_mult=1.5, vol_window=20)

    # At index 25 (price=100), next day jumps to 115 (+15%) -> must be +1.0
    assert labels.iloc[25] == 1.0
    # At index 27 (price=100), next day crashes to 85 (-15%) -> must be -1.0
    assert labels.iloc[27] == -1.0
    # Last 3 indices (horizon=3) must be NaN to prevent leakage
    assert labels.iloc[-3:].isna().all()
