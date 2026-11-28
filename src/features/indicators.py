"""
Technical Indicator Helper Functions
Authored by: Anhum (15% Component)

Provides clean, vectorized, strictly causal technical indicator calculations:
- Trend: SMA, EMA, MACD
- Momentum / Oscillators: RSI (Wilder's), ROC
- Volatility: Bollinger Bands, Average True Range (ATR)
- Volume / Flow: On-Balance Volume (OBV), Rolling VWAP, Chaikin Money Flow (CMF)
"""

from typing import Tuple
import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index (Wilder's Smoothing Method).
    Bounded in [0, 100].
    """
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi_val = 100.0 - (100.0 / (1.0 + rs))
    # Where avg_loss == 0 and avg_gain > 0, RSI = 100
    rsi_val = rsi_val.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    # Where both == 0, RSI = 50
    rsi_val = rsi_val.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return rsi_val


def macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Moving Average Convergence Divergence (MACD).
    Returns: (macd_line, signal_line, macd_histogram)
    """
    ema_fast = ema(series, span=fast)
    ema_slow = ema(series, span=slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    macd_hist = macd_line - signal_line
    return macd_line, signal_line, macd_hist


def bollinger_bands(
    series: pd.Series, period: int = 20, num_std: float = 2.0
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Bollinger Bands, %B position, and Bandwidth.
    Returns: (upper, middle, lower, pct_b, bandwidth)
    """
    middle = sma(series, window=period)
    std = series.rolling(window=period, min_periods=period).std()
    upper = middle + num_std * std
    lower = middle - num_std * std

    band_width_abs = (upper - lower).replace(0.0, np.nan)
    pct_b = (series - lower) / band_width_abs
    bandwidth = (upper - lower) / middle.replace(0.0, np.nan)
    return upper, middle, lower, pct_b, bandwidth


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Average True Range (ATR) using Wilder's smoothing.
    True Range = max(H - L, |H - C_{t-1}|, |L - C_{t-1}|)
    """
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume (cumulative signed volume flow)."""
    direction = np.sign(close.diff()).fillna(0.0)
    return (direction * volume).cumsum()


def rolling_vwap(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, window: int = 20
) -> pd.Series:
    """Rolling Volume-Weighted Average Price using typical price (H+L+C)/3."""
    typical_price = (high + low + close) / 3.0
    pv = typical_price * volume
    cum_pv = pv.rolling(window=window, min_periods=window).sum()
    cum_vol = volume.rolling(window=window, min_periods=window).sum().replace(0.0, np.nan)
    return cum_pv / cum_vol


def cmf(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20
) -> pd.Series:
    """
    Chaikin Money Flow (CMF) over rolling period.
    Bounded in [-1, 1].
    """
    hl_range = (high - low).replace(0.0, np.nan)
    mf_multiplier = ((close - low) - (high - close)) / hl_range
    mf_multiplier = mf_multiplier.fillna(0.0)
    mf_volume = mf_multiplier * volume
    vol_sum = volume.rolling(window=period, min_periods=period).sum().replace(0.0, np.nan)
    return mf_volume.rolling(window=period, min_periods=period).sum() / vol_sum
