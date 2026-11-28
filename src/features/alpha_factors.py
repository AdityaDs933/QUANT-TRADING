"""
Quantitative Alpha Factor Engineering Engine
Authored by: Aditya (70% Component)

Constructs a leakage-free, stationary feature matrix spanning:
1. Multi-horizon Momentum & Trend factors
2. Mean Reversion & Oscillator factors
3. Range-based Volatility Estimators (Parkinson, Garman-Klass, ATR, Realized Vol)
4. Volume & Order-Flow proxies (VWAP deviation, CMF, OBV ROC, Volume Z-Score)
5. Memory-preserving Fractional Differentiation (d = 0.35)
6. Cross-Asset Relative Alpha (Excess return & Rolling Beta vs Benchmark)
"""

from typing import Optional
import numpy as np
import pandas as pd

from src.features.indicators import (
    sma,
    ema,
    rsi,
    macd,
    bollinger_bands,
    atr,
    obv,
    rolling_vwap,
    cmf,
)
from src.utils.stationarity import FractionalDifferentiator


class AlphaFactorEngine:
    """
    Generates strictly causal, scale-invariant alpha features from OHLCV data.
    Every feature at timestamp t depends ONLY on data at <= t.
    """

    def __init__(self, frac_diff_d: float = 0.35) -> None:
        self.frac_diff_d = frac_diff_d

    @staticmethod
    def parkinson_volatility(high: pd.Series, low: pd.Series, window: int = 21) -> pd.Series:
        """
        Parkinson (1980) high-low range volatility estimator (annualized):
            sigma_P = sqrt( (1 / (4 * N * ln(2))) * sum(ln(H_t / L_t)^2) ) * sqrt(252)
        Up to 5x more statistically efficient than close-to-close volatility.
        """
        hl_log_sq = np.log(high / low) ** 2
        factor = 1.0 / (4.0 * np.log(2.0))
        rolling_var = factor * hl_log_sq.rolling(window=window, min_periods=window).mean()
        return np.sqrt(rolling_var) * np.sqrt(252.0)

    @staticmethod
    def garman_klass_volatility(
        open_p: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, window: int = 21
    ) -> pd.Series:
        """
        Garman-Klass (1980) OHLC volatility estimator (annualized):
            sigma_GK^2 = 0.5 * ln(H/L)^2 - (2*ln(2) - 1) * ln(C/O)^2
        """
        hl_term = 0.5 * (np.log(high / low) ** 2)
        co_term = (2.0 * np.log(2.0) - 1.0) * (np.log(close / open_p) ** 2)
        daily_var = (hl_term - co_term).clip(lower=0.0)
        return np.sqrt(daily_var.rolling(window=window, min_periods=window).mean()) * np.sqrt(252.0)

    def build_features(
        self, df: pd.DataFrame, benchmark_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Builds the complete feature matrix for a single asset DataFrame.
        Input df must contain: Open, High, Low, Close, Adj Close, Volume.
        """
        feat = pd.DataFrame(index=df.index)

        open_p = df["Open"]
        high = df["High"]
        low = df["Low"]
        close = df["Adj Close"]
        volume = df["Volume"]

        # ------------------------------------------------------------------
        # 1. Log Returns & Multi-Horizon Momentum
        # ------------------------------------------------------------------
        log_ret_1d = np.log(close / close.shift(1))
        feat["ret_1d"] = log_ret_1d
        feat["ret_5d"] = np.log(close / close.shift(5))
        feat["ret_10d"] = np.log(close / close.shift(10))
        feat["ret_21d"] = np.log(close / close.shift(21))
        feat["ret_63d"] = np.log(close / close.shift(63))

        # Lagged daily returns (short-term autoregressive structure)
        feat["ret_lag1"] = log_ret_1d.shift(1)
        feat["ret_lag2"] = log_ret_1d.shift(2)

        # ------------------------------------------------------------------
        # 2. Trend & Moving Average Ratios (Normalized & Stationary)
        # ------------------------------------------------------------------
        ema_10 = ema(close, 10)
        ema_20 = ema(close, 20)
        ema_50 = ema(close, 50)
        ema_200 = ema(close, 200)

        feat["price_ema20_ratio"] = (close / ema_20) - 1.0
        feat["price_ema50_ratio"] = (close / ema_50) - 1.0
        feat["price_ema200_ratio"] = (close / ema_200) - 1.0
        feat["ema10_ema50_spread"] = (ema_10 / ema_50) - 1.0

        macd_line, macd_sig, macd_hist = macd(close, fast=12, slow=26, signal=9)
        # Normalize MACD by current price for scale invariance across regimes
        feat["macd_norm"] = macd_line / close
        feat["macd_hist_norm"] = macd_hist / close

        # ------------------------------------------------------------------
        # 3. Mean Reversion & Oscillators
        # ------------------------------------------------------------------
        feat["rsi_14"] = rsi(close, period=14) / 100.0  # Scaled to [0, 1]
        _, sma_20, _, pct_b, bb_width = bollinger_bands(close, period=20, num_std=2.0)
        feat["bb_pct_b"] = pct_b
        feat["bb_width"] = bb_width

        rolling_std_20 = close.rolling(window=20, min_periods=20).std().replace(0.0, np.nan)
        feat["price_zscore_20"] = (close - sma_20) / rolling_std_20

        # ------------------------------------------------------------------
        # 4. Volatility Estimators & Regime Proxies
        # ------------------------------------------------------------------
        vol_10 = log_ret_1d.rolling(window=10, min_periods=10).std() * np.sqrt(252.0)
        vol_21 = log_ret_1d.rolling(window=21, min_periods=21).std() * np.sqrt(252.0)
        vol_63 = log_ret_1d.rolling(window=63, min_periods=63).std() * np.sqrt(252.0)

        feat["vol_10d"] = vol_10
        feat["vol_21d"] = vol_21
        feat["vol_ratio_10_63"] = vol_10 / vol_63.replace(0.0, np.nan)
        feat["parkinson_vol_21d"] = self.parkinson_volatility(high, low, window=21)
        feat["garman_klass_vol_21d"] = self.garman_klass_volatility(open_p, high, low, close, window=21)
        feat["atr_norm_14"] = atr(high, low, close, period=14) / close

        # ------------------------------------------------------------------
        # 5. Volume & Order-Flow Proxies
        # ------------------------------------------------------------------
        vol_mean_20 = volume.rolling(window=20, min_periods=20).mean()
        vol_std_20 = volume.rolling(window=20, min_periods=20).std().replace(0.0, np.nan)
        feat["volume_zscore_20"] = (volume - vol_mean_20) / vol_std_20

        obv_series = obv(close, volume)
        obv_mean = obv_series.rolling(window=20, min_periods=20).mean()
        obv_std = obv_series.rolling(window=20, min_periods=20).std().replace(0.0, np.nan)
        feat["obv_zscore_20"] = (obv_series - obv_mean) / obv_std

        vwap_20 = rolling_vwap(high, low, close, volume, window=20)
        feat["vwap_20_dev"] = (close / vwap_20) - 1.0
        feat["cmf_20"] = cmf(high, low, close, volume, period=20)

        # ------------------------------------------------------------------
        # 6. Memory-Preserving Fractional Differentiation (Day 3 Integration)
        # ------------------------------------------------------------------
        log_price = np.log(close)
        log_price.name = "log_price"
        frac_series = FractionalDifferentiator.fractional_diff_fixed_window(
            log_price, d=self.frac_diff_d, threshold=1e-3
        )
        feat[f"frac_diff_d{int(self.frac_diff_d * 100)}"] = frac_series

        # ------------------------------------------------------------------
        # 7. Cross-Asset Relative Alpha (vs Benchmark, e.g., SPY)
        # ------------------------------------------------------------------
        if benchmark_df is not None:
            bench_close = benchmark_df["Adj Close"].reindex(df.index).ffill()
            bench_ret_1d = np.log(bench_close / bench_close.shift(1))
            bench_ret_5d = np.log(bench_close / bench_close.shift(5))
            bench_ret_21d = np.log(bench_close / bench_close.shift(21))

            feat["excess_ret_5d"] = feat["ret_5d"] - bench_ret_5d
            feat["excess_ret_21d"] = feat["ret_21d"] - bench_ret_21d

            cov_63 = log_ret_1d.rolling(63, min_periods=30).cov(bench_ret_1d)
            var_63 = bench_ret_1d.rolling(63, min_periods=30).var().replace(0.0, np.nan)
            feat["rolling_beta_63"] = cov_63 / var_63

        return feat
