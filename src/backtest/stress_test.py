"""
Synthetic Stress-Testing Engine (Day 13)
Authored by: Aditya (70% Component)

Evaluates trained ML trading pipelines against synthetic Merton Jump-Diffusion
crash regimes and Geometric Brownian Motion paths to verify resilience
under unseen black-swan market shocks.
"""

from typing import Dict
import pandas as pd

from src.features.alpha_factors import AlphaFactorEngine
from src.strategy.signal_generator import MLSignalGenerator
from src.strategy.position_sizer import PositionSizer
from src.backtest.engine import VectorizedBacktester
from src.backtest.metrics import RiskMetricsEngine


class StressTester:
    """
    Runs trained selector, ML model, and regime detector on synthetic stress-test markets.
    """

    @staticmethod
    def evaluate_on_synthetic(
        synthetic_ohlcv: pd.DataFrame,
        model,
        selector,
        regime_detector,
        signal_gen: MLSignalGenerator,
        sizer: PositionSizer,
        backtester: VectorizedBacktester,
        label: str = "SYN_MERTON",
    ) -> Dict[str, float]:
        """
        Generates features causally on synthetic OHLCV, runs inference using
        frozen real-market model & regime detector, and returns strategy vs benchmark metrics.
        """
        engine = AlphaFactorEngine(frac_diff_d=0.35)
        feat_full = engine.build_features(synthetic_ohlcv, benchmark_df=None).dropna()

        # Align to selector's trained features (fill missing cross-asset cols with 0 if synthetic)
        for col in selector.selected_features_:
            if col not in feat_full.columns:
                feat_full[col] = 0.0

        X_scaled = selector.transform(feat_full)
        probs = model.predict_proba(X_scaled)["prob_up"]
        regimes = regime_detector.predict(feat_full)

        signals = signal_gen.generate_signals(probs, regimes=regimes)
        weights = sizer.size_positions(signals, realized_vol=feat_full["vol_21d"], prob_up=probs)

        prices = synthetic_ohlcv["Adj Close"].reindex(weights.index)
        bt = backtester.run(prices, weights)

        strat_metrics = RiskMetricsEngine.compute_all_metrics(
            bt["net_return"], turnover=bt["turnover"]
        )
        bench_metrics = RiskMetricsEngine.compute_all_metrics(bt["asset_return"])

        return {
            "scenario": label,
            "strategy_cagr": strat_metrics["cagr"],
            "strategy_sharpe": strat_metrics["sharpe_ratio"],
            "strategy_mdd": strat_metrics["max_drawdown"],
            "strategy_cvar95": strat_metrics["cvar_95"],
            "benchmark_cagr": bench_metrics["cagr"],
            "benchmark_sharpe": bench_metrics["sharpe_ratio"],
            "benchmark_mdd": bench_metrics["max_drawdown"],
        }
