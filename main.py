"""
Master End-to-End Quantitative Trading System Pipeline (Day 14)
Authored by: Aditya (70% Lead)

Orchestrates the full quantitative research & execution workflow:
1. Configuration & Data Loading (Processed feature matrices + raw prices)
2. Purged Walk-Forward Cross-Validation across 4 ML architectures:
   - Logistic Regression (L2 Baseline)
   - ElasticNet Regression (L1+L2 Baseline)
   - Random Forest (Bagged Non-Linear Ensemble)
   - XGBoost (Regularized Gradient Boosting)
3. SHAP Global Feature Attribution
4. Causal Gaussian HMM Market Regime Detection
5. Strategy Signal Generation + Volatility-Targeted Sizing
6. Friction-Aware Vectorized Backtesting (t+1 lag, 15 bps total friction)
7. Quantitative Risk Attribution (Sharpe, Sortino, Calmar, VaR, CVaR)
8. Synthetic Stress Testing (Merton Jump-Diffusion & GBM)
9. Institutional Tear Sheet Figure Generation
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.utils.config_parser import ConfigParser
from src.utils.validation import PurgedWalkForwardCV
from src.utils.explainability import SHAPExplainer
from src.models import (
    QuantLogisticBaseline,
    QuantElasticNetBaseline,
    QuantRandomForest,
    QuantXGBoost,
    MarketRegimeDetector,
    ModelEvaluator,
)
from src.strategy import MLSignalGenerator, PositionSizer
from src.backtest import VectorizedBacktester, RiskMetricsEngine, StressTester
from src.backtest.tearsheet import (
    plot_tearsheet_equity,
    plot_model_comparison,
    plot_hmm_regimes,
    plot_monthly_returns_heatmap,
)


def run_pipeline(primary_asset: str = "AAPL") -> None:
    print("=" * 75)
    print(f" QUANTITATIVE TRADING SYSTEM — END-TO-END EXECUTION ({primary_asset})")
    print("=" * 75)

    cfg = ConfigParser("config/config.yaml")
    processed_dir = Path(cfg.get("data", "processed_dir", default="data/processed"))
    n_splits = cfg.get("validation", "n_splits", default=5)
    purge_win = cfg.get("validation", "purge_window", default=5)
    embargo_win = cfg.get("validation", "embargo_window", default=5)

    initial_cap = cfg.get("backtest", "initial_capital", default=100000.0)
    comm_bps = cfg.get("backtest", "commission_bps", default=10.0)
    slip_bps = cfg.get("backtest", "slippage_bps", default=5.0)
    rf_rate = cfg.get("backtest", "risk_free_rate", default=0.04)

    # 1. Load feature matrix and aligned prices
    feat_path = processed_dir / f"{primary_asset}_features.parquet"
    price_path = processed_dir / f"{primary_asset}_processed.parquet"
    df_all = pd.read_parquet(feat_path)
    df_price = pd.read_parquet(price_path)

    target_cols = [c for c in df_all.columns if c.startswith("target_")]
    feature_cols = [c for c in df_all.columns if c not in target_cols]

    X = df_all[feature_cols]
    y_dir = df_all["target_dir_5d"]
    y_fwd = df_all["target_fwd_ret_5d"]
    prices = df_price["Adj Close"].reindex(X.index)

    print(f"\n[1/7] Loaded {primary_asset}: {len(X)} valid samples, {len(feature_cols)} alpha factors.")

    # 2. Purged Walk-Forward Model Evaluation
    print(f"\n[2/7] Running Purged Walk-Forward CV (splits={n_splits}, purge={purge_win}, embargo={embargo_win})...")
    cv = PurgedWalkForwardCV(n_splits=n_splits, purge_window=purge_win, embargo_window=embargo_win)

    model_factories = {
        "Logistic_L2": lambda: QuantLogisticBaseline(C=0.1),
        "ElasticNet": lambda: QuantElasticNetBaseline(alpha=0.05, l1_ratio=0.5),
        "RandomForest": lambda: QuantRandomForest(n_estimators=200, max_depth=5, min_samples_leaf=25),
        "XGBoost": lambda: QuantXGBoost(n_estimators=250, max_depth=3, learning_rate=0.03),
    }

    model_results = {}
    oos_store = {}
    last_xgb_model = None
    last_xgb_selector = None

    for name, factory in model_factories.items():
        oos_df, metrics, fitted_model, fitted_selector = ModelEvaluator.run_walk_forward_cv(
            model_factory=factory,
            X=X,
            y=y_dir,
            fwd_returns=y_fwd,
            cv=cv,
        )
        model_results[name] = metrics
        oos_store[name] = oos_df
        if name == "XGBoost":
            last_xgb_model = fitted_model
            last_xgb_selector = fitted_selector
            fitted_model.save_checkpoint(f"models/checkpoints/{primary_asset}_xgb.joblib")

    comp_df = pd.DataFrame(model_results).T
    print("\n--- OUT-OF-SAMPLE MODEL COMPARISON ---")
    print(comp_df[["accuracy", "f1", "roc_auc", "log_loss", "rank_ic", "n_oos_samples"]].round(4).to_string())

    # 3. SHAP Interpretability
    print("\n[3/7] Computing SHAP Alpha Attributions on XGBoost...")
    X_selected_last = last_xgb_selector.transform(X.iloc[-300:])
    shap_exp = SHAPExplainer(last_xgb_model)
    top_shap = shap_exp.plot_global_importance(X_selected_last, top_n=12)
    print("  Top 5 Alpha Drivers by Mean |SHAP|:")
    for feat_name, val in top_shap.head(5).items():
        print(f"    - {feat_name:<22}: {val:.4f}")

    # 4. Causal HMM Market Regime Detection
    print("\n[4/7] Fitting Causal Gaussian HMM Regime Detector (3 States)...")
    # Fit on first 40% (initial training period), then forward-filter causally across entire OOS span
    split_cut = int(len(X) * 0.40)
    regime_detector = MarketRegimeDetector(method="hmm", n_regimes=3, random_state=42)
    regime_detector.fit(X.iloc[:split_cut])
    regimes = regime_detector.predict(X)
    regime_counts = regimes.value_counts().sort_index().to_dict()
    print(f"  Regime Distribution (0=Calm, 1=Normal, 2=Crisis): {regime_counts}")

    # 5. Strategy Signal Generation & Dynamic Position Sizing
    print("\n[5/7] Generating Regime-Gated Signals & Volatility-Targeted Positions...")
    xgb_oos = oos_store["XGBoost"]
    oos_regimes = regimes.reindex(xgb_oos.index)
    oos_vol = X["vol_21d"].reindex(xgb_oos.index)

    sig_gen = MLSignalGenerator(long_threshold=0.51, crisis_regime_id=2, crisis_scale=0.35)
    signals = sig_gen.generate_signals(xgb_oos["prob_up"], regimes=oos_regimes)

    sizer = PositionSizer(method="vol_target", target_annual_vol=0.22, max_leverage=1.0)
    weights = sizer.size_positions(signals, realized_vol=oos_vol, prob_up=xgb_oos["prob_up"])

    # 6. Friction-Aware Backtesting & Quantitative Risk Attribution
    print("\n[6/7] Running Friction-Aware Backtest (10 bps comm + 5 bps slip + t+1 lag)...")
    backtester = VectorizedBacktester(
        initial_capital=initial_cap, commission_bps=comm_bps, slippage_bps=slip_bps, execution_lag=1
    )
    bt_df = backtester.run(prices=prices, target_weights=weights)

    strat_metrics = RiskMetricsEngine.compute_all_metrics(
        bt_df["net_return"], risk_free_rate=rf_rate, turnover=bt_df["turnover"]
    )
    bench_metrics = RiskMetricsEngine.compute_all_metrics(
        bt_df["asset_return"], risk_free_rate=rf_rate
    )

    risk_comp = pd.DataFrame(
        [strat_metrics, bench_metrics],
        index=[f"ML Strategy ({primary_asset})", f"Buy & Hold ({primary_asset})"],
    )
    print("\n--- OUT-OF-SAMPLE BACKTEST & RISK ATTRIBUTION ---")
    display_cols = [
        "cumulative_return", "cagr", "annualized_vol", "sharpe_ratio",
        "sortino_ratio", "calmar_ratio", "max_drawdown", "var_95_hist", "cvar_95", "profit_factor"
    ]
    print(risk_comp[display_cols].round(4).to_string())

    # 7. Synthetic Stress Testing & Tear Sheet Generation
    print("\n[7/7] Running Synthetic Stress Tests & Generating Tear Sheets...")
    stress_results = []
    for syn_name in ["SYN_MERTON", "SYN_GBM"]:
        syn_path = processed_dir / f"{syn_name}_processed.parquet"
        if syn_path.exists():
            syn_df = pd.read_parquet(syn_path)
            res = StressTester.evaluate_on_synthetic(
                syn_df, last_xgb_model, last_xgb_selector, regime_detector, sig_gen, sizer, backtester, label=syn_name
            )
            stress_results.append(res)
    if stress_results:
        stress_df = pd.DataFrame(stress_results).set_index("scenario")
        print("\n--- SYNTHETIC BLACK-SWAN STRESS TEST ---")
        print(stress_df.round(4).to_string())

    # Save Tear Sheet Plots
    plot_tearsheet_equity(bt_df, asset_name=primary_asset)
    plot_model_comparison(comp_df)
    plot_hmm_regimes(prices, regimes, asset_name=primary_asset)
    plot_monthly_returns_heatmap(bt_df["net_return"], asset_name=f"ML Strategy ({primary_asset})")

    print("\n" + "=" * 75)
    print(" FULL PIPELINE EXECUTION COMPLETE — Tear Sheets saved to reports/figures/")
    print("=" * 75)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Quantitative Trading ML Pipeline")
    parser.add_argument(
        "--asset",
        type=str,
        default="AAPL",
        choices=["AAPL", "MSFT", "NVDA", "QQQ"],
        help="Target equity symbol to run the pipeline on (default: AAPL)",
    )
    args = parser.parse_args()
    run_pipeline(args.asset)
