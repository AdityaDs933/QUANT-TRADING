"""
Institutional Performance Tear Sheet Visualizer (Day 14)
Authored by: Tanveer (15%) & Anhum (15%)

Generates publication-grade charts in reports/figures/:
1. Equity Curve vs Buy & Hold + Underwater Drawdown + Exposure Weights
2. Out-of-Sample ML Model Comparison (ROC-AUC, Accuracy, Rank IC)
3. HMM Market Regime Overlay on Asset Price
4. Monthly Returns Calendar Heatmap
"""

from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from src.utils.eda_engine import DrawdownAnalyzer

FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_tearsheet_equity(
    bt_df: pd.DataFrame,
    asset_name: str = "AAPL",
    save_path: str = "tearsheet_equity_and_drawdown.png",
) -> None:
    """Three-panel tear sheet: Equity Curve, Underwater Drawdown, Position Weight."""
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2, 1.0]})

    # 1. Equity Curve
    axes[0].plot(bt_df.index, bt_df["strategy_equity"], label="ML Regime-Aware Strategy (Net)", color="#1f77b4", lw=2.0)
    axes[0].plot(bt_df.index, bt_df["benchmark_equity"], label=f"Buy & Hold ({asset_name})", color="gray", ls="--", lw=1.5)
    axes[0].set_title(f"{asset_name} Out-of-Sample Backtest Tear Sheet (Net of 15 bps Friction & t+1 Lag)", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Portfolio Equity ($)")
    axes[0].legend(loc="upper left", frameon=True)
    axes[0].grid(True, alpha=0.3)

    # 2. Underwater Drawdown
    strat_dd = DrawdownAnalyzer.compute_drawdown_series(bt_df["strategy_equity"]) * 100.0
    bench_dd = DrawdownAnalyzer.compute_drawdown_series(bt_df["benchmark_equity"]) * 100.0
    axes[1].fill_between(strat_dd.index, strat_dd.values, 0, color="#1f77b4", alpha=0.35, label="ML Strategy DD")
    axes[1].plot(bench_dd.index, bench_dd.values, color="#d62728", lw=1.0, alpha=0.7, label=f"{asset_name} Buy & Hold DD")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].legend(loc="lower left", frameon=True)
    axes[1].grid(True, alpha=0.3)

    # 3. Executed Position Weights
    axes[2].fill_between(bt_df.index, bt_df["position_weight"], 0, color="#2ca02c", alpha=0.45, label="Executed Capital Weight")
    axes[2].set_ylabel("Allocation Weight")
    axes[2].set_xlabel("Date")
    axes[2].set_ylim(-0.05, 1.15)
    axes[2].legend(loc="upper left", frameon=True)
    axes[2].grid(True, alpha=0.3)
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.tight_layout()
    fig.savefig(FIG_DIR / save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: str = "tearsheet_model_comparison.png",
) -> None:
    """Bar chart comparing Out-of-Sample Accuracy, ROC-AUC, and Rank IC across models."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    metrics = [("accuracy", "OOS Accuracy"), ("roc_auc", "OOS ROC-AUC"), ("rank_ic", "OOS Rank IC")]
    colors = ["#7f7f7f", "#ff7f0e", "#2ca02c", "#1f77b4"]

    for ax, (col, title) in zip(axes, metrics):
        vals = comparison_df[col]
        bars = ax.bar(comparison_df.index, vals.values, color=colors[: len(vals)], alpha=0.85)
        ax.set_title(title, fontweight="bold")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, axis="y", alpha=0.3)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    plt.suptitle("Purged Walk-Forward Cross-Validation — Model Comparison", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(FIG_DIR / save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_hmm_regimes(
    prices: pd.Series,
    regimes: pd.Series,
    asset_name: str = "AAPL",
    save_path: str = "tearsheet_hmm_regimes.png",
) -> None:
    """Plots asset price overlaid with causal HMM regime state colors."""
    aligned = pd.DataFrame({"price": prices, "regime": regimes}).dropna()
    fig, ax = plt.subplots(figsize=(13, 5))

    regime_styles = {
        0: ("#2ca02c", "Regime 0: Low-Vol Calm / Bull"),
        1: ("#ff7f0e", "Regime 1: Transitional / Choppy"),
        2: ("#d62728", "Regime 2: High-Vol Crisis"),
    }

    ax.plot(aligned.index, aligned["price"], color="black", lw=1.0, alpha=0.6)
    for r_id, (color, label) in regime_styles.items():
        mask = aligned["regime"] == r_id
        if mask.any():
            ax.scatter(aligned.index[mask], aligned["price"][mask], color=color, s=12, label=label, alpha=0.85)

    ax.set_title(f"{asset_name}: Causal Gaussian HMM Market Regime Detection", fontsize=13, fontweight="bold")
    ax.set_ylabel("Adjusted Close ($)")
    ax.set_xlabel("Date")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(FIG_DIR / save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_monthly_returns_heatmap(
    daily_returns: pd.Series,
    asset_name: str = "ML Strategy",
    save_path: str = "tearsheet_monthly_heatmap.png",
) -> None:
    """Renders Year x Month compound return heatmap."""
    monthly = (1.0 + daily_returns).resample("ME").prod() - 1.0
    df_m = pd.DataFrame({"Year": monthly.index.year, "Month": monthly.index.month, "Return": monthly.values * 100.0})
    pivot = df_m.pivot(index="Year", columns="Month", values="Return")
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot.columns = [month_names[m - 1] for m in pivot.columns]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", center=0.0, linewidths=0.5, ax=ax)
    ax.set_title(f"{asset_name} — Monthly Net Returns (%)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIG_DIR / save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
