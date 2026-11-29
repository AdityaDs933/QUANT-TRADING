"""
Quantitative Risk Management & Performance Attribution Engine (Day 13)
Authored by: Aditya (70% Component)

Computes institutional-grade risk and return attribution metrics:
- Cumulative Return & CAGR
- Annualized Volatility
- Sharpe Ratio, Sortino Ratio, Calmar Ratio, Omega Ratio
- Maximum Drawdown & Max Underwater Duration
- Historical & Parametric Value at Risk (VaR 95%, 99%)
- Conditional VaR / Expected Shortfall (CVaR 95%)
- Trade Win Rate, Profit Factor & Total Turnover
"""

from typing import Dict
import numpy as np
import pandas as pd
from scipy import stats

from src.utils.eda_engine import DrawdownAnalyzer


class RiskMetricsEngine:
    """
    Computes complete performance and tail-risk metrics from a daily return series.
    """

    @staticmethod
    def compute_all_metrics(
        returns: pd.Series,
        risk_free_rate: float = 0.04,
        periods_per_year: int = 252,
        turnover: pd.Series | None = None,
    ) -> Dict[str, float]:
        clean = returns.dropna()
        n = len(clean)
        if n < 2:
            raise ValueError("Need at least 2 return observations for risk metrics.")

        # 1. Cumulative Return & CAGR
        wealth = (1.0 + clean).cumprod()
        cum_return = float(wealth.iloc[-1] - 1.0)
        years = n / periods_per_year
        cagr = float((wealth.iloc[-1] ** (1.0 / years)) - 1.0) if years > 0 else 0.0

        # 2. Volatility & Downside Deviation
        ann_vol = float(clean.std() * np.sqrt(periods_per_year))
        rf_daily = risk_free_rate / periods_per_year
        excess = clean - rf_daily

        downside = np.minimum(excess.values, 0.0)
        downside_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(periods_per_year))

        # 3. Risk-Adjusted Ratios
        ann_excess_mean = float(excess.mean() * periods_per_year)
        sharpe = ann_excess_mean / ann_vol if ann_vol > 1e-8 else 0.0
        sortino = ann_excess_mean / downside_dev if downside_dev > 1e-8 else 0.0

        # 4. Drawdown Metrics
        mdd = DrawdownAnalyzer.max_drawdown(wealth)
        mdd_dur = DrawdownAnalyzer.max_drawdown_duration(wealth)
        calmar = cagr / abs(mdd) if abs(mdd) > 1e-8 else 0.0

        # 5. Omega Ratio (gains above threshold vs losses below threshold)
        gains = np.maximum(excess.values, 0.0).sum()
        losses = np.abs(np.minimum(excess.values, 0.0)).sum()
        omega = float(gains / losses) if losses > 1e-8 else 0.0

        # 6. Tail Risk: VaR & CVaR (Expected Shortfall)
        var_95_hist = float(np.percentile(clean, 5))
        var_99_hist = float(np.percentile(clean, 1))
        tail_95 = clean[clean <= var_95_hist]
        cvar_95 = float(tail_95.mean()) if len(tail_95) > 0 else var_95_hist

        mu_d, sigma_d = float(clean.mean()), float(clean.std())
        var_95_param = float(mu_d + stats.norm.ppf(0.05) * sigma_d)

        # 7. Trading Activity & Profit Factor (on active non-zero return days)
        active = clean[clean != 0.0]
        win_rate = float((active > 0).mean()) if len(active) > 0 else 0.0
        gross_wins = float(active[active > 0].sum())
        gross_losses = float(np.abs(active[active < 0].sum()))
        profit_factor = gross_wins / gross_losses if gross_losses > 1e-8 else 0.0

        avg_daily_turnover = float(turnover.mean()) if turnover is not None else 0.0

        return {
            "cumulative_return": cum_return,
            "cagr": cagr,
            "annualized_vol": ann_vol,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "omega_ratio": omega,
            "max_drawdown": mdd,
            "max_drawdown_duration_days": float(mdd_dur),
            "var_95_hist": var_95_hist,
            "var_99_hist": var_99_hist,
            "var_95_param": var_95_param,
            "cvar_95": cvar_95,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "avg_daily_turnover": avg_daily_turnover,
        }
