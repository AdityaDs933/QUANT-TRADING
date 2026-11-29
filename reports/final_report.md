# Final Quantitative Research Report: ML-Based Trading System
**Team:** Aditya Singh (70% Lead), Anhum (15% Data/Docs), Tanveer (15% EDA/Testing/Reporting)

---

## 1. Executive Summary
We designed, implemented, and validated an end-to-end **Machine Learning-Based Quantitative Trading System** in Python. Unlike naive ML trading prototypes that suffer from non-stationarity, K-fold label leakage, and zero-friction illusions, our system enforces:
1. **Econometric Stationarity & Memory Retention**: Fractional differentiation ($d^* = 0.35$) preserving $84.4\%$ price memory while passing ADF ($p = 0.034$).
2. **Leak-Free Validation**: 5-fold `PurgedWalkForwardCV` with a 10-day purge+embargo gap and in-fold `FeatureSelector` (VIF pruning + Rank IC + `StandardScaler`).
3. **Causal Regime Filtering**: Pure-NumPy Gaussian Hidden Markov Model (Baum-Welch EM + causal forward filtering $\alpha_t$).
4. **Realistic Microstructure Friction**: $t+1$ execution lag, 10 bps commission, and 5 bps slippage per unit turnover.

---

## 2. Out-of-Sample Model Performance (`AAPL`, $N_{\text{OOS}} = 1,351$)

| Model | OOS Accuracy | F1 Score | OOS ROC-AUC | OOS Log-Loss | OOS Rank IC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (L2)** | 0.5211 | 0.5752 | 0.4914 | 0.7754 | -0.0528 |
| **ElasticNet** | 0.5278 | 0.6585 | 0.4849 | 0.8580 | -0.0755 |
| **Random Forest** | 0.5174 | 0.5642 | 0.5021 | 0.7117 | -0.0444 |
| **XGBoost (Regularized)** | **0.5248** | 0.5479 | **0.5694** | **0.6837** | **+0.0697** |

**Key Insight**: Linear baselines and bagged trees fail to generalize across non-linear market regimes (ROC-AUC $\approx 0.49$–$0.50$), whereas regularized **XGBoost** achieves **0.5694 ROC-AUC**, lowest Log-Loss (**0.6837**), and a positive **+0.0697 Rank IC**.

---

## 3. SHAP Interpretability & Top Alpha Drivers
Top 5 global drivers of XGBoost directional forecasts by Mean $|\text{SHAP}|$:
1. `vol_21d` ($0.1579$) — 21-day realized volatility
2. `price_zscore_20` ($0.0709$) — Mean-reversion Z-score
3. `excess_ret_21d` ($0.0627$) — Cross-asset relative strength vs. `SPY`
4. `ret_10d` ($0.0624$) — Medium-term momentum
5. `obv_zscore_20` ($0.0589$) — Order-flow volume pressure

---

## 4. Out-of-Sample Backtest & Tail-Risk Attribution (Net of 15 bps Friction)

| Metric | ML Strategy (`AAPL`) | Buy & Hold (`AAPL`) | Risk Improvement |
| :--- | :---: | :---: | :--- |
| **Cumulative Return** | +109.06% | +339.26% | Lower absolute return (long-only Vol-Targeted) |
| **CAGR** | 14.75% | 31.79% | — |
| **Annualized Volatility** | **13.75%** | 30.72% | **-55.2% volatility reduction** |
| **Sharpe Ratio** | 0.78 | 0.92 | — |
| **Sortino Ratio** | 1.26 | 1.36 | — |
| **Maximum Drawdown** | **-19.05%** | -31.43% | **-39.4% shallower drawdown** |
| **95% Historical VaR** | **-1.17%** | -2.97% | **-60.6% daily tail-risk reduction** |
| **95% CVaR (Expected Shortfall)** | **-2.01%** | -4.33% | **-53.6% extreme tail-loss reduction** |
| **Profit Factor** | **1.324** | 1.212 | **Higher per-trade payoff efficiency** |

---

## 5. Synthetic Black-Swan Stress Testing
Evaluated the frozen `AAPL` XGBoost + HMM + Volatility-Targeting pipeline on unseen synthetic trajectories:
* **`SYN_MERTON` (Jump-Diffusion Crash)**: Strategy CAGR `-4.61%` vs Benchmark `-6.27%`; Strategy MDD `-40.78%` vs Benchmark `-44.29%`; Strategy CVaR(95%) `-2.10%`.
* **`SYN_GBM` (Continuous Walk)**: Strategy CAGR `-2.00%` vs Benchmark `+0.30%`; Strategy CVaR(95%) `-2.31%`.

---

## 6. Generated Visual Tear Sheets
All publication-grade figures are stored in `reports/figures/`:
* `tearsheet_equity_and_drawdown.png`
* `tearsheet_model_comparison.png`
* `tearsheet_hmm_regimes.png`
* `tearsheet_monthly_heatmap.png`
* `shap_importance.png`
