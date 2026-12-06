# Machine Learning-Based Quantitative Trading System
### A Leak-Free, Regime-Aware, Friction-Modeled Framework for Applied Predictive Analysis

---

| Project Metadata | Details |
| :--- | :--- |
| **Course** | Applied Predictive Analysis |
| **Project Title** | Machine Learning-Based Quantitative Trading System |
| **Team Members & Workload** | **Aditya Singh** (70% — Lead Quant & ML Architect) \| **Anhum** (15% — Data Engineering & Docs) \| **Tanveer** (15% — EDA, Testing & Reporting) |
| **Repository** | [github.com/AdityaDs933/QUANT-TRADING](https://github.com/AdityaDs933/QUANT-TRADING) |
| **Technology Stack** | Python 3.14, NumPy, Pandas, SciPy, Scikit-Learn, Statsmodels, XGBoost, SHAP, Matplotlib, Seaborn, Pytest |

---

## Table of Contents
1. [Executive Summary & Abstract](#1-executive-summary--abstract)
2. [Problem Statement & Financial ML Pitfalls](#2-problem-statement--financial-ml-pitfalls)
3. [System Architecture & Modular Design](#3-system-architecture--modular-design)
4. [Dataset Architecture: Real-World & Synthetic](#4-dataset-architecture-real-world--synthetic)
5. [Preprocessing, Stationarity & Fractional Differentiation](#5-preprocessing-stationarity--fractional-differentiation)
6. [Exploratory Data Analysis (Stylized Empirical Facts)](#6-exploratory-data-analysis-stylized-empirical-facts)
7. [Quantitative Feature Engineering & Triple-Barrier Labeling](#7-quantitative-feature-engineering--triple-barrier-labeling)
8. [Leakage Prevention & Purged Walk-Forward Validation](#8-leakage-prevention--purged-walk-forward-validation)
9. [Predictive Modeling, Model Comparison & SHAP Interpretability](#9-predictive-modeling-model-comparison--shap-interpretability)
10. [Unsupervised Market Regime Detection (Causal Gaussian HMM)](#10-unsupervised-market-regime-detection-causal-gaussian-hmm)
11. [Trading Strategy, Dynamic Sizing & Realistic Backtesting](#11-trading-strategy-dynamic-sizing--realistic-backtesting)
12. [Multi-Asset Empirical Results & Risk Attribution](#12-multi-asset-empirical-results--risk-attribution)
13. [Synthetic Black-Swan Stress Testing](#13-synthetic-black-swan-stress-testing)
14. [Software Verification & Unit Test Suite](#14-software-verification--unit-test-suite)
15. [Limitations, Future Work & Conclusion](#15-limitations-future-work--conclusion)
16. [References](#16-references)

---

## 1. Executive Summary & Abstract

Financial markets present one of the most hostile environments for machine learning due to extreme non-stationarity, low signal-to-noise ratios, structural regime shifts, and heavy-tailed return distributions. Naive applications of ML to stock prices routinely fail out-of-sample because of lookahead bias, K-fold label leakage, and zero-friction backtesting illusions.

This project designs, implements, and validates an **institutional-grade, end-to-end Quantitative Trading System** in Python. Across a 7-year historical horizon (2018–2024) covering major US equities (`AAPL`, `MSFT`, `NVDA`) and ETF benchmarks (`SPY`, `QQQ`), alongside stochastic synthetic markets (`SYN_GBM`, `SYN_MERTON`), we demonstrate that:
1. **Fractional Differentiation ($d^* = 0.35$)** resolves the memory-vs-stationarity dilemma, passing the Augmented Dickey-Fuller unit root test ($p = 0.034$) while retaining **84.4% correlation** with historical price levels (versus only 4.0% under standard integer returns).
2. **Purged & Embargoed Walk-Forward Cross-Validation** (5 splits, 10-day purge+embargo gap) prevents label overlap leakage across **1,351 strictly Out-of-Sample (OOS)** predictions.
3. **Regularized XGBoost** outperforms linear baselines (`Logistic_L2`, `ElasticNet`) and bagged ensembles (`RandomForest`), achieving **0.5694 ROC-AUC** and **+0.0697 Rank IC** on `AAPL`, and **0.5591 ROC-AUC** and **+0.1182 Rank IC** on `MSFT`.
4. **Causal Gaussian Hidden Markov Model (HMM)** forward filtering ($\alpha_t = P(S_t \mid O_{1:t})$) combined with **Volatility-Targeted Sizing** and **15 bps transaction friction** reduces annualized volatility by **55.2%** (`13.75%` vs `30.72%`), cuts Maximum Drawdown by **39.4%** (`-19.05%` vs `-31.43%`), and halves extreme daily tail loss ($\text{CVaR}_{95}$: `-2.01%` vs `-4.33%`) on `AAPL`.

---

## 2. Problem Statement & Financial ML Pitfalls

Unlike computer vision or natural language processing, financial time series violate nearly every classical statistical assumption:

| Pitfall | Mechanism of Failure | Our System's Safeguard |
| :--- | :--- | :--- |
| **Non-Stationarity ($I(1)$)** | Raw stock prices drift across unseen ranges, breaking tree splits and linear weights. | Fractional Differentiation ($d^*=0.35$) + scale-invariant feature ratios. |
| **Lookahead Bias** | Using future prices in scalers, backward-filled holidays, or Viterbi HMM smoothing. | Causal `ffill`, in-fold `StandardScaler`, causal forward-only HMM $\alpha_t$, and $t+1$ execution lag. |
| **Overlapping Label Leakage** | Standard K-Fold CV shuffles time and leaks 5-day forward target windows across folds. | `PurgedWalkForwardCV` enforcing a strict 10-day `purge + embargo` gap. |
| **Zero-Friction Illusion** | High-turnover signals appear profitable when ignoring commissions and slippage. | Explicit **10 bps commission + 5 bps slippage = 15 bps** per turnover + probability deadband. |

---

## 3. System Architecture & Modular Design

The codebase follows a strict unidirectional data-flow architecture enforced by Abstract Base Classes (`BaseDataLoader`, `BaseQuantModel`, `BaseStrategy`) in `src/utils/base_interfaces.py`:

```text
┌─────────────────────────┐
│  1. Data Ingestion      │  RealMarketDataLoader (yfinance + Parquet) & StochasticProcessGenerator
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  2. Preprocessing       │  Business-day alignment, causal ffill, Z-score spike winsorization, ADF/KPSS
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  3. Feature Engine      │  31 Scale-Invariant Alpha Factors + Triple-Barrier Targets (horizon=5d)
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  4. Leakage Shield      │  PurgedWalkForwardCV (10d gap) + In-Fold FeatureSelector (VIF <= 10, Rank IC)
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  5. ML & Regimes        │  Logistic, ElasticNet, RandomForest, XGBoost + SHAP + Causal Gaussian HMM
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  6. Strategy & Sizing   │  Deadband Signal Generator + HMM Crisis Gating + Volatility Targeting / Kelly
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  7. Backtest & Risk     │  t+1 Lag, 15 bps Friction, Sharpe/Sortino/Calmar/VaR/CVaR + Stress Testing
└─────────────────────────┘
```

### Team Workload Distribution
* **Aditya Singh (70% — Lead Quant & ML Architect)**: Designed system architecture, stochastic GBM/Merton generators, stationarity & fractional differentiation engine, alpha factor & Triple-Barrier pipeline, `PurgedWalkForwardCV`, all ML models & SHAP, pure-NumPy causal HMM, strategy & position sizing, friction-aware backtester, risk attribution, stress tester, and `main.py`.
* **Anhum (15% — Data Engineering & Documentation)**: Built automated `yfinance` Parquet caching loader (`real_data_loader.py`), preprocessing & calendar alignment (`preprocess.py`), technical indicator library (`indicators.py`), styled EDA plotting utilities (`eda_plots.py`), environment diagnostics (`verify_env.py`), and technical documentation (`data_dictionary.md`, `architecture.md`).
* **Tanveer (15% — EDA, Testing & Reporting)**: Implemented data continuity & stylized facts inspector (`inspector.py`), batch EDA & feature scripts (`run_eda.py`, `build_features.py`), tear sheet visualizations (`tearsheet.py`), interactive Jupyter notebooks, `quant_glossary.md`, presentation deck, and the entire **33-test `pytest` suite**.

---

## 4. Dataset Architecture: Real-World & Synthetic

### 4.1 Real-World Market Data
* **Source**: Yahoo Finance (`yfinance`), cached locally in Apache Parquet format (`data/raw/`).
* **Horizon**: January 2, 2018 – December 30, 2024 (**1,760 raw trading bars** $\rightarrow$ **1,825 business-day aligned bars**).
* **Universe**:
  * **Target Equities**: Apple (`AAPL`), Microsoft (`MSFT`), Nvidia (`NVDA`).
  * **Macro Benchmarks**: S&P 500 ETF (`SPY`), Nasdaq 100 ETF (`QQQ`).
* **Corporate Action Integrity**: All return and indicator computations strictly use split- and dividend-adjusted `Adj Close`.

### 4.2 Synthetic Stochastic Datasets
Because history provides only one realized market path, we simulate two controlled stochastic processes (`1,513` bars each):
1. **Geometric Brownian Motion (`SYN_GBM`)**:
   $$dS_t = \mu S_t dt + \sigma S_t dW_t \implies S_t = S_0 \exp\left(\left(\mu - \frac{1}{2}\sigma^2\right)t + \sigma W_t\right)$$
   Serves as a Gaussian continuous baseline ($\mu=0.08, \sigma=0.20$).
2. **Merton Jump-Diffusion (`SYN_MERTON`)**:
   $$dS_t = (\mu - \lambda \bar{k}) S_t dt + \sigma S_t dW_t + (J - 1) S_t dN_t$$
   Adds a compound Poisson jump process ($\lambda_j=0.15, \mu_j=-0.06, \sigma_j=0.12$) to model sudden market crashes and leptokurtic fat tails.

![Normalized Price Trajectories](figures/normalized_prices.png)

---

## 5. Preprocessing, Stationarity & Fractional Differentiation

### 5.1 Dual Econometric Stationarity Audit (ADF + KPSS)
We verify stationarity using both the **Augmented Dickey-Fuller (ADF)** test ($H_0$: unit root / non-stationary) and the **KPSS** test ($H_0$: level stationary):

| Series | ADF Stat | ADF $p$-value | KPSS Stat | KPSS $p$-value | Econometric Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`AAPL` (Raw Price)** | $+0.1770$ | $0.9709$ | $6.2342$ | $0.0100$ | Non-Stationary / Unit Root ($I(1)$) |
| **`AAPL` (Log Returns)** | $-13.4185$ | $4.24 \times 10^{-25}$ | $0.0678$ | $0.1000$ | **Strictly Stationary ($I(0)$)** |
| **`SPY` (Raw Price)** | $+0.2775$ | $0.9763$ | $5.7717$ | $0.0100$ | Non-Stationary / Unit Root ($I(1)$) |
| **`SPY` (Log Returns)** | $-12.2596$ | $9.14 \times 10^{-23}$ | $0.0468$ | $0.1000$ | **Strictly Stationary ($I(0)$)** |
| **`SYN_MERTON` (Raw)** | $-1.7020$ | $0.4301$ | $3.3860$ | $0.0100$ | Non-Stationary / Unit Root ($I(1)$) |
| **`SYN_MERTON` (Returns)** | $-20.9388$ | $0.0000$ | $0.0958$ | $0.1000$ | **Strictly Stationary ($I(0)$)** |

### 5.2 Solving the Memory vs. Stationarity Dilemma
Standard integer differentiation ($d=1$) achieves stationarity but erases long-term price memory (correlation with raw price drops to **4.0%**). Using Marcos López de Prado's binomial lag expansion $(1 - B)^d = \sum_{k=0}^{\infty} \omega_k B^k$ with fixed-width weight truncation ($\tau = 10^{-4}$):
* **`AAPL`**: Optimal **$d^* = 0.35$** achieves ADF stationarity ($p = 0.0340$) while retaining **84.4% price memory**.
* **`SPY`**: Optimal **$d^* = 0.40$** achieves ADF stationarity ($p = 0.0232$) while retaining **82.3% price memory**.

---

## 6. Exploratory Data Analysis (Stylized Empirical Facts)

Formal statistical testing across all five real assets (`N = 1,824` daily log returns) reveals four critical market properties:

| Asset | Ann. Return | Ann. Vol | Skewness | Kurtosis | Jarque-Bera $p$-val | ARCH LM Stat ($p$-val) | Max Drawdown (Duration) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AAPL`** | 28.61% | 29.99% | -0.2205 | **8.54** | $< 10^{-50}$ | 309.4 ($1.6 \times 10^{-60}$) | -38.52% (368d) |
| **`MSFT`** | 26.10% | 28.38% | -0.2615 | **10.52** | $< 10^{-80}$ | 530.6 ($1.3 \times 10^{-107}$) | -37.15% (408d) |
| **`NVDA`** | 56.90% | 50.15% | -0.2494 | **6.76** | $< 10^{-30}$ | 136.2 ($2.5 \times 10^{-24}$) | -66.34% (387d) |
| **`SPY`** | 13.27% | 19.18% | -0.8104 | **16.09** | $< 10^{-100}$ | 695.3 ($6.4 \times 10^{-143}$) | — |
| **`QQQ`** | 18.49% | 23.76% | -0.5436 | **9.31** | $< 10^{-60}$ | 490.3 ($5.1 \times 10^{-99}$) | — |

1. **Extreme Leptokurtosis**: Every asset rejects normality ($K \in [6.76, 16.09] \gg 3.0$).
2. **Negative Skewness**: Left-tail crashes are steeper than right-tail rallies.
3. **ARCH Volatility Clustering**: Engle's LM test overwhelmingly confirms conditional heteroskedasticity ($p < 10^{-24}$), validating our use of rolling volatility features and HMM regimes.
4. **High Cross-Asset Correlation**: Average pairwise correlation across the universe is **0.776**, limiting passive diversification during market-wide selloffs.

| Return Distributions (Fat Tails) | Volatility Clustering (`AAPL`) |
| :---: | :---: |
| ![Return Distributions](figures/return_distributions.png) | ![AAPL Volatility Clustering](figures/aapl_vol_clustering.png) |

| Cross-Asset Correlation Heatmap | Underwater Drawdowns |
| :---: | :---: |
| ![Correlation Heatmap](figures/correlation_heatmap.png) | ![Underwater Drawdown](figures/underwater_drawdown.png) |

---

## 7. Quantitative Feature Engineering & Triple-Barrier Labeling

We engineered **31 scale-invariant alpha factors** for real equities (28 for synthetic assets) and **3 target labels** across **1,621 valid aligned rows** (`34` total attributes in `data/processed/*_features.parquet`):

* **Returns & Autoregressive Lags (7)**: `ret_1d`, `ret_5d`, `ret_10d`, `ret_21d`, `ret_63d`, `ret_lag1`, `ret_lag2`.
* **Normalized Trend & Momentum (6)**: `price_ema20_ratio`, `price_ema50_ratio`, `price_ema200_ratio`, `ema10_ema50_spread`, `macd_norm`, `macd_hist_norm`.
* **Mean Reversion & Oscillators (4)**: `rsi_14` (Wilder's smoothing), `bb_pct_b`, `bb_width`, `price_zscore_20`.
* **Range-Based Volatility Estimators (6)**: `vol_10d`, `vol_21d`, `vol_ratio_10_63`, `parkinson_vol_21d`, `garman_klass_vol_21d`, `atr_norm_14`.
* **Volume & Order-Flow Proxies (4)**: `volume_zscore_20`, `obv_zscore_20`, `vwap_20_dev`, `cmf_20`.
* **Memory-Preserving Feature (1)**: `frac_diff_d35` ($d = 0.35$).
* **Cross-Asset Relative Alpha vs. `SPY` (3)**: `excess_ret_5d`, `excess_ret_21d`, `rolling_beta_63`.

### Triple-Barrier Method (`target_tb_5d`)
Rather than relying solely on naive fixed-horizon signs, `TargetEngineer` also computes path-dependent Triple-Barrier labels:
* Upper Profit-Take Barrier: $P_t (1 + 1.5 \sigma_t \sqrt{h}) \rightarrow +1$
* Lower Stop-Loss Barrier: $P_t (1 - 1.5 \sigma_t \sqrt{h}) \rightarrow -1$
* Vertical Time Barrier ($h=5$ days): Timeout $\rightarrow 0$

---

## 8. Leakage Prevention & Purged Walk-Forward Validation

To guarantee zero temporal leakage:
1. **Zero-Lookahead Perturbation Test**: `tests/test_features.py` multiplies all future prices and volumes after $t_0=250$ by $5\times$–$10\times$ and asserts bit-for-bit equality for all features at $t \le 250$.
2. **`PurgedWalkForwardCV`**: Splits data into 5 chronological expanding folds with a **10-day gap** (`purge_window=5` + `embargo_window=5`) between every training end and test start.
3. **In-Fold `FeatureSelector`**: Computes Spearman Rank IC, iteratively prunes multicollinear features with $\text{VIF} > 10.0$ via $\text{diag}(R^{-1})$, caps to the top 18 features, and fits `StandardScaler` **strictly on each training fold**.

---

## 9. Predictive Modeling, Model Comparison & SHAP Interpretability

Four distinct model families were evaluated across **1,351 strictly Out-of-Sample (OOS)** observations on `AAPL`:

| Model | OOS Accuracy | F1 Score | OOS ROC-AUC | OOS Log-Loss | OOS Rank IC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Logistic_L2`** (`C=0.1`) | 0.5211 | 0.5752 | 0.4914 | 0.7754 | -0.0528 |
| **`ElasticNet`** (`alpha=0.05`) | 0.5278 | 0.6585 | 0.4849 | 0.8580 | -0.0755 |
| **`RandomForest`** (`max_depth=5`) | 0.5174 | 0.5642 | 0.5021 | 0.7117 | -0.0444 |
| **`XGBoost`** (`max_depth=3, lr=0.03`) | **0.5248** | 0.5479 | **0.5694** | **0.6837** | **+0.0697** |

Linear baselines and bagged trees fail to generalize across non-linear market regimes ($\text{ROC-AUC} \approx 0.48\text{--}0.50$), whereas **regularized XGBoost** with temporal early stopping achieves **0.5694 ROC-AUC**, lowest Log-Loss (**0.6837**), and a strong positive **+0.0697 Rank IC**.

### SHAP Global Alpha Attribution
Using `shap.TreeExplainer` on the final XGBoost model, the top 5 alpha drivers on `AAPL` are:
1. `vol_21d` (**0.1579**) — 21-day realized volatility
2. `price_zscore_20` (**0.0709**) — Short-term mean-reversion Z-score
3. `excess_ret_21d` (**0.0627**) — Relative strength vs. `SPY`
4. `ret_10d` (**0.0624**) — 10-day momentum
5. `obv_zscore_20` (**0.0589**) — Volume order-flow pressure

| Model Comparison (Purged Walk-Forward CV) | SHAP Global Feature Importance |
| :---: | :---: |
| ![Model Comparison](figures/tearsheet_model_comparison.png) | ![SHAP Importance](figures/shap_importance.png) |

---

## 10. Unsupervised Market Regime Detection (Causal Gaussian HMM)

We implemented a custom pure-NumPy/SciPy **3-State Multivariate Gaussian Hidden Markov Model** trained via Baum-Welch Expectation-Maximization on volatility and trend features (`vol_21d`, `parkinson_vol_21d`, `ret_21d`, `bb_width`).
* **Causal Forward-Only Filtering**: Rather than using backward smoothing (which leaks future volatility into past regime labels), inference uses strictly the scaled Forward pass $\alpha_t = P(S_t \mid O_{1:t})$.
* **Automatic Volatility Ordering**: Latent states are sorted by ascending volatility mean:
  * **Regime 0 (Calm / Bull)**: 966 days on `AAPL`
  * **Regime 1 (Normal / Transitional)**: 587 days on `AAPL`
  * **Regime 2 (High-Vol Crisis)**: 68 days on `AAPL` (accurately isolating the 2020 COVID shock and 2022 bear market spikes)

![Causal Gaussian HMM Regimes](figures/tearsheet_hmm_regimes.png)

---

## 11. Trading Strategy, Dynamic Sizing & Realistic Backtesting

* **Deadband Signal Generation (`MLSignalGenerator`)**: Enters Long (`+1.0`) only when XGBoost `prob_up >= 0.51`, avoiding excessive turnover on uncertain predictions.
* **Regime Gating**: Automatically scales capital allocation down to **35%** (`crisis_scale = 0.35`) whenever the causal HMM detects `Regime 2 (Crisis)`.
* **Volatility Targeting (`PositionSizer`)**: Scales position weights dynamically as $w_t = \min\left(1.0, \frac{0.22}{\sigma_{21, t}}\right)$ to stabilize portfolio risk across turbulent periods.
* **Friction-Aware Execution (`VectorizedBacktester`)**:
  * Strict **$t+1$ execution lag** (`executed_weights = target_weights.shift(1)`).
  * Explicit **10 bps brokerage commission + 5 bps linear slippage = 15 bps** deducted per unit turnover $|w_t - w_{t-1}|$.

---

## 12. Multi-Asset Empirical Results & Risk Attribution

We evaluated the complete pipeline independently across three major US tech equities (`AAPL`, `MSFT`, `NVDA`):

| Asset | XGBoost ROC-AUC | XGBoost Rank IC | Strategy Cum. Return | Strategy CAGR | Strategy Ann. Vol (vs. B&H) | Strategy Max DD (vs. B&H) | Strategy 95% CVaR (vs. B&H) | Profit Factor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AAPL`** | **0.5694** | **+0.0697** | +109.06% | 14.75% | **13.75%** *(30.72%)* | **-19.05%** *(-31.43%)* | **-2.01%** *(-4.33%)* | **1.3241** |
| **`MSFT`** | **0.5591** | **+0.1182** | +84.09% | 12.06% | **13.58%** *(29.48%)* | **-21.14%** *(-37.15%)* | **-2.10%** *(-4.19%)* | **1.2711** |
| **`NVDA`** | **0.5216** | **+0.0342** | +28.23% | 4.75% | **11.87%** *(51.61%)* | **-16.74%** *(-66.34%)* | **-1.78%** *(-6.79%)* | 1.1935 |

### Key Analytical Finding
Across all three equities, the ML + HMM + Volatility-Targeting pipeline consistently **cut annualized volatility by 54%–77%**, **reduced Maximum Drawdown by 39%–75%**, and **halved extreme daily tail risk ($\text{CVaR}_{95}$)**. On `AAPL` (`1.3241` vs `1.2120`) and `MSFT` (`1.2711` vs `1.1813`), the strategy also achieved a higher **Profit Factor** than passive Buy & Hold despite paying 15 bps transaction friction on every rebalance.

| `AAPL` Equity, Drawdown & Exposure Tear Sheet | Monthly Net Returns Heatmap |
| :---: | :---: |
| ![Equity and Drawdown Tear Sheet](figures/tearsheet_equity_and_drawdown.png) | ![Monthly Returns Heatmap](figures/tearsheet_monthly_heatmap.png) |

---

## 13. Synthetic Black-Swan Stress Testing

To evaluate out-of-distribution resilience, we froze the `AAPL`-trained XGBoost model, `FeatureSelector`, and HMM regime detector and ran inference on unseen synthetic paths:

| Synthetic Scenario | Strategy CAGR | Benchmark CAGR | Strategy Max DD | Benchmark Max DD | Strategy 95% CVaR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SYN_MERTON`** *(Jump-Diffusion Crash)* | **-4.61%** | -6.27% | **-40.78%** | -44.29% | -2.10% |
| **`SYN_GBM`** *(Continuous Walk)* | -2.00% | +0.30% | -40.16% | -34.55% | -2.31% |

In the discontinuous `SYN_MERTON` crash scenario, the strategy preserved more capital than the crashing benchmark (`-4.61%` vs `-6.27%` CAGR; `-40.78%` vs `-44.29%` MDD), while honestly demonstrating that a long-only equity allocation still experiences drawdowns during prolonged synthetic bear markets without short-selling or derivatives hedging.

---

## 14. Software Verification & Unit Test Suite

Reliability is enforced by **33 automated `pytest` unit tests** across 6 test modules (`pytest -v`: **33 passed in 5.96s**):
* `tests/test_finance_math.py` (9 tests): Return identities, compounding, portfolio weight constraints, annualization, spreads.
* `tests/test_data_loaders.py` (4 tests): GBM theoretical convergence, Merton excess kurtosis, OHLCV schema physics, continuity audits.
* `tests/test_preprocessing_and_stationarity.py` (5 tests): White noise vs. random walk ADF/KPSS diagnosis, fractional diff binomial weights, memory retention, calendar imputation.
* `tests/test_eda_engine.py` (6 tests): Gaussian vs. GARCH ARCH-LM detection, drawdown math, correlation symmetry.
* `tests/test_features.py` (4 tests): **Zero-lookahead perturbation test**, RSI/CMF bounds, Parkinson/Garman-Klass positivity, Triple-Barrier triggers.
* `tests/test_models_and_backtest.py` (5 tests): `PurgedWalkForwardCV` 10-day gap enforcement, VIF pruning, all 4 ML model contracts, HMM state ordering, $t+1$ execution lag & friction accounting.

---

## 15. Limitations, Future Work & Conclusion

### Limitations
1. **Daily Bar Resolution**: Daily OHLCV cannot capture intraday bid-ask bounce or order-book liquidity imbalance.
2. **Long-Only Constraint**: The production backtest (`allow_short=False`) sits in cash during bear markets rather than profiting from downward trends.
3. **Universe Concentration**: Mega-cap US tech equities share a high average correlation (`0.776`), limiting cross-sectional diversification.

### Future Work
1. **Multi-Asset Cross-Sectional Portfolio**: Expand to uncorrelated asset classes (Treasuries `TLT`, Gold `GLD`, Commodities, FX) with regime-conditioned long-short allocation.
2. **Hyperparameter Stability & Meta-Labeling**: Add secondary meta-labeling models (López de Prado, AFML Ch. 3) to predict *trade sizing* conditioned on primary signal confidence.
3. **Event-Driven Order Execution**: Upgrade from vectorized daily close-to-close simulation to intraday limit-order book simulation.

### Conclusion
We successfully delivered a modular, reproducible, leak-free **Machine Learning Quantitative Trading System** from first principles. By combining econometric stationarity (Fractional Differentiation), strict temporal validation (`PurgedWalkForwardCV`), interpretable gradient boosting (`XGBoost` + `SHAP`), causal regime detection (`GaussianHMMRegime`), and realistic microstructure friction, the system demonstrates how machine learning can systematically control tail risk and improve risk-adjusted trading efficiency in real financial markets.

---

## 16. References
1. López de Prado, M. (2018). *Advances in Financial Machine Learning*. John Wiley & Sons. (Fractional Differentiation, Triple-Barrier Method, Purged & Embargoed CV).
2. Merton, R. C. (1976). Option pricing when underlying stock returns are discontinuous. *Journal of Financial Economics*, 3(1–2), 125–144.
3. Parkinson, M. (1980). The extreme value method for estimating the variance of the rate of return. *The Journal of Business*, 53(1), 61–65.
4. Garman, M. B., & Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *The Journal of Business*, 53(1), 67–78.
5. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions (SHAP). *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
6. Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987–1007.
