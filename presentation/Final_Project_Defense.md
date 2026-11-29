# Quantitative Trading Using Machine Learning
## Academic Defense & Technical Presentation Deck (16 Slides)

---

### Slide 1: Title & Team
* **Title**: Machine Learning-Based Quantitative Trading System
* **Course**: Applied Predictive Analysis
* **Team**:
  * **Aditya Singh (70% Lead)**: Quantitative Architecture, ML Models, Purged CV, Backtester & Risk Engine
  * **Anhum (15%)**: Data Ingestion, Preprocessing, Technical Indicators & Documentation
  * **Tanveer (15%)**: Statistical EDA, Unit Testing, Model Evaluation & Tear Sheets

---

### Slide 2: Problem Statement & Why Retail ML Fails in Finance
* **Low Signal-to-Noise Ratio**: Financial returns are dominated by stochastic noise.
* **Non-Stationarity ($I(1)$)**: Raw prices violate i.i.d. assumptions.
* **Fatal Pitfalls Avoided**:
  1. Lookahead bias (using future prices in scalers or indicators)
  2. Overlapping label leakage in K-Fold CV
  3. Zero-friction backtesting illusions

---

### Slide 3: System Architecture
* Modular 7-stage unidirectional pipeline:
  `Ingestion -> Preprocessing & Stationarity -> Alpha Factors -> Purged CV & Selection -> ML & HMM Regimes -> Signal & Kelly/Vol Sizing -> Friction-Aware Backtest & Risk`

---

### Slide 4: Dual Dataset Philosophy (Real + Synthetic)
* **Real-World (`yfinance` + Parquet Cache)**: `AAPL`, `MSFT`, `NVDA`, `SPY`, `QQQ` (2018–2024).
* **Synthetic Stochastic Generators**:
  * **Geometric Brownian Motion (GBM)**: Gaussian baseline ($K \approx 3.0$).
  * **Merton Jump-Diffusion**: Compound Poisson jumps modeling black-swan crashes ($K > 6.5$).

---

### Slide 5: Stationarity & Fractional Differentiation
* **Dual ADF + KPSS Audit**: Raw prices are $I(1)$ ($p > 0.97$); Log returns are $I(0)$ ($p < 10^{-20}$).
* **Memory vs. Stationarity Dilemma**: Standard returns ($d=1$) retain only $4\%$ correlation with price memory.
* **Fractional Differentiation ($d^* = 0.35$)**: Achieves stationarity ($p = 0.034$) while retaining **$84.4\%$ price memory**.

---

### Slide 6: Exploratory Data Analysis (Stylized Facts)
* **Leptokurtosis**: All 5 assets reject normality (Kurtosis $6.76$ to $16.09$, Jarque-Bera $p < 10^{-30}$).
* **ARCH Volatility Clustering**: Engle LM test rejects homoskedasticity ($p < 10^{-24}$), proving volatility is predictable.
* **Correlation**: Average pairwise correlation $= 0.776$ (high systematic risk).

---

### Slide 7: Quantitative Feature Engineering (31 Alpha Factors)
* Scale-invariant normalization (ratios to EMA, MACD/Close, Volume Z-score).
* Range-based volatility: **Parkinson** (5× more efficient) and **Garman-Klass** estimators.
* **Triple-Barrier Method**: Path-dependent profit-take, stop-loss, and vertical time barriers.

---

### Slide 8: Leakage Prevention & Feature Selection
* **Purged & Embargoed Walk-Forward CV**: Enforces a 10-day gap (`purge=5 + embargo=5`) between training and test folds.
* **VIF Pruning & Rank IC**: Removes collinear features inside each training fold before fitting `StandardScaler`.

---

### Slide 9: Out-of-Sample Model Progression
* **Baselines (Day 7)**: L2 Logistic Regression & ElasticNet.
* **Non-Linear Ensembles (Day 8)**: Regularized Random Forest (`max_depth=5`, `min_samples_leaf=25`).
* **Gradient Boosting (Day 9)**: XGBoost with L1/L2 regularization & temporal early stopping.

---

### Slide 10: Model Interpretability via SHAP
* Game-theoretic Shapley values unpack XGBoost predictions.
* Top alpha drivers: Volatility ratios, Garman-Klass range volatility, Fractional Differentiation ($d=0.35$), and cross-asset relative momentum vs. `SPY`.

---

### Slide 11: Unsupervised Market Regime Detection (HMM)
* Custom pure-NumPy **Gaussian Hidden Markov Model (Baum-Welch EM)**.
* Uses **causal forward filtering** ($\alpha_t = P(S_t \mid O_{1:t})$) — zero future smoothing leakage!
* States automatically sorted by volatility: Calm (0), Normal (1), High-Vol Crisis (2).

---

### Slide 12: Trading Strategy & Dynamic Position Sizing
* Deadband probability threshold (`prob_up >= 0.51`) avoids churning on uncertain days.
* Regime Gating: Scales down allocation to $35\%$ during High-Vol Crisis regimes.
* Volatility Targeting: $w_t = \min(1.0, \frac{\sigma_{\text{target}}}{\sigma_t})$ stabilizes portfolio risk.

---

### Slide 13: Realistic Friction-Aware Backtesting
* Execution lag: Signals at $t$ execute at $t+1$.
* Explicit microstructure costs: **10 bps commission + 5 bps slippage = 15 bps per turnover**.

---

### Slide 14: Risk Attribution & Synthetic Stress Testing
* Evaluates Sharpe, Sortino, Calmar, Omega, Max Drawdown, Historical/Parametric VaR (95%/99%), and CVaR.
* Stress-tests frozen models against synthetic Merton Jump-Diffusion crashes.

---

### Slide 15: Limitations & Future Work
* Daily bar resolution (cannot capture intraday order-book imbalance).
* High correlation among US mega-cap tech equities; future extension to multi-asset futures/FX/commodities.
* Reinforcement Learning (PPO) for joint execution & sizing optimization.

---

### Slide 16: Top 5 Technical Defense Questions & Answers
1. **Why Purged Walk-Forward CV instead of K-Fold?** -> K-Fold shuffles future regimes into training and leaks 5-day overlapping forward labels.
2. **Why Fractional Differentiation?** -> Preserves $84.4\%$ long-term price memory while passing ADF stationarity.
3. **How do you prevent lookahead bias in HMM?** -> We train parameters on the initial window and use causal Forward-only filtering ($\alpha_t$) rather than Viterbi/Backward smoothing.
4. **Why use Parkinson volatility?** -> Incorporates intraday High-Low range, making it up to 5× more efficient than Close-to-Close volatility.
5. **What happens if transaction costs double?** -> Deadband filtering and volatility targeting limit turnover, preserving net risk-adjusted returns.
