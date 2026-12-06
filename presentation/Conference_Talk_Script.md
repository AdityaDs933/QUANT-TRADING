# Software Engineering Conference Talk Script (10 Minutes)
**Event Mode:** Technical Engineering & Quantitative ML Conference (e.g., PyCon / QuantCon / IEEE)  
**Speaker:** Aditya Singh (Lead Quant & ML Software Engineer)

---

### 1. The Hook (0:00 – 1:15)
> *"Good morning everyone. If you take a standard scikit-learn Random Forest, train it on 7 years of Apple stock prices with K-Fold cross-validation, and run a zero-fee backtest, I can almost guarantee you’ll get a 95% accuracy score and a Sharpe ratio above 4.0.*
> *And if you deploy that model with real money on Monday morning, it will lose capital by Friday.*
> *Today, I’m going to walk you through how our team engineered a **leak-free, regime-aware quantitative trading system**—treating financial data leakage not as an analytical oopsie, but as a critical **systems engineering bug**."*

---

### 2. Systems Architecture & Design Invariants (1:15 – 3:00)
> *"When we designed the codebase, we enforced three strict software engineering invariants:"*
1. **Unidirectional Pipeline Contracts**: Using Python Abstract Base Classes (`BaseDataLoader`, `BaseQuantModel`, `BaseStrategy`) so every model—from Logistic Regression to XGBoost—is hot-swappable under identical evaluation harnesses.
2. **Causal Immutability**: Every preprocessing step (`ffill`), feature (`alpha_factors.py`), and regime filter (`GaussianHMMRegime`) must be strictly causal.
3. **Automated Invariant Testing**: We wrote **33 `pytest` unit tests**, including a **Zero-Lookahead Perturbation Test** that multiplies future prices after $t_0=250$ by $5\times$–$10\times$ and asserts bit-for-bit equality (`pd.testing.assert_frame_equal`) for every feature at $t \le 250$.

---

### 3. Solving Two Hard Engineering Problems (3:00 – 5:30)
* **Problem 1: Non-Stationarity vs. Memory Loss**
  > *"Standard returns ($d=1$) make prices stationary, but discard 96% of long-term price memory. Using Marcos López de Prado’s **Fractional Differentiation**, we swept $d \in [0, 1]$ and found $d^* = 0.35$ on `AAPL`—passing ADF stationarity ($p = 0.034$) while retaining **84.4% of price memory**."*
* **Problem 2: Pure-NumPy Causal HMM without C++ Build Hell**
  > *"On Python 3.14 Windows, `hmmlearn` failed C++ wheel compilation. Even worse, standard Viterbi/Backward smoothing leaks future volatility into past regime labels. So we wrote our own **3-state Gaussian HMM (Baum-Welch EM)** in pure NumPy/SciPy, using **scaled Forward-only filtering** $\alpha_t = P(S_t \mid O_{1:t})$ at inference time—zero future leakage, zero C++ dependencies."*

---

### 4. Empirical Results & Risk Attribution (5:30 – 8:00)
> *"Under 5-fold `PurgedWalkForwardCV` with a 10-day purge+embargo gap ($N = 1,351$ OOS bars), linear baselines (`Logistic_L2`, `ElasticNet`) and `RandomForest` hovered at 0.48–0.50 ROC-AUC. Regularized **XGBoost** achieved **0.5694 ROC-AUC** and **+0.0697 Rank IC** on `AAPL` (**+0.1182 Rank IC** on `MSFT`), with SHAP confirming `vol_21d`, `price_zscore_20`, and `excess_ret_21d` as top drivers."*
>
> *"When we combined XGBoost with HMM Crisis gating and Volatility Targeting under **15 bps transaction friction** and **$t+1$ execution lag**:"*
* **Annualized Volatility** dropped **55.2%** (`13.75%` vs `30.72%` Buy & Hold)
* **Maximum Drawdown** shrank **39.4%** (`-19.05%` vs `-31.43%`)
* **95% Expected Shortfall ($\text{CVaR}_{95}$)** was **halved** (`-2.01%` vs `-4.33%`)
* **Profit Factor** improved (`1.324` vs `1.212`)

---

### 5. Stress Testing & Closing (8:00 – 10:00)
> *"Finally, we froze the `AAPL` model and ran it against unseen **Merton Jump-Diffusion** black-swan crashes (`SYN_MERTON`), reducing drawdown relative to the crashing benchmark while honestly demonstrating the limits of long-only equity exposure.*
> *The takeaway for any ML engineer entering quant finance: **leakage prevention, causal state estimation, and realistic microstructure friction matter far more than model complexity.** Thank you—I’m happy to take questions."*
