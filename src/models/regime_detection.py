"""
Unsupervised Market Regime Detection (Day 10)
Authored by: Aditya (70% Component)

Implements:
1. Gaussian Mixture Model (GMM) clustering on volatility and trend features
2. Pure NumPy/SciPy Gaussian Hidden Markov Model (Baum-Welch EM + Forward Filtering)
   - Zero C++ build dependencies
   - Causal forward filtering (alpha_t) avoids future backward-smoothing leakage!
   - Automatically orders states by realized volatility:
       0 = Low-Vol Calm / Bull
       1 = Medium-Vol Transitional
       2 = High-Vol Turbulence / Crisis
"""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


class GaussianHMMRegime:
    """
    Multivariate Gaussian Hidden Markov Model trained via Baum-Welch (EM).
    Provides causal forward-filtered state probabilities P(S_t | O_{1:t})
    so regime predictions at time t never use future observations t+1..T.
    """

    def __init__(self, n_states: int = 3, n_iter: int = 50, random_state: int = 42) -> None:
        self.n_states = n_states
        self.n_iter = n_iter
        self.random_state = random_state
        self.scaler = StandardScaler()

        self.pi_: Optional[np.ndarray] = None        # Initial state probabilities (K,)
        self.A_: Optional[np.ndarray] = None         # Transition matrix (K, K)
        self.means_: Optional[np.ndarray] = None     # Emission means (K, D)
        self.covars_: Optional[np.ndarray] = None    # Diagonal emission variances (K, D)
        self.state_order_: Optional[np.ndarray] = None

    def _emission_probs(self, X: np.ndarray) -> np.ndarray:
        """Computes emission likelihoods B[t, k] = P(x_t | S_t = k)."""
        T, D = X.shape
        B = np.zeros((T, self.n_states))
        for k in range(self.n_states):
            var = np.maximum(self.covars_[k], 1e-4)
            cov_mat = np.diag(var)
            B[:, k] = multivariate_normal.pdf(X, mean=self.means_[k], cov=cov_mat, allow_singular=True)
        return np.maximum(B, 1e-300)

    def _forward(self, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Scaled Forward algorithm: returns filtered alpha_t = P(S_t | O_{1:t}) and scaling c_t."""
        T = B.shape[0]
        alpha = np.zeros((T, self.n_states))
        c = np.zeros(T)

        alpha[0] = self.pi_ * B[0]
        c[0] = max(alpha[0].sum(), 1e-300)
        alpha[0] /= c[0]

        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A_) * B[t]
            c[t] = max(alpha[t].sum(), 1e-300)
            alpha[t] /= c[t]

        return alpha, c

    def _backward(self, B: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Scaled Backward algorithm used ONLY during offline training on train split."""
        T = B.shape[0]
        beta = np.zeros((T, self.n_states))
        beta[-1] = 1.0

        for t in range(T - 2, -1, -1):
            beta[t] = (self.A_ @ (B[t + 1] * beta[t + 1])) / c[t + 1]

        return beta

    def fit(self, X_df: pd.DataFrame, vol_col_idx: int = 0) -> "GaussianHMMRegime":
        """
        Fits HMM parameters using GMM initialization followed by Baum-Welch EM.
        Orders states by mean of vol_col_idx (0 = Calm, K-1 = Crisis).
        """
        X = self.scaler.fit_transform(X_df.values)
        T, D = X.shape

        # Initialize means & covars with GMM
        gmm = GaussianMixture(
            n_components=self.n_states, covariance_type="diag", random_state=self.random_state
        )
        gmm.fit(X)
        self.means_ = gmm.means_.copy()
        self.covars_ = np.maximum(gmm.covariances_.copy(), 1e-3)

        # Sticky transition initialization (regimes persist across days)
        self.A_ = np.full((self.n_states, self.n_states), 0.05 / max(self.n_states - 1, 1))
        np.fill_diagonal(self.A_, 0.95)
        self.pi_ = np.full(self.n_states, 1.0 / self.n_states)

        # Baum-Welch EM iterations
        for _ in range(self.n_iter):
            B = self._emission_probs(X)
            alpha, c = self._forward(B)
            beta = self._backward(B, c)

            # Posterior state probabilities gamma[t, k]
            gamma = alpha * beta
            gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)

            # Expected transitions xi_sum[i, j]
            xi_sum = np.zeros((self.n_states, self.n_states))
            for t in range(T - 1):
                mat = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * self.A_ / c[t + 1]
                mat_sum = max(mat.sum(), 1e-300)
                xi_sum += mat / mat_sum

            # M-step updates
            self.pi_ = gamma[0] / max(gamma[0].sum(), 1e-300)
            row_sums = np.maximum(gamma[:-1].sum(axis=0, keepdims=True).T, 1e-10)
            self.A_ = xi_sum / row_sums
            self.A_ /= np.maximum(self.A_.sum(axis=1, keepdims=True), 1e-10)

            gamma_sum = np.maximum(gamma.sum(axis=0), 1e-10)
            for k in range(self.n_states):
                self.means_[k] = (gamma[:, k : k + 1] * X).sum(axis=0) / gamma_sum[k]
                diff = X - self.means_[k]
                self.covars_[k] = (gamma[:, k : k + 1] * (diff ** 2)).sum(axis=0) / gamma_sum[k]
                self.covars_[k] = np.maximum(self.covars_[k], 1e-3)

        # Sort states strictly by volatility column mean (ascending: Calm -> Crisis)
        order = np.argsort(self.means_[:, vol_col_idx])
        self.means_ = self.means_[order]
        self.covars_ = self.covars_[order]
        self.pi_ = self.pi_[order]
        self.A_ = self.A_[np.ix_(order, order)]
        self.state_order_ = order
        return self

    def predict_filtered_proba(self, X_df: pd.DataFrame) -> pd.DataFrame:
        """
        Causal forward-only regime probability estimation: P(S_t = k | O_{1:t}).
        Zero future leakage!
        """
        X = self.scaler.transform(X_df.values)
        B = self._emission_probs(X)
        alpha, _ = self._forward(B)
        cols = [f"regime_prob_{k}" for k in range(self.n_states)]
        return pd.DataFrame(alpha, index=X_df.index, columns=cols)

    def predict_regime(self, X_df: pd.DataFrame) -> pd.Series:
        """Returns most likely causal regime state at each timestamp t."""
        probs = self.predict_filtered_proba(X_df)
        regimes = np.argmax(probs.values, axis=1)
        return pd.Series(regimes, index=X_df.index, name="hmm_regime")


class MarketRegimeDetector:
    """
    Unified Regime Detection Wrapper supporting both HMM and GMM clustering
    on standardized volatility and trend features.
    """

    DEFAULT_REGIME_FEATURES = ["vol_21d", "parkinson_vol_21d", "ret_21d", "bb_width"]

    def __init__(self, method: str = "hmm", n_regimes: int = 3, random_state: int = 42) -> None:
        self.method = method.lower()
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.feature_cols_: list[str] = []

        if self.method == "hmm":
            self.engine = GaussianHMMRegime(n_states=n_regimes, random_state=random_state)
        elif self.method == "gmm":
            self.scaler = StandardScaler()
            self.engine = GaussianMixture(
                n_components=n_regimes, covariance_type="full", random_state=random_state
            )
            self.gmm_order_: Optional[np.ndarray] = None
        else:
            raise ValueError("method must be 'hmm' or 'gmm'.")

    def fit(self, df_features: pd.DataFrame, feature_cols: Optional[list[str]] = None) -> "MarketRegimeDetector":
        if feature_cols is None:
            feature_cols = [c for c in self.DEFAULT_REGIME_FEATURES if c in df_features.columns]
        if not feature_cols:
            raise ValueError("No valid regime features found in DataFrame.")
        self.feature_cols_ = feature_cols

        X_sub = df_features[self.feature_cols_].dropna()
        if self.method == "hmm":
            self.engine.fit(X_sub, vol_col_idx=0)
        else:
            X_scaled = self.scaler.fit_transform(X_sub.values)
            self.engine.fit(X_scaled)
            self.gmm_order_ = np.argsort(self.engine.means_[:, 0])
        return self

    def predict(self, df_features: pd.DataFrame) -> pd.Series:
        X_sub = df_features[self.feature_cols_]
        if self.method == "hmm":
            return self.engine.predict_regime(X_sub)
        else:
            X_scaled = self.scaler.transform(X_sub.values)
            raw_labels = self.engine.predict(X_scaled)
            # Map raw cluster ID to volatility-ordered ID
            inv_map = {orig: ordered for ordered, orig in enumerate(self.gmm_order_)}
            ordered_labels = np.array([inv_map[r] for r in raw_labels])
            return pd.Series(ordered_labels, index=X_sub.index, name="gmm_regime")
