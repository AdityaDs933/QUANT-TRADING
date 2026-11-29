"""
Feature Selection, Multicollinearity Pruning & Information Coefficient Analysis
Authored by: Aditya (70%) & Anhum (15%)

Implements:
1. Spearman Rank Information Coefficient (IC) & ICIR scoring
2. Iterative Variance Inflation Factor (VIF) pruning to eliminate multicollinearity
3. Leak-free StandardScaler + FeatureSelector pipeline (fit ONLY on training split)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


class FeatureSelector(BaseEstimator, TransformerMixin):
    """
    Leak-free scikit-learn compatible feature selector and scaler.
    Fits VIF pruning, Rank IC filtering, and StandardScaler strictly on training data.
    """

    def __init__(
        self,
        vif_threshold: float = 10.0,
        max_features: Optional[int] = 20,
        min_abs_ic: float = 0.0,
        scale: bool = True,
    ) -> None:
        self.vif_threshold = vif_threshold
        self.max_features = max_features
        self.min_abs_ic = min_abs_ic
        self.scale = scale

        self.selected_features_: List[str] = []
        self.ic_scores_: pd.Series = pd.Series(dtype=float)
        self.vif_scores_: pd.Series = pd.Series(dtype=float)
        self.scaler_: Optional[StandardScaler] = StandardScaler() if scale else None

    @staticmethod
    def compute_rank_ic(X: pd.DataFrame, y: pd.Series) -> pd.Series:
        """
        Computes Spearman Rank Information Coefficient (IC) between each feature
        and the forward target. Rank IC is robust to non-linearities and fat tails.
        """
        ic_dict: Dict[str, float] = {}
        y_clean = y.reindex(X.index)
        for col in X.columns:
            valid = X[col].notna() & y_clean.notna()
            if valid.sum() < 20:
                ic_dict[col] = 0.0
                continue
            corr, _ = spearmanr(X.loc[valid, col], y_clean.loc[valid])
            ic_dict[col] = float(corr) if not np.isnan(corr) else 0.0
        return pd.Series(ic_dict, name="Rank_IC").sort_values(key=abs, ascending=False)

    @staticmethod
    def compute_vif(X: pd.DataFrame) -> pd.Series:
        """
        Computes Variance Inflation Factor (VIF) for each feature using
        correlation matrix inversion (fast, vectorized):
            VIF_j = diag(R^{-1})_j
        """
        clean = X.dropna()
        if clean.shape[1] <= 1:
            return pd.Series(1.0, index=clean.columns)
        corr_matrix = np.corrcoef(clean.values, rowvar=False)
        # Regularize slightly for numerical stability on near-singular matrices
        corr_matrix += np.eye(corr_matrix.shape[0]) * 1e-6
        try:
            inv_corr = np.linalg.inv(corr_matrix)
            vifs = np.diag(inv_corr)
        except np.linalg.LinAlgError:
            vifs = np.ones(clean.shape[1])
        return pd.Series(vifs, index=clean.columns, name="VIF").sort_values(ascending=False)

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FeatureSelector":
        """
        Fits selection and scaling strictly on training data X_train, y_train.
        """
        candidates = list(X.columns)

        # 1. Rank IC ranking if target y is provided
        if y is not None:
            self.ic_scores_ = self.compute_rank_ic(X[candidates], y)
            if self.min_abs_ic > 0:
                candidates = [c for c in candidates if abs(self.ic_scores_.get(c, 0.0)) >= self.min_abs_ic]
                if not candidates:
                    candidates = list(self.ic_scores_.index[:5])

        # 2. Iterative VIF pruning to remove redundant collinear features
        working_cols = candidates.copy()
        while len(working_cols) > 3:
            vifs = self.compute_vif(X[working_cols])
            max_vif = vifs.iloc[0]
            if max_vif <= self.vif_threshold:
                self.vif_scores_ = vifs
                break
            # Drop the feature with highest VIF (if tied, drop lower IC)
            worst_col = vifs.index[0]
            working_cols.remove(worst_col)
        else:
            self.vif_scores_ = self.compute_vif(X[working_cols])

        # 3. Cap at max_features prioritized by |Rank IC|
        if self.max_features is not None and len(working_cols) > self.max_features:
            if y is not None and not self.ic_scores_.empty:
                working_cols = [c for c in self.ic_scores_.index if c in working_cols][: self.max_features]
            else:
                working_cols = working_cols[: self.max_features]

        self.selected_features_ = working_cols

        # 4. Fit StandardScaler strictly on selected training columns
        if self.scaler_ is not None:
            self.scaler_.fit(X[self.selected_features_].values)

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Applies selected feature subset and fitted scaler to any split."""
        if not self.selected_features_:
            raise RuntimeError("FeatureSelector must be fitted before calling transform.")
        X_sub = X[self.selected_features_]
        if self.scaler_ is not None:
            scaled = self.scaler_.transform(X_sub.values)
            return pd.DataFrame(scaled, index=X_sub.index, columns=self.selected_features_)
        return X_sub.copy()
