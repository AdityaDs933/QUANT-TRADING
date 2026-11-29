"""
Baseline Quantitative Models (Day 7)
Authored by: Aditya (70% Component)

Implements linear & regularized baselines conforming to BaseQuantModel:
1. QuantLogisticBaseline: L2-regularized Logistic Regression with balanced class weights
2. QuantElasticNetBaseline: Regularized ElasticNet regressor mapped to calibrated directional probabilities
"""

from typing import Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, ElasticNet

from src.utils.base_interfaces import BaseQuantModel


class QuantLogisticBaseline(BaseQuantModel):
    """
    L2-Regularized Logistic Regression for directional alpha classification.
    Serves as the interpretable linear benchmark against tree/boosting ensembles.
    """

    def __init__(self, C: float = 0.1, max_iter: int = 1000, random_state: int = 42) -> None:
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.model = LogisticRegression(
            C=self.C,
            class_weight="balanced",
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "QuantLogisticBaseline":
        self.feature_names_ = list(X.columns)
        self.model.fit(X.values, y.values.astype(int))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        preds = self.model.predict(X.values)
        return pd.Series(preds, index=X.index, name="pred_dir")

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        probs = self.model.predict_proba(X.values)
        return pd.DataFrame(
            {"prob_down": probs[:, 0], "prob_up": probs[:, 1]},
            index=X.index,
        )

    def get_coefficients(self) -> pd.Series:
        """Returns sorted feature weights for econometric interpretability."""
        return pd.Series(
            self.model.coef_[0], index=self.feature_names_, name="Logit_Coef"
        ).sort_values(key=abs, ascending=False)


class QuantElasticNetBaseline(BaseQuantModel):
    """
    ElasticNet Regression baseline (combines L1 Lasso sparsity + L2 Ridge shrinkage).
    Converts continuous forecast scores to pseudo-probabilities via sigmoid scaling.
    """

    def __init__(
        self, alpha: float = 0.05, l1_ratio: float = 0.5, random_state: int = 42
    ) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.random_state = random_state
        self.model = ElasticNet(
            alpha=self.alpha, l1_ratio=self.l1_ratio, random_state=self.random_state, max_iter=2000
        )
        self.feature_names_: list[str] = []
        self._scale_std: float = 1.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "QuantElasticNetBaseline":
        self.feature_names_ = list(X.columns)
        # Map binary {0, 1} to {-1, +1} centered target if binary, else use continuous
        y_vals = y.values.astype(float)
        if set(np.unique(y_vals)).issubset({0.0, 1.0}):
            y_fit = 2.0 * y_vals - 1.0
        else:
            y_fit = y_vals
        self.model.fit(X.values, y_fit)
        raw_preds = self.model.predict(X.values)
        self._scale_std = max(float(np.std(raw_preds)), 1e-4)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        probs = self.predict_proba(X)["prob_up"]
        return (probs >= 0.5).astype(int).rename("pred_dir")

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        raw_score = self.model.predict(X.values)
        # Sigmoid calibration scaled by training score dispersion
        z = np.clip(raw_score / self._scale_std, -10.0, 10.0)
        prob_up = 1.0 / (1.0 + np.exp(-z))
        return pd.DataFrame(
            {"prob_down": 1.0 - prob_up, "prob_up": prob_up},
            index=X.index,
        )
