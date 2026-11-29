"""
Gradient Boosting Alpha Model (Day 9)
Authored by: Aditya (70%) & Anhum (15% Serialization)

Implements XGBoost Classifier with:
- L1 (reg_alpha) and L2 (reg_lambda) tree regularization
- Row & column subsampling to reduce variance on noisy financial features
- Temporal early stopping on the chronological validation tail
- Model checkpoint serialization via joblib
"""

from pathlib import Path
from typing import Optional
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.utils.base_interfaces import BaseQuantModel


class QuantXGBoost(BaseQuantModel):
    """
    Regularized XGBoost Classifier for quantitative directional prediction.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 3,
        learning_rate: float = 0.03,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        min_child_weight: int = 10,
        early_stopping_rounds: int = 25,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "QuantXGBoost":
        self.feature_names_ = list(X.columns)
        y_int = y.values.astype(int)

        # Compute balanced scale_pos_weight from training fold only
        n_neg = np.sum(y_int == 0)
        n_pos = np.sum(y_int == 1)
        scale_pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0

        # Use last 15% of training fold chronologically for early stopping
        n = len(X)
        val_split = int(n * 0.85)

        if n >= 100 and len(np.unique(y_int[val_split:])) > 1:
            X_tr, y_tr = X.values[:val_split], y_int[:val_split]
            X_val, y_val = X.values[val_split:], y_int[val_split:]

            self.model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                reg_alpha=self.reg_alpha,
                reg_lambda=self.reg_lambda,
                min_child_weight=self.min_child_weight,
                scale_pos_weight=scale_pos_weight,
                early_stopping_rounds=self.early_stopping_rounds,
                eval_metric="logloss",
                random_state=self.random_state,
                n_jobs=-1,
            )
            self.model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        else:
            self.model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                reg_alpha=self.reg_alpha,
                reg_lambda=self.reg_lambda,
                min_child_weight=self.min_child_weight,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=self.random_state,
                n_jobs=-1,
            )
            self.model.fit(X.values, y_int, verbose=False)

        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        preds = self.model.predict(X.values)
        return pd.Series(preds, index=X.index, name="pred_dir")

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model must be fitted before calling predict_proba.")
        probs = self.model.predict_proba(X.values)
        return pd.DataFrame(
            {"prob_down": probs[:, 0], "prob_up": probs[:, 1]},
            index=X.index,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        """Persists trained model checkpoint to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p)

    @staticmethod
    def load_checkpoint(path: str | Path) -> "QuantXGBoost":
        """Loads persisted model checkpoint from disk."""
        return joblib.load(path)
