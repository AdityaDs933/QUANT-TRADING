"""
Non-Linear Tree Ensemble Models (Day 8)
Authored by: Aditya (70% Component)

Implements conservative Random Forest architectures tailored to noisy
financial time-series (shallow max_depth, large min_samples_leaf, OOB scoring).
"""

from typing import Optional
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.utils.base_interfaces import BaseQuantModel


class QuantRandomForest(BaseQuantModel):
    """
    Regularized Random Forest Classifier for non-linear financial alpha.
    Prevents overfitting to market noise by constraining tree depth and leaf size.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 5,
        min_samples_leaf: int = 25,
        max_features: str = "sqrt",
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            class_weight="balanced_subsample",
            oob_score=True,
            n_jobs=-1,
            random_state=self.random_state,
        )
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "QuantRandomForest":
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

    def get_feature_importance(self) -> pd.Series:
        """Mean Decrease Impurity (MDI) feature importance."""
        return pd.Series(
            self.model.feature_importances_, index=self.feature_names_, name="RF_MDI"
        ).sort_values(ascending=False)
