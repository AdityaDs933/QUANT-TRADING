"""
Model Evaluation & Leak-Free Walk-Forward Engine
Authored by: Aditya (70%) & Tanveer (15%)

Computes classification, regression, and quantitative alpha metrics (Rank IC)
strictly on Out-of-Sample (OOS) predictions from PurgedWalkForwardCV.
"""

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    brier_score_loss,
    mean_squared_error,
    mean_absolute_error,
)

from src.features.selection import FeatureSelector
from src.utils.validation import PurgedWalkForwardCV
from src.utils.base_interfaces import BaseQuantModel


class ModelEvaluator:
    """
    Evaluates quantitative models using financial and ML metrics.
    """

    @staticmethod
    def classification_metrics(
        y_true: pd.Series | np.ndarray,
        y_pred: pd.Series | np.ndarray,
        y_prob: pd.Series | np.ndarray,
        fwd_returns: Optional[pd.Series | np.ndarray] = None,
    ) -> Dict[str, float]:
        """Computes full suite of directional classification & alpha metrics."""
        yt = np.asarray(y_true, dtype=int)
        yp = np.asarray(y_pred, dtype=int)
        ypr = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)

        metrics = {
            "accuracy": float(accuracy_score(yt, yp)),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1": float(f1_score(yt, yp, zero_division=0)),
            "log_loss": float(log_loss(yt, ypr, labels=[0, 1])),
            "brier_score": float(brier_score_loss(yt, ypr)),
        }

        if len(np.unique(yt)) > 1:
            metrics["roc_auc"] = float(roc_auc_score(yt, ypr))
        else:
            metrics["roc_auc"] = 0.5

        if fwd_returns is not None:
            fr = np.asarray(fwd_returns, dtype=float)
            valid = ~np.isnan(fr)
            if valid.sum() >= 10:
                corr, _ = spearmanr(ypr[valid], fr[valid])
                metrics["rank_ic"] = float(corr) if not np.isnan(corr) else 0.0
            else:
                metrics["rank_ic"] = 0.0

        return metrics

    @staticmethod
    def regression_metrics(
        y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray
    ) -> Dict[str, float]:
        """Computes regression and directional accuracy metrics."""
        yt = np.asarray(y_true, dtype=float)
        yp = np.asarray(y_pred, dtype=float)
        mse = float(mean_squared_error(yt, yp))
        dir_acc = float(np.mean((yt > 0) == (yp > 0)))
        corr, _ = spearmanr(yp, yt)
        return {
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(mean_absolute_error(yt, yp)),
            "directional_accuracy": dir_acc,
            "rank_ic": float(corr) if not np.isnan(corr) else 0.0,
        }

    @staticmethod
    def run_walk_forward_cv(
        model_factory: Callable[[], BaseQuantModel],
        X: pd.DataFrame,
        y: pd.Series,
        fwd_returns: Optional[pd.Series] = None,
        cv: Optional[PurgedWalkForwardCV] = None,
        selector_factory: Optional[Callable[[], FeatureSelector]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, float], BaseQuantModel, FeatureSelector]:
        """
        Executes Purged Walk-Forward Cross-Validation:
        - Fits FeatureSelector strictly on each training fold
        - Trains fresh model instance on transformed training fold
        - Collects strictly Out-Of-Sample (OOS) predictions across all test folds
        Returns: (oos_predictions_df, aggregated_metrics, last_fitted_model, last_fitted_selector)
        """
        if cv is None:
            cv = PurgedWalkForwardCV(n_splits=5, purge_window=5, embargo_window=5)
        if selector_factory is None:
            selector_factory = lambda: FeatureSelector(vif_threshold=10.0, max_features=18, scale=True)

        oos_preds = []
        oos_probs = []
        oos_indices = []
        fold_metrics: List[Dict[str, float]] = []

        last_model = None
        last_selector = None

        for fold_id, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
            X_train_raw = X.iloc[train_idx]
            y_train = y.iloc[train_idx]
            X_test_raw = X.iloc[test_idx]
            y_test = y.iloc[test_idx]

            # Fit selector strictly on training fold
            selector = selector_factory()
            X_train = selector.fit_transform(X_train_raw, y_train)
            X_test = selector.transform(X_test_raw)

            # Fit model strictly on training fold
            model = model_factory()
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)["prob_up"]

            oos_preds.append(preds)
            oos_probs.append(probs)
            oos_indices.append(X_test.index)

            fr_test = fwd_returns.iloc[test_idx] if fwd_returns is not None else None
            fm = ModelEvaluator.classification_metrics(y_test, preds, probs, fr_test)
            fm["fold"] = fold_id
            fold_metrics.append(fm)

            last_model = model
            last_selector = selector

        oos_df = pd.DataFrame(
            {
                "y_true": y.loc[np.concatenate(oos_indices)],
                "y_pred": np.concatenate([p.values for p in oos_preds]),
                "prob_up": np.concatenate([p.values for p in oos_probs]),
            },
            index=pd.DatetimeIndex(np.concatenate(oos_indices), name="Date"),
        )
        if fwd_returns is not None:
            oos_df["fwd_return"] = fwd_returns.loc[oos_df.index]

        agg_metrics = ModelEvaluator.classification_metrics(
            oos_df["y_true"],
            oos_df["y_pred"],
            oos_df["prob_up"],
            oos_df["fwd_return"] if "fwd_return" in oos_df else None,
        )
        agg_metrics["n_oos_samples"] = len(oos_df)

        return oos_df, agg_metrics, last_model, last_selector
