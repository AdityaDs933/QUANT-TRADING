"""
SHAP Model Interpretability Engine (Day 9)
Authored by: Aditya (70%) & Tanveer (15%)

Unpacks black-box XGBoost alpha predictions using game-theoretic Shapley values:
- Global feature importance ranking (Mean |SHAP|)
- Local trade explanation (why the model went Long/Flat on a specific date)
- Saves publication-quality SHAP bar chart to reports/figures/
"""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


class SHAPExplainer:
    """
    Computes and visualizes SHAP feature attributions for tree-based quant models.
    """

    def __init__(self, xgb_model) -> None:
        if xgb_model.model is None:
            raise ValueError("XGBoost model must be fitted before creating SHAPExplainer.")
        self.feature_names = xgb_model.feature_names_
        self.explainer = shap.TreeExplainer(xgb_model.model)

    def compute_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Returns 2D SHAP value matrix (n_samples, n_features)."""
        vals = self.explainer.shap_values(X.values)
        if isinstance(vals, list):
            return vals[1]
        return vals

    def global_importance(self, X: pd.DataFrame) -> pd.Series:
        """Mean absolute SHAP value per feature across all samples."""
        shap_vals = self.compute_shap_values(X)
        mean_abs = np.mean(np.abs(shap_vals), axis=0)
        return pd.Series(mean_abs, index=self.feature_names, name="Mean_Abs_SHAP").sort_values(
            ascending=False
        )

    def plot_global_importance(
        self,
        X: pd.DataFrame,
        top_n: int = 15,
        save_path: Optional[str | Path] = "reports/figures/shap_importance.png",
    ) -> pd.Series:
        """Plots and saves top N features ranked by Mean |SHAP|."""
        imp = self.global_importance(X).head(top_n)
        fig, ax = plt.subplots(figsize=(9, 6))
        imp_sorted = imp.sort_values(ascending=True)
        ax.barh(imp_sorted.index, imp_sorted.values, color="#1f77b4", alpha=0.85)
        ax.set_title(f"Top {top_n} Alpha Drivers — XGBoost Global SHAP Importance", fontweight="bold")
        ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds)")
        ax.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return imp
