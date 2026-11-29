"""
Comprehensive Unit Tests for Days 6–13 (Validation, Selection, Models, Regimes, Strategy, Backtest)
Authored by: Tanveer (15% Component)
"""

import numpy as np
import pandas as pd
import pytest

from src.utils.validation import PurgedWalkForwardCV
from src.features.selection import FeatureSelector
from src.models import (
    QuantLogisticBaseline,
    QuantElasticNetBaseline,
    QuantRandomForest,
    QuantXGBoost,
    MarketRegimeDetector,
)
from src.strategy import MLSignalGenerator, PositionSizer
from src.backtest import VectorizedBacktester, RiskMetricsEngine


@pytest.fixture
def mock_ml_dataset():
    """Creates a synthetic 400-row feature matrix & directional target."""
    np.random.seed(42)
    n = 400
    dates = pd.date_range("2021-01-01", periods=n, freq="B")
    X = pd.DataFrame(
        {
            "vol_21d": np.abs(np.random.normal(0.20, 0.05, n)),
            "parkinson_vol_21d": np.abs(np.random.normal(0.18, 0.04, n)),
            "ret_21d": np.random.normal(0.01, 0.04, n),
            "bb_width": np.abs(np.random.normal(0.08, 0.02, n)),
            "rsi_14": np.random.uniform(0.2, 0.8, n),
            "collinear_copy": np.zeros(n),
        },
        index=dates,
    )
    X["collinear_copy"] = X["vol_21d"] * 2.0 + np.random.normal(0, 1e-4, n)
    # Weak predictable signal + noise
    latent = 0.4 * X["ret_21d"] - 0.2 * (X["rsi_14"] - 0.5) + np.random.normal(0, 0.05, n)
    y = pd.Series((latent > 0).astype(int), index=dates, name="target_dir_5d")
    prices = pd.Series(100.0 * np.exp(np.cumsum(np.random.normal(0.0004, 0.015, n))), index=dates)
    return X, y, prices


def test_purged_walk_forward_no_leakage():
    """Ensures strict chronological ordering and >= purge + embargo gap between train & test."""
    X = pd.DataFrame(np.random.randn(300, 4))
    cv = PurgedWalkForwardCV(n_splits=4, purge_window=5, embargo_window=5)
    for train_idx, test_idx in cv.split(X):
        assert train_idx.max() + 10 <= test_idx.min()
        assert len(np.intersect1d(train_idx, test_idx)) == 0


def test_feature_selector_vif_pruning(mock_ml_dataset):
    """FeatureSelector should prune collinear copy and standardize features."""
    X, y, _ = mock_ml_dataset
    selector = FeatureSelector(vif_threshold=5.0, max_features=5, scale=True)
    X_trans = selector.fit_transform(X.iloc[:300], y.iloc[:300])

    # Collinear pair should have one member dropped
    assert not ("vol_21d" in selector.selected_features_ and "collinear_copy" in selector.selected_features_)
    # Mean of scaled training features should be near 0
    assert np.allclose(X_trans.mean(axis=0), 0.0, atol=1e-6)


def test_all_ml_models_fit_predict(mock_ml_dataset):
    """Tests Logistic, ElasticNet, RandomForest, and XGBoost fit/predict/proba contracts."""
    X, y, _ = mock_ml_dataset
    X_tr, y_tr = X.iloc[:300], y.iloc[:300]
    X_te = X.iloc[300:]

    models = [
        QuantLogisticBaseline(),
        QuantElasticNetBaseline(),
        QuantRandomForest(n_estimators=30, max_depth=3, min_samples_leaf=10),
        QuantXGBoost(n_estimators=30, max_depth=2),
    ]
    for m in models:
        m.fit(X_tr, y_tr)
        preds = m.predict(X_te)
        probs = m.predict_proba(X_te)
        assert len(preds) == len(X_te)
        assert set(preds.unique()).issubset({0, 1})
        assert ((probs["prob_up"] >= 0.0) & (probs["prob_up"] <= 1.0)).all()


def test_hmm_regime_detection_ordering(mock_ml_dataset):
    """Regimes should be ordered 0..2 with Regime 2 having higher vol than Regime 0."""
    X, _, _ = mock_ml_dataset
    # Inject a high-vol regime in the second half
    X_mod = X.copy()
    X_mod.iloc[200:, X_mod.columns.get_loc("vol_21d")] *= 3.0

    detector = MarketRegimeDetector(method="hmm", n_regimes=3, random_state=42)
    detector.fit(X_mod)
    regimes = detector.predict(X_mod)

    assert set(regimes.unique()).issubset({0, 1, 2})
    mean_vol_0 = X_mod.loc[regimes == 0, "vol_21d"].mean()
    mean_vol_2 = X_mod.loc[regimes == 2, "vol_21d"].mean()
    if (regimes == 0).any() and (regimes == 2).any():
        assert mean_vol_2 > mean_vol_0


def test_strategy_backtest_and_risk_metrics(mock_ml_dataset):
    """Verifies t+1 execution lag, friction deduction, and risk metrics output."""
    X, _, prices = mock_ml_dataset
    probs = pd.Series(0.60, index=X.index)  # Constant bullish signal
    sig_gen = MLSignalGenerator(long_threshold=0.52)
    signals = sig_gen.generate_signals(probs)

    sizer = PositionSizer(method="vol_target", target_annual_vol=0.20, max_leverage=1.0)
    weights = sizer.size_positions(signals, realized_vol=X["vol_21d"])

    bt = VectorizedBacktester(initial_capital=100000.0, commission_bps=10.0, slippage_bps=5.0, execution_lag=1)
    res = bt.run(prices, weights)

    # First day weight must be 0.0 due to t+1 execution lag
    assert res["position_weight"].iloc[0] == 0.0
    assert (res["friction_cost"] >= 0.0).all()

    metrics = RiskMetricsEngine.compute_all_metrics(res["net_return"], turnover=res["turnover"])
    assert "sharpe_ratio" in metrics
    assert "cvar_95" in metrics
    assert metrics["max_drawdown"] <= 0.0
