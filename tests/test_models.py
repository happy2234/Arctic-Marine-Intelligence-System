"""
tests/test_models.py
=====================
Smoke tests for model base class and stub implementations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_X() -> pd.DataFrame:
    """Small synthetic feature matrix for testing."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "sst": rng.normal(4.0, 2.0, 50),
        "sst_anomaly": rng.normal(0.0, 0.5, 50),
        "ice_concentration": rng.uniform(0, 100, 50),
        "depth": rng.uniform(50, 300, 50),
        "latitude": rng.uniform(55, 75, 50),
        "longitude": rng.uniform(-180, -140, 50),
        "month": rng.integers(1, 13, 50),
        "year": rng.integers(2000, 2024, 50),
    })


@pytest.fixture
def sample_y_classification(sample_X: pd.DataFrame) -> pd.Series:
    """Binary target variable."""
    rng = np.random.default_rng(42)
    return pd.Series(rng.integers(0, 2, len(sample_X)), name="species_presence")


@pytest.fixture
def sample_y_regression(sample_X: pd.DataFrame) -> pd.Series:
    """Continuous CPUE target variable."""
    rng = np.random.default_rng(42)
    return pd.Series(rng.exponential(50.0, len(sample_X)), name="cpue_kg_km2")


class TestBaseForecasterInterface:
    """Test that model stubs satisfy the BaseForecaster interface."""

    def test_rf_forecaster_instantiates(self) -> None:
        from src.models.random_forest import RFForecaster
        m = RFForecaster()
        assert m is not None

    def test_xgb_forecaster_instantiates(self) -> None:
        from src.models.xgboost_model import XGBForecaster
        m = XGBForecaster()
        assert m is not None

    def test_rf_default_task_is_classification(self) -> None:
        from src.models.random_forest import RFForecaster
        assert RFForecaster().task == "classification"

    def test_invalid_task_raises_value_error(self) -> None:
        from src.models.random_forest import RFForecaster
        with pytest.raises(ValueError, match="task must be"):
            RFForecaster(task="unsupported_task")

    def test_not_fitted_check_raises_runtime_error(self) -> None:
        from src.models.random_forest import RFForecaster
        m = RFForecaster()
        with pytest.raises(RuntimeError, match="not been fitted"):
            m._check_fitted()

    def test_is_fitted_false_before_training(self) -> None:
        from src.models.random_forest import RFForecaster
        assert not RFForecaster().is_fitted

    def test_rf_name_property(self) -> None:
        from src.models.random_forest import RFForecaster
        assert RFForecaster().name == "RandomForestForecaster"

    def test_xgb_name_property(self) -> None:
        from src.models.xgboost_model import XGBForecaster
        assert XGBForecaster().name == "XGBoostForecaster"


class TestRFForecasterTraining:
    """Integration tests for RFForecaster fit/predict/evaluate."""

    def test_fit_returns_self(
        self, sample_X: pd.DataFrame, sample_y_classification: pd.Series
    ) -> None:
        from src.models.random_forest import RFForecaster
        m = RFForecaster(n_estimators=10)
        result = m.fit(sample_X, sample_y_classification)
        assert result is m

    def test_is_fitted_true_after_training(
        self, sample_X: pd.DataFrame, sample_y_classification: pd.Series
    ) -> None:
        from src.models.random_forest import RFForecaster
        m = RFForecaster(n_estimators=10)
        m.fit(sample_X, sample_y_classification)
        assert m.is_fitted

    def test_predict_returns_array(
        self, sample_X: pd.DataFrame, sample_y_classification: pd.Series
    ) -> None:
        from src.models.random_forest import RFForecaster
        m = RFForecaster(n_estimators=10)
        m.fit(sample_X, sample_y_classification)
        preds = m.predict(sample_X)
        assert isinstance(preds, np.ndarray)
        assert len(preds) == len(sample_X)

    def test_predict_proba_shape(
        self, sample_X: pd.DataFrame, sample_y_classification: pd.Series
    ) -> None:
        from src.models.random_forest import RFForecaster
        m = RFForecaster(n_estimators=10)
        m.fit(sample_X, sample_y_classification)
        proba = m.predict_proba(sample_X)
        assert proba.shape == (len(sample_X), 2)

    def test_evaluate_returns_evaluation_metrics(
        self, sample_X: pd.DataFrame, sample_y_classification: pd.Series
    ) -> None:
        from src.models.random_forest import RFForecaster
        from src.models.base import EvaluationMetrics
        m = RFForecaster(n_estimators=10)
        X_train, X_test = sample_X.iloc[:40], sample_X.iloc[40:]
        y_train, y_test = sample_y_classification.iloc[:40], sample_y_classification.iloc[40:]
        m.fit(X_train, y_train)
        metrics = m.evaluate(X_test, y_test)
        assert isinstance(metrics, EvaluationMetrics)
        assert metrics.model_name == "RandomForestForecaster"
        assert 0.0 <= metrics.roc_auc <= 1.0

    def test_get_feature_importances(
        self, sample_X: pd.DataFrame, sample_y_classification: pd.Series
    ) -> None:
        from src.models.random_forest import RFForecaster
        m = RFForecaster(n_estimators=10)
        m.fit(sample_X, sample_y_classification)
        imp = m.get_feature_importances()
        assert isinstance(imp, pd.Series)
        assert list(imp.index) == sorted(imp.index, key=lambda x: imp[x], reverse=True)

    def test_regression_task(
        self, sample_X: pd.DataFrame, sample_y_regression: pd.Series
    ) -> None:
        from src.models.random_forest import RFForecaster
        from src.models.base import EvaluationMetrics
        m = RFForecaster(task="regression", n_estimators=10)
        X_train, X_test = sample_X.iloc[:40], sample_X.iloc[40:]
        y_train, y_test = sample_y_regression.iloc[:40], sample_y_regression.iloc[40:]
        m.fit(X_train, y_train)
        metrics = m.evaluate(X_test, y_test)
        assert isinstance(metrics, EvaluationMetrics)
        assert not np.isnan(metrics.rmse)
        assert not np.isnan(metrics.r_squared)


class TestEvaluationMetrics:
    """Tests for the EvaluationMetrics dataclass."""

    def test_as_dict_returns_dict(self) -> None:
        from src.models.base import EvaluationMetrics
        m = EvaluationMetrics(roc_auc=0.85, model_name="test", task="classification")
        d = m.as_dict()
        assert isinstance(d, dict)
        assert d["roc_auc"] == 0.85

    def test_summary_classification(self) -> None:
        from src.models.base import EvaluationMetrics
        m = EvaluationMetrics(
            roc_auc=0.85, precision=0.78, recall=0.72,
            n_samples=100, model_name="RF", task="classification"
        )
        summary = m.summary()
        assert "ROC-AUC" in summary
        assert "0.850" in summary

    def test_summary_regression(self) -> None:
        from src.models.base import EvaluationMetrics
        m = EvaluationMetrics(
            rmse=12.5, mae=8.3, r_squared=0.71,
            n_samples=100, model_name="RF", task="regression"
        )
        summary = m.summary()
        assert "RMSE" in summary
        assert "R²" in summary
