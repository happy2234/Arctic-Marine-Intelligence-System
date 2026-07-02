"""
src.models.base
================
Abstract base class for all AMIS species distribution forecasters.

All model implementations (Random Forest, XGBoost, future LightGBM)
must inherit from :class:`BaseForecaster` and implement its interface.

This ensures that:
- All models can be swapped without changing the calling code
- Evaluation metrics are computed consistently
- SHAP explainability works uniformly across model types

Example
-------
>>> from src.models.random_forest import RFForecaster
>>> model = RFForecaster()
>>> model.fit(X_train, y_train)
>>> predictions = model.predict(X_test)
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.config import settings


# ── Evaluation Metrics ────────────────────────────────────────────────────────

@dataclass
class EvaluationMetrics:
    """Standardised evaluation metrics for AMIS models.

    Attributes
    ----------
    rmse : float
        Root Mean Squared Error (abundance models).
    mae : float
        Mean Absolute Error (abundance models).
    r_squared : float
        Coefficient of determination R² (abundance models).
    roc_auc : float
        Area Under ROC Curve (presence/absence models).
    precision : float
        Precision at default classification threshold (0.5).
    recall : float
        Recall at default classification threshold (0.5).
    n_samples : int
        Number of test samples used for evaluation.
    model_name : str
        Name of the model that produced these metrics.
    task : str
        ``"classification"`` or ``"regression"``.
    """
    rmse: float = float("nan")
    mae: float = float("nan")
    r_squared: float = float("nan")
    roc_auc: float = float("nan")
    precision: float = float("nan")
    recall: float = float("nan")
    n_samples: int = 0
    model_name: str = ""
    task: str = "regression"

    def as_dict(self) -> dict[str, Any]:
        """Return metrics as a plain dictionary."""
        return {
            "rmse": self.rmse,
            "mae": self.mae,
            "r_squared": self.r_squared,
            "roc_auc": self.roc_auc,
            "precision": self.precision,
            "recall": self.recall,
            "n_samples": self.n_samples,
            "model_name": self.model_name,
            "task": self.task,
        }

    def summary(self) -> str:
        """Return a formatted metric summary string."""
        if self.task == "classification":
            return (
                f"{self.model_name} | ROC-AUC={self.roc_auc:.3f} | "
                f"Precision={self.precision:.3f} | Recall={self.recall:.3f} | "
                f"n={self.n_samples}"
            )
        return (
            f"{self.model_name} | RMSE={self.rmse:.3f} | "
            f"MAE={self.mae:.3f} | R²={self.r_squared:.3f} | "
            f"n={self.n_samples}"
        )


# ── Abstract Base ─────────────────────────────────────────────────────────────

class BaseForecaster(abc.ABC):
    """Abstract base class for AMIS species distribution forecasters.

    Parameters
    ----------
    task : str, optional
        Modelling task: ``"classification"`` (presence/absence)
        or ``"regression"`` (CPUE abundance). Defaults to ``"classification"``.
    random_state : int, optional
        Random seed for reproducibility. Reads from config by default.
    """

    def __init__(
        self,
        task: str = "classification",
        random_state: int | None = None,
    ) -> None:
        if task not in ("classification", "regression"):
            raise ValueError(
                f"task must be 'classification' or 'regression', got '{task}'."
            )
        self.task = task
        self.random_state = random_state or settings.models.random_state
        self._model: Any = None
        self._feature_names: list[str] = []
        self._is_fitted: bool = False
        logger.debug(
            f"{self.__class__.__name__} initialised "
            f"(task={task}, random_state={self.random_state})."
        )

    @property
    def name(self) -> str:
        """Human-readable model name."""
        return self.__class__.__name__

    @property
    def is_fitted(self) -> bool:
        """Whether the model has been trained."""
        return self._is_fitted

    @abc.abstractmethod
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        **kwargs: Any,
    ) -> "BaseForecaster":
        """Train the model on the provided feature matrix and labels.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (n_samples × n_features).
        y : pd.Series
            Target variable (presence/absence or CPUE).
        **kwargs : Any
            Model-specific keyword arguments (e.g. eval set for XGBoost).

        Returns
        -------
        BaseForecaster
            Self, for method chaining.
        """

    @abc.abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate predictions for new observations.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (n_samples × n_features).

        Returns
        -------
        np.ndarray
            Predicted values. For classification: class labels.
            For regression: CPUE values.

        Raises
        ------
        RuntimeError
            If the model has not been trained yet.
        """

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Generate class probability estimates (classification only).

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.

        Returns
        -------
        np.ndarray
            Probability estimates, shape (n_samples, 2).

        Raises
        ------
        NotImplementedError
            If the model does not support probability estimates or
            is not a classification model.
        """
        raise NotImplementedError(
            f"{self.name} does not implement predict_proba(). "
            "Override this method in the subclass."
        )

    @abc.abstractmethod
    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> EvaluationMetrics:
        """Evaluate model performance on a hold-out test set.

        Parameters
        ----------
        X_test : pd.DataFrame
            Test feature matrix.
        y_test : pd.Series
            True target values.

        Returns
        -------
        EvaluationMetrics
            Computed metrics appropriate to the model task.
        """

    def get_feature_importances(self) -> pd.Series:
        """Return feature importances as a named Series.

        Returns
        -------
        pd.Series
            Feature importances indexed by feature name,
            sorted descending.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        NotImplementedError
            If the model does not expose feature importances.
        """
        if not self._is_fitted:
            raise RuntimeError(
                f"{self.name} must be fitted before calling get_feature_importances()."
            )
        raise NotImplementedError(
            f"{self.name} does not implement get_feature_importances(). "
            "Override this method in the subclass."
        )

    def save(self, path: Path) -> None:
        """Serialise the trained model to disk.

        Parameters
        ----------
        path : Path
            File path. Typically ``models/<name>.joblib``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.
        """
        import joblib

        if not self._is_fitted:
            raise RuntimeError(f"{self.name} must be fitted before saving.")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, path)
        logger.info(f"{self.name} saved to {path}.")

    def load(self, path: Path) -> "BaseForecaster":
        """Load a serialised model from disk.

        Parameters
        ----------
        path : Path
            Path to the saved model file.

        Returns
        -------
        BaseForecaster
            Self, with model loaded.
        """
        import joblib

        self._model = joblib.load(path)
        self._is_fitted = True
        logger.info(f"{self.name} loaded from {path}.")
        return self

    def _check_fitted(self) -> None:
        """Raise RuntimeError if the model has not been trained."""
        if not self._is_fitted:
            raise RuntimeError(
                f"{self.name} has not been fitted yet. Call fit() first."
            )

    def __repr__(self) -> str:
        fitted = "fitted" if self._is_fitted else "unfitted"
        return f"<{self.name} task='{self.task}' {fitted}>"
