"""
src.models.random_forest
=========================
Random Forest implementation of the AMIS species distribution forecaster.

Uses scikit-learn's ``RandomForestClassifier`` (presence/absence) and
``RandomForestRegressor`` (CPUE abundance). Hyperparameters are read
from ``config/settings.yaml``.

Notes
-----
Phase 2 will implement ``fit()`` with real data.
``predict()`` and ``evaluate()`` stubs are present for interface testing.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.models.base import BaseForecaster, EvaluationMetrics
from src.utils.config import settings


class RFForecaster(BaseForecaster):
    """Random Forest species distribution forecaster.

    Wraps ``sklearn.ensemble.RandomForestClassifier`` or
    ``RandomForestRegressor`` depending on the ``task`` argument.

    Parameters
    ----------
    task : str, optional
        ``"classification"`` or ``"regression"``.
        Defaults to ``"classification"``.
    n_estimators : int, optional
        Number of trees. Reads from config if not specified.
    max_depth : int | None, optional
        Maximum tree depth. Reads from config if not specified.
    random_state : int | None, optional
        Random seed. Reads from config if not specified.
    """

    def __init__(
        self,
        task: str = "classification",
        n_estimators: int | None = None,
        max_depth: int | None = None,
        random_state: int | None = None,
    ) -> None:
        super().__init__(task=task, random_state=random_state)
        cfg = settings.models.random_forest
        self.n_estimators = n_estimators or cfg.n_estimators
        self.max_depth = max_depth or cfg.max_depth
        logger.debug(
            f"RFForecaster configured: n_estimators={self.n_estimators}, "
            f"max_depth={self.max_depth}, task={self.task}"
        )

    @property
    def name(self) -> str:
        return "RandomForestForecaster"

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        **kwargs: Any,
    ) -> "RFForecaster":
        """Train the Random Forest model.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.
        y : pd.Series
            Target labels (presence/absence) or CPUE values.

        Returns
        -------
        RFForecaster
            Self.
        """
        logger.info(
            f"Training RFForecaster on {X.shape[0]} samples × "
            f"{X.shape[1]} features."
        )
        self._feature_names = list(X.columns)

        if self.task == "classification":
            from sklearn.ensemble import RandomForestClassifier
            self._model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_split=settings.models.random_forest.min_samples_split,
                min_samples_leaf=settings.models.random_forest.min_samples_leaf,
                n_jobs=settings.models.random_forest.n_jobs,
                random_state=self.random_state,
            )
        else:
            from sklearn.ensemble import RandomForestRegressor
            self._model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_split=settings.models.random_forest.min_samples_split,
                min_samples_leaf=settings.models.random_forest.min_samples_leaf,
                n_jobs=settings.models.random_forest.n_jobs,
                random_state=self.random_state,
            )

        self._model.fit(X, y)
        self._is_fitted = True
        logger.info(f"RFForecaster training complete.")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate predictions.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.

        Returns
        -------
        np.ndarray
            Predicted class labels or CPUE values.
        """
        self._check_fitted()
        return self._model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Generate class probability estimates.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.

        Returns
        -------
        np.ndarray
            Probability array of shape (n_samples, 2).

        Raises
        ------
        RuntimeError
            If ``task != "classification"``.
        """
        self._check_fitted()
        if self.task != "classification":
            raise RuntimeError(
                "predict_proba() is only available for classification models."
            )
        return self._model.predict_proba(X)

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> EvaluationMetrics:
        """Evaluate model on a hold-out test set.

        Parameters
        ----------
        X_test : pd.DataFrame
            Test features.
        y_test : pd.Series
            True labels.

        Returns
        -------
        EvaluationMetrics
            Classification or regression metrics.
        """
        self._check_fitted()
        y_pred = self.predict(X_test)
        n = len(y_test)

        if self.task == "classification":
            from sklearn.metrics import precision_score, recall_score, roc_auc_score
            y_proba = self.predict_proba(X_test)[:, 1]
            return EvaluationMetrics(
                roc_auc=float(roc_auc_score(y_test, y_proba)),
                precision=float(precision_score(y_test, y_pred, zero_division=0)),
                recall=float(recall_score(y_test, y_pred, zero_division=0)),
                n_samples=n,
                model_name=self.name,
                task=self.task,
            )
        else:
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
            return EvaluationMetrics(
                rmse=float(np.sqrt(mean_squared_error(y_test, y_pred))),
                mae=float(mean_absolute_error(y_test, y_pred)),
                r_squared=float(r2_score(y_test, y_pred)),
                n_samples=n,
                model_name=self.name,
                task=self.task,
            )

    def get_feature_importances(self) -> pd.Series:
        """Return feature importances from the Random Forest.

        Returns
        -------
        pd.Series
            Impurity-based feature importances, sorted descending.
        """
        self._check_fitted()
        importances = pd.Series(
            self._model.feature_importances_,
            index=self._feature_names,
            name="importance",
        ).sort_values(ascending=False)
        return importances
