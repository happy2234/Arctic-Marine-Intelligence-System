"""
src.models.xgboost_model
=========================
XGBoost implementation of the AMIS species distribution forecaster.

Uses XGBoost's native sklearn-compatible API.
Supports early stopping, custom eval metrics, and GPU acceleration
(``tree_method="gpu_hist"`` — set in config when available).

Notes
-----
Phase 2 will implement ``fit()`` with real training data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.models.base import BaseForecaster, EvaluationMetrics
from src.utils.config import settings


class XGBForecaster(BaseForecaster):
    """XGBoost species distribution forecaster.

    Parameters
    ----------
    task : str, optional
        ``"classification"`` or ``"regression"``.
        Defaults to ``"classification"``.
    n_estimators : int | None, optional
        Number of boosting rounds.
    max_depth : int | None, optional
        Maximum tree depth.
    learning_rate : float | None, optional
        Shrinkage step size.
    random_state : int | None, optional
        Random seed.
    """

    def __init__(
        self,
        task: str = "classification",
        n_estimators: int | None = None,
        max_depth: int | None = None,
        learning_rate: float | None = None,
        random_state: int | None = None,
    ) -> None:
        super().__init__(task=task, random_state=random_state)
        cfg = settings.models.xgboost
        self.n_estimators = n_estimators or cfg.n_estimators
        self.max_depth = max_depth or cfg.max_depth
        self.learning_rate = learning_rate or cfg.learning_rate
        logger.debug(
            f"XGBForecaster configured: n_estimators={self.n_estimators}, "
            f"lr={self.learning_rate}, max_depth={self.max_depth}"
        )

    @property
    def name(self) -> str:
        return "XGBoostForecaster"

    def _build_model(self) -> Any:
        """Instantiate the underlying XGBoost model object.

        Returns
        -------
        XGBClassifier | XGBRegressor
            Configured XGBoost estimator.
        """
        cfg = settings.models.xgboost
        common_params = dict(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=cfg.subsample,
            colsample_bytree=cfg.colsample_bytree,
            n_jobs=cfg.n_jobs,
            tree_method=cfg.tree_method,
            random_state=self.random_state,
            verbosity=0,
        )
        if self.task == "classification":
            from xgboost import XGBClassifier
            return XGBClassifier(
                use_label_encoder=False,
                eval_metric="logloss",
                **common_params,
            )
        else:
            from xgboost import XGBRegressor
            return XGBRegressor(eval_metric="rmse", **common_params)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_set: list[tuple] | None = None,
        early_stopping_rounds: int | None = 20,
        **kwargs: Any,
    ) -> "XGBForecaster":
        """Train the XGBoost model.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.
        y : pd.Series
            Target variable.
        eval_set : list[tuple] | None, optional
            List of ``(X_val, y_val)`` tuples for early stopping.
        early_stopping_rounds : int | None, optional
            Early stopping patience. Defaults to 20.

        Returns
        -------
        XGBForecaster
            Self.
        """
        logger.info(
            f"Training XGBForecaster on {X.shape[0]} samples × "
            f"{X.shape[1]} features."
        )
        self._feature_names = list(X.columns)
        self._model = self._build_model()

        fit_params: dict[str, Any] = {}
        if eval_set is not None:
            fit_params["eval_set"] = eval_set
            fit_params["early_stopping_rounds"] = early_stopping_rounds
            fit_params["verbose"] = False

        self._model.fit(X, y, **fit_params)
        self._is_fitted = True
        logger.info("XGBForecaster training complete.")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return self._model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        if self.task != "classification":
            raise RuntimeError("predict_proba() requires task='classification'.")
        return self._model.predict_proba(X)

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> EvaluationMetrics:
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
        """Return XGBoost feature importances (``weight`` by default).

        Returns
        -------
        pd.Series
            Feature importances sorted descending.
        """
        self._check_fitted()
        raw = self._model.get_booster().get_fscore()
        importances = pd.Series(raw, name="importance").sort_values(ascending=False)
        return importances
