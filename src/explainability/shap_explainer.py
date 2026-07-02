"""
src.explainability.shap_explainer
===================================
SHAP-based model interpretation for AMIS species distribution models.

Provides global and local explanations compatible with all
:class:`~src.models.base.BaseForecaster` implementations.

- **Global explanations**: Feature importance across the full dataset.
- **Local explanations**: Per-prediction contribution of each feature.

Scientists should be able to understand not only *what* the model
predicted, but *why* — which environmental variables drove the forecast.

Notes
-----
Requires the ``shap`` package (included in requirements.txt).
Phase 4 will integrate this with live model predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger


# ── Result Types ──────────────────────────────────────────────────────────────

@dataclass
class GlobalExplanation:
    """Global SHAP feature importance across the full dataset.

    Attributes
    ----------
    shap_values : np.ndarray
        SHAP value matrix, shape (n_samples, n_features).
    feature_names : list[str]
        Feature names corresponding to columns of ``shap_values``.
    mean_abs_shap : pd.Series
        Mean absolute SHAP value per feature, sorted descending.
    base_value : float
        Model's expected prediction value (SHAP baseline).
    n_samples : int
        Number of samples used for explanation.
    """
    shap_values: np.ndarray
    feature_names: list[str]
    mean_abs_shap: pd.Series
    base_value: float
    n_samples: int


@dataclass
class LocalExplanation:
    """SHAP explanation for a single prediction.

    Attributes
    ----------
    shap_values : np.ndarray
        Per-feature SHAP contributions for one sample (1-D array).
    feature_names : list[str]
        Feature names.
    feature_values : dict[str, float]
        Actual feature values for the explained sample.
    base_value : float
        Model's expected prediction value.
    predicted_value : float
        The model's actual output for this sample.
    contributions : pd.Series
        Signed SHAP contributions sorted by absolute magnitude.
    """
    shap_values: np.ndarray
    feature_names: list[str]
    feature_values: dict[str, float]
    base_value: float
    predicted_value: float
    contributions: pd.Series

    def top_drivers(self, n: int = 5) -> pd.Series:
        """Return the top N features by absolute SHAP contribution.

        Parameters
        ----------
        n : int, optional
            Number of top features to return. Defaults to 5.

        Returns
        -------
        pd.Series
            Top drivers sorted by absolute SHAP value.
        """
        return self.contributions.reindex(
            self.contributions.abs().nlargest(n).index
        )


# ── Explainer ─────────────────────────────────────────────────────────────────

class SHAPExplainer:
    """SHAP-based model interpreter for AMIS forecasters.

    Automatically selects the appropriate SHAP explainer type
    based on the underlying model class:
    - Tree-based models (RF, XGBoost): ``shap.TreeExplainer``
    - Linear models: ``shap.LinearExplainer``
    - Fallback: ``shap.KernelExplainer``

    Parameters
    ----------
    model : BaseForecaster
        A fitted AMIS forecaster model.
    background_data : pd.DataFrame | None, optional
        Background dataset for KernelExplainer. Required only if
        the model is not tree-based.

    Raises
    ------
    RuntimeError
        If the model has not been fitted.
    """

    def __init__(
        self,
        model: Any,  # BaseForecaster — avoid circular import
        background_data: pd.DataFrame | None = None,
    ) -> None:
        if not model.is_fitted:
            raise RuntimeError(
                "Model must be fitted before creating a SHAPExplainer."
            )
        self._model = model
        self._background = background_data
        self._explainer: Any = None
        self._feature_names: list[str] = model._feature_names
        logger.debug(
            f"SHAPExplainer initialised for {model.name} "
            f"({len(self._feature_names)} features)."
        )

    def _get_explainer(self) -> Any:
        """Lazily initialise the SHAP explainer.

        Returns
        -------
        shap.TreeExplainer | shap.KernelExplainer
            The appropriate explainer for the underlying model.
        """
        if self._explainer is not None:
            return self._explainer

        try:
            import shap
        except ImportError as exc:
            raise ImportError(
                "SHAP is required for explainability. "
                "Install with: pip install shap"
            ) from exc

        underlying = self._model._model
        model_type = type(underlying).__name__

        if "Forest" in model_type or "XGB" in model_type or "Booster" in model_type:
            logger.debug(f"Using shap.TreeExplainer for {model_type}.")
            self._explainer = shap.TreeExplainer(underlying)
        elif self._background is not None:
            logger.debug("Using shap.KernelExplainer (non-tree model).")
            self._explainer = shap.KernelExplainer(
                underlying.predict_proba
                if self._model.task == "classification"
                else underlying.predict,
                shap.sample(self._background, 100),
            )
        else:
            raise RuntimeError(
                "Cannot create KernelExplainer without background_data. "
                "Pass background_data when constructing SHAPExplainer."
            )

        return self._explainer

    def explain_global(
        self,
        X: pd.DataFrame,
        max_samples: int = 500,
    ) -> GlobalExplanation:
        """Compute global SHAP feature importance.

        Parameters
        ----------
        X : pd.DataFrame
            Dataset to explain (can be test set or full dataset).
        max_samples : int, optional
            Maximum number of samples to explain (for performance).
            Defaults to 500.

        Returns
        -------
        GlobalExplanation
            Global SHAP values and mean absolute importance.
        """
        logger.info(
            f"Computing global SHAP explanation for {min(len(X), max_samples)} samples."
        )
        X_sample = X.head(max_samples)
        explainer = self._get_explainer()
        raw = explainer.shap_values(X_sample)

        # For classifiers, raw may be a list [class0_vals, class1_vals]
        if isinstance(raw, list):
            shap_vals = raw[1]  # positive class
        else:
            shap_vals = raw

        mean_abs = pd.Series(
            np.abs(shap_vals).mean(axis=0),
            index=X_sample.columns,
            name="mean_abs_shap",
        ).sort_values(ascending=False)

        base_value = float(
            explainer.expected_value[1]
            if isinstance(explainer.expected_value, (list, np.ndarray))
            else explainer.expected_value
        )

        logger.info("Global SHAP explanation complete.")
        return GlobalExplanation(
            shap_values=shap_vals,
            feature_names=list(X_sample.columns),
            mean_abs_shap=mean_abs,
            base_value=base_value,
            n_samples=len(X_sample),
        )

    def explain_local(
        self,
        X_row: pd.DataFrame,
        predicted_value: float | None = None,
    ) -> LocalExplanation:
        """Compute SHAP explanation for a single prediction.

        Parameters
        ----------
        X_row : pd.DataFrame
            Single-row feature DataFrame.
        predicted_value : float | None, optional
            The model's prediction for this sample. If ``None``,
            it is computed automatically.

        Returns
        -------
        LocalExplanation
            Per-feature SHAP contributions for the prediction.
        """
        logger.debug("Computing local SHAP explanation for one sample.")
        if len(X_row) != 1:
            raise ValueError(
                f"explain_local() expects a single-row DataFrame. "
                f"Got {len(X_row)} rows."
            )

        explainer = self._get_explainer()
        raw = explainer.shap_values(X_row)

        if isinstance(raw, list):
            shap_vals = raw[1][0]
        else:
            shap_vals = raw[0]

        base_value = float(
            explainer.expected_value[1]
            if isinstance(explainer.expected_value, (list, np.ndarray))
            else explainer.expected_value
        )

        if predicted_value is None:
            predicted_value = float(self._model.predict(X_row)[0])

        contributions = pd.Series(
            shap_vals,
            index=X_row.columns,
            name="shap_contribution",
        ).reindex(pd.Series(np.abs(shap_vals), index=X_row.columns).sort_values(ascending=False).index)

        return LocalExplanation(
            shap_values=shap_vals,
            feature_names=list(X_row.columns),
            feature_values=X_row.iloc[0].to_dict(),
            base_value=base_value,
            predicted_value=predicted_value,
            contributions=contributions,
        )
