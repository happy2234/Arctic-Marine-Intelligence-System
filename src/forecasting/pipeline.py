"""
src.forecasting.pipeline
=========================
Forecast pipeline orchestrator for AMIS.

The :class:`ForecastPipeline` integrates data loading, preprocessing,
feature engineering, model training, evaluation, and explanation
into a single coherent workflow. This is the primary entry point
for running an end-to-end species distribution forecast.

Typical workflow
----------------
1. Load and preprocess survey + climate data
2. Build feature matrix
3. Train or load a model
4. Evaluate on hold-out test set
5. Generate SHAP explanations
6. Produce forecast maps for a future year

Notes
-----
Full orchestration implemented in Phase 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.models.base import BaseForecaster, EvaluationMetrics
from src.utils.config import settings, resolve_path


# ── Pipeline Result ────────────────────────────────────────────────────────────

@dataclass
class ForecastResult:
    """Complete output of a :class:`ForecastPipeline` run.

    Attributes
    ----------
    model_name : str
        Name of the model used.
    species_code : int | None
        AFSC species code.
    species_name : str
        Species common name.
    forecast_year : int
        Year of the forecast.
    metrics : EvaluationMetrics
        Test set evaluation metrics.
    forecast_grid : pd.DataFrame
        Predicted distribution grid with columns: latitude,
        longitude, probability, cpue_predicted.
    feature_importances : pd.Series
        Model feature importances.
    shap_global : Any | None
        GlobalExplanation object, or None if not computed.
    """
    model_name: str
    species_code: int | None
    species_name: str
    forecast_year: int
    metrics: EvaluationMetrics
    forecast_grid: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            columns=["latitude", "longitude", "probability", "cpue_predicted"]
        )
    )
    feature_importances: pd.Series = field(default_factory=pd.Series)
    shap_global: Any = None

    def summary(self) -> str:
        """Return a research-ready text summary of the forecast run."""
        lines = [
            f"AMIS Forecast Summary",
            f"======================",
            f"Species:       {self.species_name}",
            f"Forecast year: {self.forecast_year}",
            f"Model:         {self.model_name}",
            f"Performance:   {self.metrics.summary()}",
        ]
        if not self.forecast_grid.empty:
            lines.append(
                f"Forecast grid: {len(self.forecast_grid)} cells"
            )
        return "\n".join(lines)


# ── Pipeline ───────────────────────────────────────────────────────────────────

class ForecastPipeline:
    """End-to-end species distribution forecast pipeline.

    Orchestrates data loading, preprocessing, feature engineering,
    model training, evaluation, and forecast generation.

    Parameters
    ----------
    model : BaseForecaster
        Configured (but not yet fitted) forecaster.
    species_code : int | None, optional
        AFSC species code to model. If ``None``, all species are used.
    survey_region : str, optional
        Survey region. Defaults to ``"EBS"``.
    year_range : tuple[int, int], optional
        Training data year range. Defaults to config default.
    forecast_year : int, optional
        Year to forecast. Defaults to config default.
    explain : bool, optional
        Whether to compute SHAP explanations after training.
        Defaults to ``True``.
    """

    def __init__(
        self,
        model: BaseForecaster,
        species_code: int | None = None,
        survey_region: str = "EBS",
        year_range: tuple[int, int] | None = None,
        forecast_year: int | None = None,
        explain: bool = True,
    ) -> None:
        self.model = model
        self.species_code = species_code
        self.survey_region = survey_region
        self.year_range = year_range or tuple(settings.analysis.default_year_range)
        self.forecast_year = forecast_year or settings.analysis.default_forecast_year
        self.explain = explain
        logger.info(
            f"ForecastPipeline initialised: model={model.name}, "
            f"species={species_code}, region={survey_region}, "
            f"years={self.year_range}, forecast={self.forecast_year}"
        )

    def run(self) -> ForecastResult:
        """Execute the full pipeline.

        Returns
        -------
        ForecastResult
            Complete forecast output including metrics and distribution grid.

        Raises
        ------
        NotImplementedError
            Data ingestion not yet available (Phase 4).
        """
        logger.warning(
            "ForecastPipeline.run() requires data ingestion from Phase 2/3. "
            "Returning placeholder ForecastResult."
        )
        return ForecastResult(
            model_name=self.model.name,
            species_code=self.species_code,
            species_name="(data not yet loaded)",
            forecast_year=self.forecast_year,
            metrics=EvaluationMetrics(
                model_name=self.model.name,
                task=self.model.task,
            ),
        )

    def load_and_preprocess(self) -> pd.DataFrame:
        """Load and preprocess training data.

        Returns
        -------
        pd.DataFrame
            Preprocessed feature matrix ready for model training.

        Raises
        ------
        NotImplementedError
            Pending Phase 2 data ingestion.
        """
        raise NotImplementedError("Data loading implemented in Phase 2.")

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ForecastPipeline":
        """Train the model on prepared training data.

        Parameters
        ----------
        X_train : pd.DataFrame
            Training features.
        y_train : pd.Series
            Training labels.

        Returns
        -------
        ForecastPipeline
            Self.
        """
        logger.info("Training model...")
        self.model.fit(X_train, y_train)
        return self

    def forecast(self, X_future: pd.DataFrame) -> pd.DataFrame:
        """Generate a spatial forecast for a future year.

        Parameters
        ----------
        X_future : pd.DataFrame
            Feature matrix for the forecast grid.

        Returns
        -------
        pd.DataFrame
            Forecast grid with probability and CPUE predictions.
        """
        self.model._check_fitted()
        logger.info(f"Generating forecast for year {self.forecast_year}.")
        proba = self.model.predict_proba(X_future)[:, 1]
        cpue = self.model.predict(X_future)
        result = X_future[["latitude", "longitude"]].copy()
        result["probability"] = proba
        result["cpue_predicted"] = cpue
        return result
