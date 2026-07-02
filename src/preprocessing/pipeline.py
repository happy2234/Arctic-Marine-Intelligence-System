"""
src.preprocessing.pipeline
============================
Data preprocessing pipeline for AMIS.

Provides a modular, composable pipeline for cleaning, normalizing,
and spatially resampling scientific datasets before feature engineering
or model training.

Notes
-----
Implementation of concrete steps is planned for Phase 2.
The interfaces are defined here to allow other modules to depend on them.
"""

from __future__ import annotations

import abc
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from loguru import logger


# ── Step Protocol ─────────────────────────────────────────────────────────────

@runtime_checkable
class PipelineStep(Protocol):
    """Protocol defining the interface for a single pipeline step.

    Any callable object with a ``transform`` method satisfies this protocol.
    """

    @property
    def name(self) -> str:
        """Unique step identifier."""
        ...

    def transform(self, data: Any) -> Any:
        """Apply this step's transformation to the input data.

        Parameters
        ----------
        data : Any
            Input data (DataFrame, Dataset, or ndarray).

        Returns
        -------
        Any
            Transformed data of the same type as input.
        """
        ...


# ── Base Step ─────────────────────────────────────────────────────────────────

class BaseStep(abc.ABC):
    """Abstract base class for a preprocessing pipeline step.

    Parameters
    ----------
    name : str
        Human-readable step name used in logging.
    """

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def name(self) -> str:
        """Step name."""
        return self._name

    @abc.abstractmethod
    def transform(self, data: Any) -> Any:
        """Transform the data.

        Parameters
        ----------
        data : Any
            Input data.

        Returns
        -------
        Any
            Transformed data.
        """

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name='{self.name}'>"


# ── Concrete Steps (stubs) ────────────────────────────────────────────────────

class DropNullsStep(BaseStep):
    """Remove rows with null values from a DataFrame.

    Parameters
    ----------
    subset : list[str] | None, optional
        Columns to consider. If ``None``, all columns are checked.
    threshold : float, optional
        Maximum fraction of nulls permitted per row. Defaults to 0.0
        (drop any row with at least one null).
    """

    def __init__(
        self,
        subset: list[str] | None = None,
        threshold: float = 0.0,
    ) -> None:
        super().__init__(name="drop_nulls")
        self.subset = subset
        self.threshold = threshold

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Drop null-containing rows.

        Parameters
        ----------
        data : pd.DataFrame
            Input DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with null rows removed.
        """
        before = len(data)
        result = data.dropna(subset=self.subset)
        dropped = before - len(result)
        if dropped > 0:
            logger.debug(f"DropNullsStep: removed {dropped} rows with nulls.")
        return result


class ClipOutliersStep(BaseStep):
    """Clip values outside a valid physical range.

    Parameters
    ----------
    variable_bounds : dict[str, tuple[float, float]]
        Mapping from column name to ``(min_value, max_value)`` bounds.
    """

    def __init__(self, variable_bounds: dict[str, tuple[float, float]]) -> None:
        super().__init__(name="clip_outliers")
        self.variable_bounds = variable_bounds

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clip outliers in specified columns.

        Parameters
        ----------
        data : pd.DataFrame
            Input DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with clipped values.
        """
        result = data.copy()
        for col, (lo, hi) in self.variable_bounds.items():
            if col in result.columns:
                clipped = result[col].clip(lower=lo, upper=hi)
                n_clipped = (result[col] != clipped).sum()
                if n_clipped > 0:
                    logger.debug(
                        f"ClipOutliersStep: clipped {n_clipped} values in '{col}' "
                        f"to [{lo}, {hi}]."
                    )
                result[col] = clipped
        return result


class SpatialSubsetStep(BaseStep):
    """Subset a dataset to the Arctic study domain.

    Parameters
    ----------
    lat_col : str, optional
        Name of the latitude column. Defaults to ``"latitude"``.
    lon_col : str, optional
        Name of the longitude column. Defaults to ``"longitude"``.
    lat_min : float, optional
        Minimum latitude. Defaults to 55°N.
    lat_max : float, optional
        Maximum latitude. Defaults to 90°N.
    """

    def __init__(
        self,
        lat_col: str = "latitude",
        lon_col: str = "longitude",
        lat_min: float = 55.0,
        lat_max: float = 90.0,
    ) -> None:
        super().__init__(name="spatial_subset")
        self.lat_col = lat_col
        self.lon_col = lon_col
        self.lat_min = lat_min
        self.lat_max = lat_max

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Subset rows to the Arctic latitude band.

        Parameters
        ----------
        data : pd.DataFrame
            Input DataFrame with lat/lon columns.

        Returns
        -------
        pd.DataFrame
            Spatially filtered DataFrame.
        """
        before = len(data)
        mask = (data[self.lat_col] >= self.lat_min) & (data[self.lat_col] <= self.lat_max)
        result = data.loc[mask].reset_index(drop=True)
        logger.debug(
            f"SpatialSubsetStep: retained {len(result)}/{before} rows "
            f"within lat [{self.lat_min}, {self.lat_max}]."
        )
        return result


# ── Pipeline Orchestrator ─────────────────────────────────────────────────────

class PreprocessingPipeline:
    """Sequential preprocessing pipeline for AMIS datasets.

    Steps are applied in order. Each step receives the output of
    the previous step.

    Parameters
    ----------
    steps : list[BaseStep], optional
        Ordered list of preprocessing steps.

    Examples
    --------
    >>> pipeline = PreprocessingPipeline(steps=[
    ...     DropNullsStep(),
    ...     SpatialSubsetStep(),
    ... ])
    >>> cleaned_df = pipeline.run(raw_df)
    """

    def __init__(self, steps: list[BaseStep] | None = None) -> None:
        self.steps: list[BaseStep] = steps or []

    def add_step(self, step: BaseStep) -> "PreprocessingPipeline":
        """Append a step to the pipeline (supports chaining).

        Parameters
        ----------
        step : BaseStep
            Step to add.

        Returns
        -------
        PreprocessingPipeline
            Self, for method chaining.
        """
        self.steps.append(step)
        return self

    def run(self, data: Any) -> Any:
        """Execute all pipeline steps in order.

        Parameters
        ----------
        data : Any
            Input data (typically a ``pd.DataFrame``).

        Returns
        -------
        Any
            Data after all transformations have been applied.
        """
        logger.info(
            f"Running preprocessing pipeline with {len(self.steps)} steps."
        )
        result = data
        for step in self.steps:
            logger.debug(f"Applying step: {step.name}")
            result = step.transform(result)
        logger.info("Preprocessing pipeline complete.")
        return result

    def __repr__(self) -> str:
        step_names = " → ".join(s.name for s in self.steps)
        return f"<PreprocessingPipeline [{step_names}]>"


# ── Default Arctic Pipeline ───────────────────────────────────────────────────

def build_default_pipeline() -> PreprocessingPipeline:
    """Build the default AMIS preprocessing pipeline.

    Returns
    -------
    PreprocessingPipeline
        Pipeline with standard cleaning and Arctic spatial subset steps.
    """
    from src.utils.config import settings

    sst_range = settings.variables.sst.valid_range
    anom_range = settings.variables.sst_anomaly.valid_range

    return PreprocessingPipeline(steps=[
        DropNullsStep(subset=["latitude", "longitude", "sst"]),
        ClipOutliersStep(variable_bounds={
            "sst": (sst_range[0], sst_range[1]),
            "sst_anomaly": (anom_range[0], anom_range[1]),
            "ice_concentration": (0.0, 100.0),
        }),
        SpatialSubsetStep(
            lat_min=settings.domain.bbox.lat_min,
            lat_max=settings.domain.bbox.lat_max,
        ),
    ])
