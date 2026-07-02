"""
src.features.engineer
======================
Feature engineering for AMIS species distribution models.

Transforms cleaned observational data into model-ready feature
matrices. Includes temperature anomaly derivation, sea ice indices,
temporal encodings, and lag features.

Notes
-----
The anomaly calculation requires a pre-computed climatology.
Phase 2 will load the 1991–2020 WMO standard normal from processed data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.config import settings


# ── Individual Feature Functions ──────────────────────────────────────────────

def add_temporal_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add year, month, and cyclical time encodings.

    Cyclical encoding converts month to (sin, cos) pair to preserve
    the circular nature of the seasonal cycle in the feature space.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with a datetime column.
    date_col : str, optional
        Name of the date column. Defaults to ``"date"``.

    Returns
    -------
    pd.DataFrame
        DataFrame with added columns: ``year``, ``month``,
        ``month_sin``, ``month_cos``.
    """
    result = df.copy()
    dates = pd.to_datetime(result[date_col])
    result["year"] = dates.dt.year
    result["month"] = dates.dt.month
    # Cyclical encoding: preserves continuity across Dec→Jan boundary
    result["month_sin"] = np.sin(2 * np.pi * result["month"] / 12)
    result["month_cos"] = np.cos(2 * np.pi * result["month"] / 12)
    logger.debug(f"Added temporal features from column '{date_col}'.")
    return result


def add_sst_anomaly(
    df: pd.DataFrame,
    sst_col: str = "sst",
    climatology: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute SST anomaly relative to a monthly climatology.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with SST and month columns.
    sst_col : str, optional
        Name of the SST column. Defaults to ``"sst"``.
    climatology : pd.DataFrame | None, optional
        Monthly mean SST climatology with columns ``month``
        and ``sst_mean``. If ``None``, uses the dataset mean
        as a temporary baseline (Phase 2 will provide the proper
        1991–2020 climatology).

    Returns
    -------
    pd.DataFrame
        DataFrame with added column ``sst_anomaly``.

    Warns
    -----
    Uses dataset mean if no climatology is provided — not scientifically
    valid for published results.
    """
    result = df.copy()

    if climatology is not None:
        clim = climatology.set_index("month")["sst_mean"]
        result["sst_anomaly"] = result.apply(
            lambda row: row[sst_col] - clim.get(row["month"], np.nan), axis=1
        )
        logger.debug("SST anomaly computed from provided climatology.")
    else:
        logger.warning(
            "No climatology provided. Using dataset mean as baseline — "
            "not suitable for published results. Phase 2 will load the "
            "1991–2020 WMO normal."
        )
        result["sst_anomaly"] = result[sst_col] - result[sst_col].mean()

    return result


def add_lag_features(
    df: pd.DataFrame,
    column: str = "sst",
    lags: list[int] | None = None,
    sort_by: list[str] | None = None,
) -> pd.DataFrame:
    """Add lagged versions of a variable as features.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    column : str, optional
        Column to lag. Defaults to ``"sst"``.
    lags : list[int] | None, optional
        Lag values in months. Defaults to ``[1, 3, 6]``.
    sort_by : list[str] | None, optional
        Columns to sort by before lagging (typically ``["date"]``).

    Returns
    -------
    pd.DataFrame
        DataFrame with added columns ``{column}_lag_{n}`` for each lag.
    """
    if lags is None:
        lags = [1, 3, 6]

    result = df.copy()
    if sort_by:
        result = result.sort_values(sort_by).reset_index(drop=True)

    for lag in lags:
        result[f"{column}_lag_{lag}"] = result[column].shift(lag)
        logger.debug(f"Added lag feature '{column}_lag_{lag}'.")

    return result


def add_ice_binary(
    df: pd.DataFrame,
    ice_col: str = "ice_concentration",
    threshold_pct: float = 15.0,
) -> pd.DataFrame:
    """Add binary sea ice presence indicator.

    The 15% concentration threshold is the operational standard
    used by NSIDC to define the sea ice edge.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with ice concentration column.
    ice_col : str, optional
        Name of the ice concentration column (%). Defaults to
        ``"ice_concentration"``.
    threshold_pct : float, optional
        Concentration threshold (%). Defaults to 15.0.

    Returns
    -------
    pd.DataFrame
        DataFrame with added column ``ice_present`` (0 or 1).
    """
    result = df.copy()
    result["ice_present"] = (result[ice_col] >= threshold_pct).astype(int)
    logger.debug(
        f"Ice binary added using {threshold_pct}% threshold "
        f"({result['ice_present'].sum()} ice-present records)."
    )
    return result


# ── Feature Engineering Pipeline ─────────────────────────────────────────────

class FeatureEngineer:
    """Orchestrates all feature engineering steps for model training.

    Parameters
    ----------
    feature_config : dict | None, optional
        Override feature configuration. If ``None``, reads from
        ``config/settings.yaml``.
    """

    def __init__(self, feature_config: dict[str, Any] | None = None) -> None:
        cfg = settings.features
        self.input_features: list[str] = list(cfg.input)
        self.target_presence: str = cfg.target_presence
        self.target_abundance: str = cfg.target_abundance
        logger.debug(
            f"FeatureEngineer initialised. "
            f"Input features ({len(self.input_features)}): "
            + ", ".join(self.input_features)
        )

    def build_feature_matrix(
        self,
        df: pd.DataFrame,
        climatology: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Build the complete feature matrix from cleaned data.

        Applies all feature engineering steps in sequence.

        Parameters
        ----------
        df : pd.DataFrame
            Cleaned, spatially subsetted observational data.
        climatology : pd.DataFrame | None, optional
            Monthly SST climatology for anomaly calculation.

        Returns
        -------
        pd.DataFrame
            Feature matrix with all input columns present.
        """
        logger.info(f"Building feature matrix from {len(df)} records.")

        df = add_temporal_features(df)
        df = add_sst_anomaly(df, climatology=climatology)
        df = add_lag_features(df, column="sst", lags=[1, 3, 6])
        df = add_ice_binary(df)

        # Select only the configured input features (drop intermediate cols)
        available = [f for f in self.input_features if f in df.columns]
        missing = set(self.input_features) - set(available)
        if missing:
            logger.warning(
                f"Missing expected features: {missing}. "
                "These will be excluded from the feature matrix."
            )

        logger.info(
            f"Feature matrix complete: {len(available)} features, "
            f"{len(df)} records."
        )
        return df

    def get_feature_names(self) -> list[str]:
        """Return the configured input feature names.

        Returns
        -------
        list[str]
            Feature names as defined in ``config/settings.yaml``.
        """
        return self.input_features.copy()
