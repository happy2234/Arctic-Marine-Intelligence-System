"""
src.fisheries.survey
=====================
NOAA AFSC Bottom Trawl Survey data processing.

Provides functions for loading, filtering, and spatially aggregating
AFSC groundfish survey data. The primary outputs are species-level
catch-per-unit-effort (CPUE) grids and presence/absence records
suitable for species distribution modelling.

Survey regions:
- EBS: Eastern Bering Sea (since 1982)
- NBS: Northern Bering Sea (since 2010)
- GOA: Gulf of Alaska (biennial)
- AI:  Aleutian Islands (biennial)

Notes
-----
Full data ingestion planned for Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.config import settings


# ── Result Types ──────────────────────────────────────────────────────────────

@dataclass
class SurveyFilterResult:
    """Result of filtering the survey dataset.

    Attributes
    ----------
    data : pd.DataFrame
        Filtered survey records.
    species_code : int | None
        AFSC species code used in the filter.
    survey_region : str
        Survey region code.
    year_range : tuple[int, int]
        Year range applied.
    n_hauls : int
        Number of haul records after filtering.
    total_cpue : float
        Sum of CPUE values (kg/km²) in the filtered set.
    """
    data: pd.DataFrame
    species_code: int | None
    survey_region: str
    year_range: tuple[int, int]
    n_hauls: int
    total_cpue: float


@dataclass
class DistributionResult:
    """Result of a species distribution aggregation.

    Attributes
    ----------
    grid_cpue : pd.DataFrame
        Gridded mean CPUE with columns lat, lon, cpue.
    centroid_lat : float
        Latitude of the CPUE-weighted centroid.
    centroid_lon : float
        Longitude of the CPUE-weighted centroid.
    northern_range_limit : float
        95th percentile latitude of species detections.
    """
    grid_cpue: pd.DataFrame
    centroid_lat: float
    centroid_lon: float
    northern_range_limit: float


# ── Survey Processing ─────────────────────────────────────────────────────────

def get_species_list() -> list[dict[str, Any]]:
    """Return the configured species catalog.

    Returns
    -------
    list[dict]
        List of species dictionaries from ``config/species.yaml``.
    """
    import yaml
    from src.utils.config import resolve_path

    species_path = resolve_path("config/species.yaml")
    with open(species_path, "r") as fh:
        catalog = yaml.safe_load(fh)
    return catalog.get("species", [])


def filter_survey(
    survey_df: pd.DataFrame,
    species_code: int | None = None,
    survey_region: str = "EBS",
    year_range: tuple[int, int] = (2000, 2023),
) -> SurveyFilterResult:
    """Filter the AFSC survey DataFrame by species, region, and year.

    Parameters
    ----------
    survey_df : pd.DataFrame
        Full AFSC survey DataFrame with columns: ``year``,
        ``survey``, ``species_code``, ``cpue_kg_km2``,
        ``latitude``, ``longitude``.
    species_code : int | None, optional
        AFSC species code. If ``None``, returns all species.
    survey_region : str, optional
        Survey region code. Defaults to ``"EBS"``.
    year_range : tuple[int, int], optional
        Inclusive year range to filter. Defaults to (2000, 2023).

    Returns
    -------
    SurveyFilterResult
        Filtered records and summary statistics.

    Notes
    -----
    Returns an empty SurveyFilterResult if ``survey_df`` is empty
    (expected during Phase 1 before data ingestion).
    """
    if survey_df is None or survey_df.empty:
        logger.warning(
            "filter_survey() called with empty DataFrame. "
            "Data ingestion not yet implemented (Phase 2)."
        )
        return SurveyFilterResult(
            data=pd.DataFrame(),
            species_code=species_code,
            survey_region=survey_region,
            year_range=year_range,
            n_hauls=0,
            total_cpue=0.0,
        )

    df = survey_df.copy()
    df = df[(df["year"] >= year_range[0]) & (df["year"] <= year_range[1])]
    df = df[df["survey"] == survey_region]

    if species_code is not None:
        df = df[df["species_code"] == species_code]

    df = df.reset_index(drop=True)
    logger.info(
        f"Survey filter: {len(df)} hauls | species={species_code} | "
        f"region={survey_region} | years={year_range}"
    )

    return SurveyFilterResult(
        data=df,
        species_code=species_code,
        survey_region=survey_region,
        year_range=year_range,
        n_hauls=len(df),
        total_cpue=float(df["cpue_kg_km2"].sum()) if "cpue_kg_km2" in df.columns else 0.0,
    )


def compute_distribution(
    filtered: SurveyFilterResult,
    grid_resolution_deg: float = 0.5,
) -> DistributionResult:
    """Compute a gridded species distribution from filtered survey data.

    Aggregates haul-level CPUE onto a regular lat/lon grid and
    computes the CPUE-weighted distribution centroid.

    Parameters
    ----------
    filtered : SurveyFilterResult
        Output of :func:`filter_survey`.
    grid_resolution_deg : float, optional
        Grid cell size in degrees. Defaults to 0.5°.

    Returns
    -------
    DistributionResult
        Gridded CPUE and distribution statistics.
    """
    logger.warning(
        "compute_distribution() is a stub. Full implementation in Phase 2."
    )
    return DistributionResult(
        grid_cpue=pd.DataFrame(columns=["latitude", "longitude", "cpue_kg_km2"]),
        centroid_lat=65.0,
        centroid_lon=-170.0,
        northern_range_limit=70.0,
    )


def add_presence_absence(
    df: pd.DataFrame,
    cpue_col: str = "cpue_kg_km2",
    threshold: float = 0.0,
) -> pd.DataFrame:
    """Add a binary species presence/absence column.

    Parameters
    ----------
    df : pd.DataFrame
        Survey DataFrame with CPUE column.
    cpue_col : str, optional
        CPUE column name. Defaults to ``"cpue_kg_km2"``.
    threshold : float, optional
        CPUE value above which a haul is classified as a detection.
        Defaults to 0.0 (any positive CPUE = present).

    Returns
    -------
    pd.DataFrame
        DataFrame with added column ``species_presence`` (0 or 1).
    """
    result = df.copy()
    result["species_presence"] = (result[cpue_col] > threshold).astype(int)
    n_present = result["species_presence"].sum()
    logger.debug(
        f"Presence/absence added: {n_present}/{len(result)} hauls "
        f"classified as detections."
    )
    return result
