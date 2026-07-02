"""
src.climate.sea_ice
====================
Sea ice analysis for the Arctic domain.

Provides tools for computing sea ice extent trends, seasonal
decomposition, and ice-free season length from NSIDC Sea Ice Index data.

All extent values are in million km² unless otherwise noted.
Ice edge is defined as the 15% concentration contour (NSIDC standard).

Notes
-----
Implementation of data-driven functions planned for Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from loguru import logger


# ── Result Types ──────────────────────────────────────────────────────────────

@dataclass
class IceTrendResult:
    """Result of a sea ice extent trend analysis.

    Attributes
    ----------
    slope_million_km2_per_decade : float
        Rate of change in sea ice extent (million km² per decade).
        Negative values indicate ice loss.
    p_value : float
        Statistical significance of the trend.
    is_significant : bool
        Whether trend is significant at α = 0.05.
    september_slope : float
        September (annual minimum) trend, million km²/decade.
    march_slope : float
        March (annual maximum) trend, million km²/decade.
    record_minimum : dict
        Year, month, and extent of the record minimum.
    """
    slope_million_km2_per_decade: float
    p_value: float
    is_significant: bool
    september_slope: float
    march_slope: float
    record_minimum: dict

    def summary(self) -> str:
        """Human-readable summary of sea ice trend."""
        direction = "declining" if self.slope_million_km2_per_decade < 0 else "increasing"
        return (
            f"{abs(self.slope_million_km2_per_decade):.2f} million km²/decade "
            f"{direction} (p={self.p_value:.4f})"
        )


@dataclass
class SeasonalIceResult:
    """Result of a seasonal sea ice decomposition.

    Attributes
    ----------
    monthly_climatology : pd.Series
        Mean monthly extent indexed by month (1–12).
    annual_amplitude : float
        Difference between maximum and minimum monthly mean extent.
    peak_month : int
        Month of maximum ice extent (typically March).
    minimum_month : int
        Month of minimum ice extent (typically September).
    ice_free_months : list[int]
        Months in a given year when extent fell below 1 million km².
    """
    monthly_climatology: pd.Series
    annual_amplitude: float
    peak_month: int
    minimum_month: int
    ice_free_months: list[int]


# ── Analysis Functions ────────────────────────────────────────────────────────

def compute_ice_trend(
    monthly_ice: pd.DataFrame,
    extent_col: str = "extent_million_km2",
    date_col: str = "date",
    month_filter: int | None = None,
) -> IceTrendResult:
    """Compute the long-term sea ice extent trend.

    Parameters
    ----------
    monthly_ice : pd.DataFrame
        Monthly sea ice extent DataFrame.
    extent_col : str, optional
        Extent column name. Defaults to ``"extent_million_km2"``.
    date_col : str, optional
        Date column name. Defaults to ``"date"``.
    month_filter : int | None, optional
        If provided, compute trend for that month only (1–12).
        ``9`` = September (annual minimum trend).

    Returns
    -------
    IceTrendResult
        Trend statistics for the full record and key months.
    """
    logger.warning("compute_ice_trend() is a stub. Full implementation in Phase 2.")
    return IceTrendResult(
        slope_million_km2_per_decade=0.0,
        p_value=1.0,
        is_significant=False,
        september_slope=0.0,
        march_slope=0.0,
        record_minimum={"year": None, "month": None, "extent": None},
    )


def compute_seasonal_cycle(
    monthly_ice: pd.DataFrame,
    extent_col: str = "extent_million_km2",
    year_range: tuple[int, int] = (1991, 2020),
) -> SeasonalIceResult:
    """Compute the climatological seasonal cycle of sea ice extent.

    Parameters
    ----------
    monthly_ice : pd.DataFrame
        Monthly sea ice extent data.
    extent_col : str, optional
        Extent column name. Defaults to ``"extent_million_km2"``.
    year_range : tuple[int, int], optional
        Climatological baseline period. Defaults to 1991–2020.

    Returns
    -------
    SeasonalIceResult
        Monthly climatology and seasonal amplitude statistics.
    """
    logger.warning(
        "compute_seasonal_cycle() is a stub. Full implementation in Phase 2."
    )
    empty = pd.Series(dtype=float)
    return SeasonalIceResult(
        monthly_climatology=empty,
        annual_amplitude=0.0,
        peak_month=3,
        minimum_month=9,
        ice_free_months=[],
    )


def classify_ice_regime(ice_concentration_pct: float) -> str:
    """Classify a sea ice concentration value into a named regime.

    Parameters
    ----------
    ice_concentration_pct : float
        Sea ice concentration as a percentage (0–100).

    Returns
    -------
    str
        One of: ``"open_water"``, ``"marginal_ice"``,
        ``"pack_ice"``, ``"consolidated"``.
    """
    if ice_concentration_pct < 15.0:
        return "open_water"
    elif ice_concentration_pct < 40.0:
        return "marginal_ice"
    elif ice_concentration_pct < 80.0:
        return "pack_ice"
    else:
        return "consolidated"
