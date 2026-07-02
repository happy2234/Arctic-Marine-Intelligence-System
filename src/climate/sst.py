"""
src.climate.sst
================
Sea Surface Temperature analysis for the Arctic domain.

Provides functions for computing linear warming trends, climatological
means, and anomaly time series from NOAA OISST or equivalent SST products.

All trend computations follow standard climatological practice:
- Linear regression (OLS or Theil-Sen)
- Anomalies relative to 1991–2020 WMO standard climate normal
- Statistical significance via p-value (α = 0.05)

Notes
-----
Phase 2 will populate these functions with real OISST data.
The interfaces are production-ready.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger


# ── Result Types ──────────────────────────────────────────────────────────────

@dataclass
class TrendResult:
    """Result of a linear SST trend calculation.

    Attributes
    ----------
    slope_per_decade : float
        Warming/cooling rate in °C per decade.
    intercept : float
        Regression intercept (°C at t=0).
    r_squared : float
        Coefficient of determination.
    p_value : float
        Two-sided p-value for the slope (H₀: slope = 0).
    is_significant : bool
        Whether trend is significant at α = 0.05.
    n_years : int
        Number of years used in the regression.
    year_range : tuple[int, int]
        First and last year of the analysis period.
    """
    slope_per_decade: float
    intercept: float
    r_squared: float
    p_value: float
    is_significant: bool
    n_years: int
    year_range: tuple[int, int]

    def summary(self) -> str:
        """Return a human-readable trend summary string."""
        direction = "warming" if self.slope_per_decade > 0 else "cooling"
        sig = "significant" if self.is_significant else "not significant"
        return (
            f"{abs(self.slope_per_decade):.3f} °C/decade {direction} "
            f"({self.year_range[0]}–{self.year_range[1]}, "
            f"p={self.p_value:.4f}, {sig})"
        )


@dataclass
class AnomalyResult:
    """Result of a SST anomaly computation.

    Attributes
    ----------
    anomaly_series : pd.Series
        Time series of SST anomalies (°C) indexed by date.
    climatology : pd.Series
        Monthly climatological means indexed by month (1–12).
    baseline_period : tuple[int, int]
        Climatology reference period.
    mean_anomaly : float
        Mean anomaly over the full record.
    """
    anomaly_series: pd.Series
    climatology: pd.Series
    baseline_period: tuple[int, int]
    mean_anomaly: float


# ── Analysis Functions ────────────────────────────────────────────────────────

def compute_annual_mean_sst(
    df: pd.DataFrame,
    sst_col: str = "sst",
    date_col: str = "date",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    area_weighted: bool = False,
) -> pd.Series:
    """Compute the Arctic-domain annual mean SST time series.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format SST DataFrame with columns for date, lat, lon, and SST.
    sst_col : str, optional
        SST column name. Defaults to ``"sst"``.
    date_col : str, optional
        Date column name. Defaults to ``"date"``.
    lat_col : str, optional
        Latitude column name. Defaults to ``"latitude"``.
    lon_col : str, optional
        Longitude column name. Defaults to ``"longitude"``.
    area_weighted : bool, optional
        If ``True``, weight grid cells by cos(latitude) to correct
        for grid convergence near the pole. Defaults to ``False``.

    Returns
    -------
    pd.Series
        Annual mean SST indexed by year (float64).

    Notes
    -----
    Area weighting is strongly recommended for large-domain analyses.
    For the Arctic (55°–90°N), the correction is significant.
    """
    result = df.copy()
    result["year"] = pd.to_datetime(result[date_col]).dt.year

    if area_weighted and lat_col in result.columns:
        result["_weight"] = np.cos(np.radians(result[lat_col]))
        annual = result.groupby("year").apply(
            lambda g: np.average(g[sst_col], weights=g["_weight"])
        )
    else:
        annual = result.groupby("year")[sst_col].mean()

    logger.debug(
        f"Annual mean SST computed for {len(annual)} years "
        f"({'area-weighted' if area_weighted else 'unweighted'})."
    )
    return annual


def compute_sst_trend(
    annual_sst: pd.Series,
    method: str = "linear",
) -> TrendResult:
    """Compute the linear warming/cooling trend in annual mean SST.

    Parameters
    ----------
    annual_sst : pd.Series
        Annual mean SST indexed by year (from :func:`compute_annual_mean_sst`).
    method : str, optional
        Regression method. ``"linear"`` uses OLS; ``"theil_sen"`` uses
        the Theil-Sen estimator (robust to outliers). Defaults to ``"linear"``.

    Returns
    -------
    TrendResult
        Trend statistics including slope (°C/decade), R², and p-value.

    Raises
    ------
    NotImplementedError
        Phase 2 will implement with real data. Currently returns placeholder.
    """
    logger.warning(
        "compute_sst_trend() is a stub. Full implementation in Phase 2."
    )
    # Placeholder return so the interface can be tested
    n = len(annual_sst)
    years = np.array(annual_sst.index, dtype=float)
    return TrendResult(
        slope_per_decade=0.0,
        intercept=float(annual_sst.mean()) if n > 0 else 0.0,
        r_squared=0.0,
        p_value=1.0,
        is_significant=False,
        n_years=n,
        year_range=(int(years.min()) if n > 0 else 0, int(years.max()) if n > 0 else 0),
    )


def compute_sst_anomaly(
    df: pd.DataFrame,
    sst_col: str = "sst",
    date_col: str = "date",
    baseline_period: tuple[int, int] = (1991, 2020),
) -> AnomalyResult:
    """Compute SST anomalies relative to a monthly climatological baseline.

    Parameters
    ----------
    df : pd.DataFrame
        SST DataFrame with date and SST columns.
    sst_col : str, optional
        SST column name. Defaults to ``"sst"``.
    date_col : str, optional
        Date column name. Defaults to ``"date"``.
    baseline_period : tuple[int, int], optional
        Inclusive (start_year, end_year) for climatology.
        Defaults to 1991–2020 (WMO standard).

    Returns
    -------
    AnomalyResult
        Anomaly time series and climatology.
    """
    logger.warning(
        "compute_sst_anomaly() is a stub. Full implementation in Phase 2."
    )
    empty_series: pd.Series = pd.Series(dtype=float)
    return AnomalyResult(
        anomaly_series=empty_series,
        climatology=empty_series,
        baseline_period=baseline_period,
        mean_anomaly=0.0,
    )
