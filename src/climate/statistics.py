"""
src.climate.statistics
=======================
Climate statistics engine for AMIS Phase 2.

Computes annual and multi-year statistics from NOAA OISST v2.1 data
extracted for the Bering Sea domain. All computations use real data —
no placeholder values.

Statistical methods
-------------------
- Annual means via ``xarray`` weighted (or unweighted) reductions
- Linear trend via ``scipy.stats.linregress`` (OLS)
- Monthly climatology via groupby month
- WMO 1991–2020 anomaly baseline

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats
import xarray as xr
from loguru import logger

from src.utils.config import settings


# ── Result Dataclasses ────────────────────────────────────────────────────────

@dataclass
class AnnualStatistics:
    """Climate statistics for a single year over the Bering Sea domain.

    All SST values are in degrees Celsius.
    All ice values are fractions (0.0 – 1.0).

    Attributes
    ----------
    year : int
        Calendar year.
    mean_sst : float
        Spatial and temporal mean SST (°C).
    min_sst : float
        Minimum SST observed in any grid cell / time step.
    max_sst : float
        Maximum SST observed in any grid cell / time step.
    std_sst : float
        Standard deviation of SST across all observations.
    mean_anomaly : float
        Mean SST anomaly relative to the WMO 1991–2020 baseline.
    mean_ice_fraction : float
        Spatial and temporal mean sea ice fraction.
    missing_fraction : float
        Fraction of SST observations that are NaN.
    n_observations : int
        Total number of non-NaN SST data points.
    """
    year: int
    mean_sst: float
    min_sst: float
    max_sst: float
    std_sst: float
    mean_anomaly: float
    mean_ice_fraction: float
    missing_fraction: float
    n_observations: int

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary of all fields."""
        return {
            "year": self.year,
            "mean_sst": round(self.mean_sst, 4),
            "min_sst": round(self.min_sst, 4),
            "max_sst": round(self.max_sst, 4),
            "std_sst": round(self.std_sst, 4),
            "mean_anomaly": round(self.mean_anomaly, 4),
            "mean_ice_fraction": round(self.mean_ice_fraction, 4),
            "missing_fraction": round(self.missing_fraction, 4),
            "n_observations": self.n_observations,
        }


@dataclass
class TrendResult:
    """Result of a linear trend regression.

    Attributes
    ----------
    slope_per_decade : float
        Rate of change per decade (°C/decade for SST).
    slope_per_year : float
        Annual rate of change.
    intercept : float
        Regression intercept (value at year=0).
    r_squared : float
        Coefficient of determination.
    p_value : float
        Two-sided p-value (H₀: slope = 0).
    is_significant : bool
        True if p_value < significance_alpha (from config).
    n_years : int
        Number of years used in the regression.
    year_range : tuple[int, int]
        (first_year, last_year) of the analysis period.
    """
    slope_per_decade: float
    slope_per_year: float
    intercept: float
    r_squared: float
    p_value: float
    is_significant: bool
    n_years: int
    year_range: tuple[int, int]

    def summary(self) -> str:
        """Return a human-readable trend summary."""
        sig = "significant" if self.is_significant else "not significant"
        return (
            f"Linear trend: {self.slope_per_decade:+.3f} units/decade "
            f"(R²={self.r_squared:.3f}, p={self.p_value:.4f}, {sig})"
        )


@dataclass
class MultiYearStatistics:
    """Statistics aggregated across multiple years.

    Attributes
    ----------
    years : list[int]
        Years processed.
    annual_stats : list[AnnualStatistics]
        Per-year statistics.
    sst_trend : TrendResult
        Linear trend fitted to annual mean SST.
    anomaly_trend : TrendResult | None
        Linear trend fitted to annual mean anomaly.
    climatology : pd.DataFrame
        12-row monthly climatology with columns
        ``[month, mean_sst, std_sst, n_years]``.
    anomaly_series : pd.Series
        Annual anomaly time series indexed by year.
    """
    years: list[int]
    annual_stats: list[AnnualStatistics]
    sst_trend: TrendResult
    anomaly_trend: TrendResult | None
    climatology: pd.DataFrame
    anomaly_series: pd.Series

    def to_dataframe(self) -> pd.DataFrame:
        """Return annual statistics as a pandas DataFrame."""
        return pd.DataFrame([s.to_dict() for s in self.annual_stats])


# ── Statistics Engine ─────────────────────────────────────────────────────────

class ClimateStatistics:
    """Computes climate statistics from OISST xarray Datasets.

    Parameters
    ----------
    anomaly_baseline : tuple[int, int] | None, optional
        (start_year, end_year) for WMO anomaly baseline.
        Defaults to (1991, 2020) from config.
    significance_alpha : float, optional
        Significance level for trend tests. Defaults to 0.05 from config.

    Examples
    --------
    >>> stats = ClimateStatistics()
    >>> annual = stats.compute_annual(ds_2020, year=2020)
    >>> annual.mean_sst
    5.37  # Example — real value depends on data
    """

    def __init__(
        self,
        anomaly_baseline: tuple[int, int] | None = None,
        significance_alpha: float | None = None,
    ) -> None:
        cfg = settings.analysis
        self._baseline_start, self._baseline_end = (
            anomaly_baseline
            if anomaly_baseline is not None
            else (int(cfg.anomaly_baseline[0]), int(cfg.anomaly_baseline[1]))
        )
        self._alpha = significance_alpha if significance_alpha is not None else float(
            cfg.significance_alpha
        )
        logger.debug(
            f"ClimateStatistics: baseline={self._baseline_start}-{self._baseline_end}, "
            f"alpha={self._alpha}"
        )

    # ── Per-year computation ───────────────────────────────────────────────────

    def compute_annual(self, ds: xr.Dataset, year: int) -> AnnualStatistics:
        """Compute annual statistics from a (possibly daily) dataset.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset subset to the Bering Sea domain for the target year.
            Must contain ``sst``, ``anom``, and optionally ``ice`` variables.
        year : int
            Calendar year of the data.

        Returns
        -------
        AnnualStatistics
            Annual statistics for the Bering Sea domain.

        Raises
        ------
        ValueError
            If ``sst`` variable is not present in ``ds``.
        """
        if "sst" not in ds.data_vars:
            raise ValueError("Dataset must contain 'sst' variable")

        sst_vals = ds["sst"].values.astype(np.float64)
        valid_mask = ~np.isnan(sst_vals)
        n_total = sst_vals.size
        n_valid = int(valid_mask.sum())

        if n_valid == 0:
            logger.warning(f"Year {year}: all SST values are NaN")
            return AnnualStatistics(
                year=year, mean_sst=np.nan, min_sst=np.nan, max_sst=np.nan,
                std_sst=np.nan, mean_anomaly=np.nan, mean_ice_fraction=np.nan,
                missing_fraction=1.0, n_observations=0,
            )

        mean_sst = float(np.nanmean(sst_vals))
        min_sst = float(np.nanmin(sst_vals))
        max_sst = float(np.nanmax(sst_vals))
        std_sst = float(np.nanstd(sst_vals, ddof=1))
        missing_fraction = 1.0 - (n_valid / n_total)

        # Anomaly
        if "anom" in ds.data_vars:
            mean_anomaly = float(np.nanmean(ds["anom"].values.astype(np.float64)))
        else:
            mean_anomaly = np.nan

        # Ice fraction
        if "ice" in ds.data_vars:
            ice_vals = ds["ice"].values.astype(np.float64)
            mean_ice_fraction = float(np.nanmean(ice_vals))
        else:
            mean_ice_fraction = np.nan

        result = AnnualStatistics(
            year=year,
            mean_sst=mean_sst,
            min_sst=min_sst,
            max_sst=max_sst,
            std_sst=std_sst,
            mean_anomaly=mean_anomaly,
            mean_ice_fraction=mean_ice_fraction,
            missing_fraction=missing_fraction,
            n_observations=n_valid,
        )
        logger.debug(
            f"Year {year}: mean SST={mean_sst:.3f}°C, "
            f"anomaly={mean_anomaly:.3f}°C, "
            f"ice={mean_ice_fraction:.3f}"
        )
        return result

    # ── Multi-year computation ─────────────────────────────────────────────────

    def compute_multi_year(
        self,
        annual_datasets: dict[int, xr.Dataset],
    ) -> MultiYearStatistics:
        """Compute statistics across multiple years.

        Parameters
        ----------
        annual_datasets : dict[int, xr.Dataset]
            Mapping of year → xarray Dataset for that year.
            Each dataset should already be subset to the Bering Sea domain.

        Returns
        -------
        MultiYearStatistics
        """
        years = sorted(annual_datasets.keys())
        logger.info(f"Computing multi-year statistics for {years}")

        annual_stats = [
            self.compute_annual(annual_datasets[y], y) for y in years
        ]

        # Annual mean SST series
        mean_sst_series = {
            s.year: s.mean_sst
            for s in annual_stats
            if not np.isnan(s.mean_sst)
        }
        mean_anomaly_series = {
            s.year: s.mean_anomaly
            for s in annual_stats
            if not np.isnan(s.mean_anomaly)
        }

        # Trend calculations
        sst_trend = self.compute_trend(mean_sst_series)
        anomaly_trend = (
            self.compute_trend(mean_anomaly_series)
            if len(mean_anomaly_series) >= 3 else None
        )

        # Climatology from combined dataset
        combined = xr.concat(
            [ds for ds in annual_datasets.values()],
            dim="time",
        )
        climatology = self.compute_climatology(combined)

        anomaly_series = pd.Series(mean_anomaly_series, name="mean_anomaly")
        anomaly_series.index.name = "year"

        return MultiYearStatistics(
            years=years,
            annual_stats=annual_stats,
            sst_trend=sst_trend,
            anomaly_trend=anomaly_trend,
            climatology=climatology,
            anomaly_series=anomaly_series,
        )

    # ── Climatology ────────────────────────────────────────────────────────────

    def compute_climatology(
        self,
        ds: xr.Dataset,
        baseline_years: tuple[int, int] | None = None,
    ) -> pd.DataFrame:
        """Compute a 12-month climatology from a multi-year dataset.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset with a ``time`` coordinate spanning multiple years.
        baseline_years : tuple[int, int] | None, optional
            Restrict climatology to this year range.
            Defaults to the full record.

        Returns
        -------
        pd.DataFrame
            12 rows (months 1–12) with columns:
            ``[month, mean_sst, std_sst, min_sst, max_sst, n_years]``.
        """
        if "sst" not in ds.data_vars:
            raise ValueError("Dataset must contain 'sst' variable")

        ds_clim = ds
        if baseline_years is not None:
            y_start, y_end = baseline_years
            ds_clim = ds.sel(
                time=(ds["time"].dt.year >= y_start) & (ds["time"].dt.year <= y_end)
            )

        rows = []
        for month in range(1, 13):
            monthly_ds = ds_clim.sel(time=ds_clim["time"].dt.month == month)
            if monthly_ds["time"].size == 0:
                rows.append({
                    "month": month, "mean_sst": np.nan, "std_sst": np.nan,
                    "min_sst": np.nan, "max_sst": np.nan, "n_years": 0,
                })
                continue
            sst_vals = monthly_ds["sst"].values.astype(np.float64)
            n_years = len(np.unique(monthly_ds["time"].dt.year.values))
            rows.append({
                "month": month,
                "mean_sst": round(float(np.nanmean(sst_vals)), 4),
                "std_sst": round(float(np.nanstd(sst_vals, ddof=1)), 4),
                "min_sst": round(float(np.nanmin(sst_vals)), 4),
                "max_sst": round(float(np.nanmax(sst_vals)), 4),
                "n_years": n_years,
            })

        return pd.DataFrame(rows)

    # ── Trend ──────────────────────────────────────────────────────────────────

    def compute_trend(
        self,
        annual_values: dict[int, float],
    ) -> TrendResult:
        """Fit a linear trend to an annual time series.

        Uses ``scipy.stats.linregress`` (OLS). The reported slope is
        converted from per-year to per-decade.

        Parameters
        ----------
        annual_values : dict[int, float]
            Mapping of year → value (e.g., mean SST).

        Returns
        -------
        TrendResult
            Linear regression result.

        Raises
        ------
        ValueError
            If fewer than 3 valid observations are provided.
        """
        if len(annual_values) < 3:
            raise ValueError(
                f"At least 3 years required for trend computation, "
                f"got {len(annual_values)}"
            )

        years_sorted = sorted(annual_values.keys())
        x = np.array(years_sorted, dtype=np.float64)
        y = np.array([annual_values[yr] for yr in years_sorted], dtype=np.float64)

        # Remove NaN pairs
        valid = ~(np.isnan(x) | np.isnan(y))
        x, y = x[valid], y[valid]

        if len(x) < 3:
            raise ValueError("Fewer than 3 non-NaN observations after filtering")

        slope, intercept, r_value, p_value, _ = scipy.stats.linregress(x, y)

        return TrendResult(
            slope_per_decade=float(slope * 10),
            slope_per_year=float(slope),
            intercept=float(intercept),
            r_squared=float(r_value ** 2),
            p_value=float(p_value),
            is_significant=bool(p_value < self._alpha),
            n_years=len(x),
            year_range=(int(x[0]), int(x[-1])),
        )
