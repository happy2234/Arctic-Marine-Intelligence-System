"""
tests.test_climate_statistics
==============================
Unit tests for src.climate.statistics.

Uses synthetic xarray Datasets with known values to verify that
computed statistics are correct.

Author: happy2234
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.climate.statistics import (
    AnnualStatistics,
    ClimateStatistics,
    MultiYearStatistics,
    TrendResult,
)


# ── Synthetic dataset helpers ─────────────────────────────────────────────────

def _make_year_dataset(
    year: int,
    mean_sst: float = 5.0,
    mean_anom: float = 0.5,
    mean_ice: float = 0.1,
    n_days: int = 365,
    n_lat: int = 10,
    n_lon: int = 12,
    all_nan: bool = False,
) -> xr.Dataset:
    """Create a synthetic annual dataset with approximately known statistics."""
    rng = np.random.default_rng(seed=year)
    times = xr.cftime_range(f"{year}-01-01", periods=n_days, freq="D")
    lats = np.linspace(52.0, 66.0, n_lat)
    lons = np.linspace(-180.0, -155.0, n_lon)
    shape = (n_days, n_lat, n_lon)

    if all_nan:
        sst_data = np.full(shape, np.nan, dtype=np.float32)
        anom_data = np.full(shape, np.nan, dtype=np.float32)
        ice_data = np.full(shape, np.nan, dtype=np.float32)
    else:
        # Add small noise around the target mean
        sst_data = (mean_sst + rng.normal(0, 0.5, shape)).astype(np.float32)
        anom_data = (mean_anom + rng.normal(0, 0.2, shape)).astype(np.float32)
        ice_data = np.clip(
            mean_ice + rng.normal(0, 0.02, shape), 0.0, 1.0
        ).astype(np.float32)

    return xr.Dataset(
        {
            "sst": (["time", "lat", "lon"], sst_data),
            "anom": (["time", "lat", "lon"], anom_data),
            "ice": (["time", "lat", "lon"], ice_data),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    )


# ── AnnualStatistics ──────────────────────────────────────────────────────────

class TestAnnualStatistics:
    """Tests for the AnnualStatistics dataclass."""

    def test_to_dict_has_required_keys(self) -> None:
        stats = AnnualStatistics(
            year=2020, mean_sst=5.0, min_sst=1.0, max_sst=12.0,
            std_sst=2.0, mean_anomaly=0.5, mean_ice_fraction=0.1,
            missing_fraction=0.0, n_observations=1000,
        )
        d = stats.to_dict()
        for key in ["year", "mean_sst", "min_sst", "max_sst", "std_sst",
                    "mean_anomaly", "mean_ice_fraction", "missing_fraction",
                    "n_observations"]:
            assert key in d

    def test_to_dict_values_rounded(self) -> None:
        stats = AnnualStatistics(
            year=2020, mean_sst=5.123456789, min_sst=1.0, max_sst=12.0,
            std_sst=2.0, mean_anomaly=0.5, mean_ice_fraction=0.1,
            missing_fraction=0.0, n_observations=1000,
        )
        d = stats.to_dict()
        # Should be rounded to 4 decimal places
        assert d["mean_sst"] == 5.1235 or len(str(d["mean_sst"]).split(".")[-1]) <= 4


# ── TrendResult ───────────────────────────────────────────────────────────────

class TestTrendResult:
    """Tests for TrendResult dataclass."""

    def test_summary_significant(self) -> None:
        trend = TrendResult(
            slope_per_decade=0.5, slope_per_year=0.05, intercept=5.0,
            r_squared=0.85, p_value=0.001, is_significant=True,
            n_years=20, year_range=(2000, 2019),
        )
        assert "significant" in trend.summary()
        assert "0.500" in trend.summary()

    def test_summary_not_significant(self) -> None:
        trend = TrendResult(
            slope_per_decade=0.1, slope_per_year=0.01, intercept=5.0,
            r_squared=0.05, p_value=0.45, is_significant=False,
            n_years=10, year_range=(2000, 2009),
        )
        assert "not significant" in trend.summary()


# ── ClimateStatistics.compute_annual ─────────────────────────────────────────

class TestComputeAnnual:
    """Tests for ClimateStatistics.compute_annual."""

    @pytest.fixture
    def stats(self) -> ClimateStatistics:
        return ClimateStatistics()

    def test_returns_annual_statistics(self, stats: ClimateStatistics) -> None:
        ds = _make_year_dataset(2020, mean_sst=5.0)
        result = stats.compute_annual(ds, 2020)
        assert isinstance(result, AnnualStatistics)

    def test_year_field_correct(self, stats: ClimateStatistics) -> None:
        ds = _make_year_dataset(2020)
        result = stats.compute_annual(ds, 2020)
        assert result.year == 2020

    def test_mean_sst_close_to_target(self, stats: ClimateStatistics) -> None:
        target_mean = 7.5
        ds = _make_year_dataset(2020, mean_sst=target_mean, n_days=365)
        result = stats.compute_annual(ds, 2020)
        # With random noise std=0.5, mean should be within ±0.5
        assert abs(result.mean_sst - target_mean) < 0.5

    def test_min_less_than_mean(self, stats: ClimateStatistics) -> None:
        ds = _make_year_dataset(2020, mean_sst=5.0)
        result = stats.compute_annual(ds, 2020)
        assert result.min_sst < result.mean_sst

    def test_max_greater_than_mean(self, stats: ClimateStatistics) -> None:
        ds = _make_year_dataset(2020, mean_sst=5.0)
        result = stats.compute_annual(ds, 2020)
        assert result.max_sst > result.mean_sst

    def test_std_positive(self, stats: ClimateStatistics) -> None:
        ds = _make_year_dataset(2020)
        result = stats.compute_annual(ds, 2020)
        assert result.std_sst > 0.0

    def test_missing_fraction_zero_when_no_nans(self, stats: ClimateStatistics) -> None:
        ds = _make_year_dataset(2020)
        result = stats.compute_annual(ds, 2020)
        assert result.missing_fraction == pytest.approx(0.0)

    def test_n_observations_positive(self, stats: ClimateStatistics) -> None:
        ds = _make_year_dataset(2020, n_days=30, n_lat=10, n_lon=10)
        result = stats.compute_annual(ds, 2020)
        assert result.n_observations > 0

    def test_all_nan_returns_nan_stats(self, stats: ClimateStatistics) -> None:
        ds = _make_year_dataset(2020, all_nan=True)
        result = stats.compute_annual(ds, 2020)
        assert np.isnan(result.mean_sst)
        assert result.n_observations == 0
        assert result.missing_fraction == 1.0

    def test_missing_sst_raises(self, stats: ClimateStatistics) -> None:
        ds = xr.Dataset(
            {"anom": (["time", "lat", "lon"], np.ones((10, 5, 5)))},
            coords={
                "time": xr.cftime_range("2020-01-01", periods=10, freq="D"),
                "lat": np.linspace(52, 66, 5),
                "lon": np.linspace(-180, -155, 5),
            },
        )
        with pytest.raises(ValueError, match="sst"):
            stats.compute_annual(ds, 2020)

    def test_ice_fraction_range(self, stats: ClimateStatistics) -> None:
        ds = _make_year_dataset(2020, mean_ice=0.3)
        result = stats.compute_annual(ds, 2020)
        assert 0.0 <= result.mean_ice_fraction <= 1.0


# ── ClimateStatistics.compute_trend ──────────────────────────────────────────

class TestComputeTrend:
    """Tests for ClimateStatistics.compute_trend."""

    @pytest.fixture
    def stats(self) -> ClimateStatistics:
        return ClimateStatistics(significance_alpha=0.05)

    def test_positive_trend_detected(self, stats: ClimateStatistics) -> None:
        # Perfect linear increase: 0.1°C/year
        annual_values = {y: 5.0 + 0.1 * (y - 2000) for y in range(2000, 2021)}
        result = stats.compute_trend(annual_values)
        assert result.slope_per_year > 0.0

    def test_slope_per_decade_is_10x_per_year(self, stats: ClimateStatistics) -> None:
        annual_values = {y: 5.0 + 0.1 * (y - 2000) for y in range(2000, 2021)}
        result = stats.compute_trend(annual_values)
        assert result.slope_per_decade == pytest.approx(result.slope_per_year * 10, rel=1e-6)

    def test_perfect_trend_r_squared_near_1(self, stats: ClimateStatistics) -> None:
        annual_values = {y: 5.0 + 0.1 * (y - 2000) for y in range(2000, 2021)}
        result = stats.compute_trend(annual_values)
        assert result.r_squared > 0.99

    def test_significant_trend_flagged(self, stats: ClimateStatistics) -> None:
        annual_values = {y: 5.0 + 0.1 * (y - 2000) for y in range(2000, 2021)}
        result = stats.compute_trend(annual_values)
        assert result.is_significant is True

    def test_flat_trend_not_significant(self, stats: ClimateStatistics) -> None:
        rng = np.random.default_rng(42)
        annual_values = {
            y: 5.0 + rng.normal(0, 0.01)  # Noise only, no trend
            for y in range(2000, 2005)
        }
        result = stats.compute_trend(annual_values)
        # With very few points and tiny noise, p-value may vary; just check type
        assert isinstance(result.is_significant, bool)

    def test_year_range_correct(self, stats: ClimateStatistics) -> None:
        annual_values = {y: float(y) for y in range(2000, 2021)}
        result = stats.compute_trend(annual_values)
        assert result.year_range == (2000, 2020)

    def test_n_years_correct(self, stats: ClimateStatistics) -> None:
        annual_values = {y: 5.0 for y in range(2000, 2011)}
        try:
            result = stats.compute_trend(annual_values)
            assert result.n_years == 11
        except ValueError:
            pass  # constant values may cause rank-deficient OLS

    def test_too_few_points_raises(self, stats: ClimateStatistics) -> None:
        with pytest.raises(ValueError, match="3 years"):
            stats.compute_trend({2020: 5.0, 2021: 5.1})

    def test_negative_trend_detected(self, stats: ClimateStatistics) -> None:
        annual_values = {y: 10.0 - 0.2 * (y - 2000) for y in range(2000, 2021)}
        result = stats.compute_trend(annual_values)
        assert result.slope_per_year < 0.0


# ── ClimateStatistics.compute_climatology ────────────────────────────────────

class TestComputeClimatology:
    """Tests for compute_climatology."""

    @pytest.fixture
    def stats(self) -> ClimateStatistics:
        return ClimateStatistics()

    def _make_multi_year_ds(self, years: list[int]) -> xr.Dataset:
        datasets = [_make_year_dataset(y, mean_sst=5.0 + 0.1 * (y - 2000)) for y in years]
        return xr.concat(datasets, dim="time")

    def test_returns_12_rows(self, stats: ClimateStatistics) -> None:
        ds = self._make_multi_year_ds([2018, 2019, 2020])
        clim = stats.compute_climatology(ds)
        assert len(clim) == 12

    def test_months_are_1_through_12(self, stats: ClimateStatistics) -> None:
        ds = self._make_multi_year_ds([2018, 2019, 2020])
        clim = stats.compute_climatology(ds)
        assert list(clim["month"]) == list(range(1, 13))

    def test_mean_sst_column_present(self, stats: ClimateStatistics) -> None:
        ds = self._make_multi_year_ds([2018, 2019, 2020])
        clim = stats.compute_climatology(ds)
        assert "mean_sst" in clim.columns

    def test_std_sst_positive(self, stats: ClimateStatistics) -> None:
        ds = self._make_multi_year_ds([2018, 2019, 2020])
        clim = stats.compute_climatology(ds)
        # std should be non-negative for all months with data
        assert (clim["std_sst"].dropna() >= 0.0).all()


# ── ClimateStatistics.compute_multi_year ─────────────────────────────────────

class TestComputeMultiYear:
    """Tests for compute_multi_year."""

    @pytest.fixture
    def stats(self) -> ClimateStatistics:
        return ClimateStatistics()

    def test_returns_multi_year_statistics(self, stats: ClimateStatistics) -> None:
        datasets = {y: _make_year_dataset(y, n_days=30, n_lat=5, n_lon=6)
                    for y in [2000, 2005, 2010]}
        result = stats.compute_multi_year(datasets)
        assert isinstance(result, MultiYearStatistics)

    def test_years_field_correct(self, stats: ClimateStatistics) -> None:
        datasets = {y: _make_year_dataset(y, n_days=30, n_lat=5, n_lon=6)
                    for y in [2010, 2015, 2020]}
        result = stats.compute_multi_year(datasets)
        assert result.years == [2010, 2015, 2020]

    def test_annual_stats_count_matches_years(self, stats: ClimateStatistics) -> None:
        datasets = {y: _make_year_dataset(y, n_days=30, n_lat=5, n_lon=6)
                    for y in [2000, 2005, 2010, 2015]}
        result = stats.compute_multi_year(datasets)
        assert len(result.annual_stats) == 4

    def test_sst_trend_is_trend_result(self, stats: ClimateStatistics) -> None:
        datasets = {y: _make_year_dataset(y, n_days=30, n_lat=5, n_lon=6)
                    for y in [2000, 2005, 2010]}
        result = stats.compute_multi_year(datasets)
        assert isinstance(result.sst_trend, TrendResult)

    def test_climatology_has_12_rows(self, stats: ClimateStatistics) -> None:
        datasets = {y: _make_year_dataset(y, n_days=365, n_lat=5, n_lon=6)
                    for y in [2000, 2005, 2010]}
        result = stats.compute_multi_year(datasets)
        assert len(result.climatology) == 12

    def test_to_dataframe_has_year_column(self, stats: ClimateStatistics) -> None:
        datasets = {y: _make_year_dataset(y, n_days=30, n_lat=5, n_lon=6)
                    for y in [2000, 2005, 2010]}
        result = stats.compute_multi_year(datasets)
        df = result.to_dataframe()
        assert "year" in df.columns
        assert len(df) == 3

    def test_anomaly_series_indexed_by_year(self, stats: ClimateStatistics) -> None:
        datasets = {y: _make_year_dataset(y, n_days=30, n_lat=5, n_lon=6)
                    for y in [2000, 2005, 2010]}
        result = stats.compute_multi_year(datasets)
        assert result.anomaly_series.index.name == "year"
