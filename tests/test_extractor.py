"""
tests.test_extractor
=====================
Unit tests for src.data.extractor.

Uses synthetic xarray Datasets. No network calls.

Author: happy2234
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from src.data.extractor import BeringSeaExtractor, ExtractionResult


# ── Synthetic dataset helpers ─────────────────────────────────────────────────

def _make_global_dataset(
    lat_min: float = -90.0,
    lat_max: float = 90.0,
    lon_min: float = -180.0,
    lon_max: float = 180.0,
    res: float = 1.0,
    n_time: int = 10,
) -> xr.Dataset:
    """Create a coarse synthetic global dataset for spatial subsetting tests."""
    lats = np.arange(lat_min, lat_max + res, res)
    lons = np.arange(lon_min, lon_max + res, res)
    times = xr.cftime_range("2020-01-01", periods=n_time, freq="D")

    shape = (n_time, len(lats), len(lons))
    sst_data = np.random.uniform(0.0, 20.0, shape).astype(np.float32)
    anom_data = np.random.uniform(-2.0, 2.0, shape).astype(np.float32)
    ice_data = np.zeros(shape, dtype=np.float32)

    return xr.Dataset(
        {
            "sst": (["time", "lat", "lon"], sst_data),
            "anom": (["time", "lat", "lon"], anom_data),
            "ice": (["time", "lat", "lon"], ice_data),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    )


def _make_bering_sea_dataset(n_time: int = 30) -> xr.Dataset:
    """Create a dataset already scoped to the Bering Sea domain."""
    lats = np.arange(52.0, 66.25, 0.25)
    lons = np.arange(-180.0, -154.75, 0.25)
    times = xr.cftime_range("2020-06-01", periods=n_time, freq="D")
    shape = (n_time, len(lats), len(lons))
    sst_data = np.random.uniform(2.0, 14.0, shape).astype(np.float32)
    return xr.Dataset(
        {"sst": (["time", "lat", "lon"], sst_data)},
        coords={"time": times, "lat": lats, "lon": lons},
    )


# ── BeringSeaExtractor — basic extraction ─────────────────────────────────────

class TestBeringSeaExtractor:
    """Core spatial subsetting tests."""

    @pytest.fixture
    def extractor(self) -> BeringSeaExtractor:
        return BeringSeaExtractor()

    def test_instantiates(self, extractor: BeringSeaExtractor) -> None:
        assert extractor is not None

    def test_get_bbox_has_required_keys(self, extractor: BeringSeaExtractor) -> None:
        bbox = extractor.get_bbox()
        for key in ["lat_min", "lat_max", "lon_min", "lon_max"]:
            assert key in bbox

    def test_bbox_lat_range_valid(self, extractor: BeringSeaExtractor) -> None:
        bbox = extractor.get_bbox()
        assert bbox["lat_min"] < bbox["lat_max"]

    def test_bbox_lon_range_valid(self, extractor: BeringSeaExtractor) -> None:
        bbox = extractor.get_bbox()
        assert bbox["lon_min"] < bbox["lon_max"]

    def test_extract_returns_extraction_result(self, extractor: BeringSeaExtractor) -> None:
        ds = _make_global_dataset()
        result = extractor.extract(ds)
        assert isinstance(result, ExtractionResult)

    def test_extract_reduces_spatial_extent(self, extractor: BeringSeaExtractor) -> None:
        ds = _make_global_dataset()
        result = extractor.extract(ds)
        # Bering Sea subset must have fewer points than global
        global_n_lat = len(ds["lat"])
        assert result.n_lat_points < global_n_lat

    def test_extract_lat_within_bounds(self, extractor: BeringSeaExtractor) -> None:
        ds = _make_global_dataset()
        result = extractor.extract(ds)
        subset_lats = result.dataset["lat"].values
        assert float(subset_lats.min()) >= extractor._lat_min - 1.0
        assert float(subset_lats.max()) <= extractor._lat_max + 1.0

    def test_extract_lon_within_bounds(self, extractor: BeringSeaExtractor) -> None:
        ds = _make_global_dataset()
        result = extractor.extract(ds)
        subset_lons = result.dataset["lon"].values
        assert float(subset_lons.min()) >= extractor._lon_min - 1.0
        assert float(subset_lons.max()) <= extractor._lon_max + 1.0

    def test_extract_preserves_time_steps(self, extractor: BeringSeaExtractor) -> None:
        ds = _make_global_dataset(n_time=15)
        result = extractor.extract(ds)
        assert result.n_time_steps == 15

    def test_extract_variables_present(self, extractor: BeringSeaExtractor) -> None:
        ds = _make_global_dataset()
        result = extractor.extract(ds)
        assert "sst" in result.variables

    def test_extract_coverage_fraction_between_0_and_1(self, extractor: BeringSeaExtractor) -> None:
        ds = _make_global_dataset()
        result = extractor.extract(ds)
        assert 0.0 <= result.coverage_fraction <= 1.0

    def test_extract_str_representation(self, extractor: BeringSeaExtractor) -> None:
        ds = _make_global_dataset()
        result = extractor.extract(ds)
        text = str(result)
        assert "ExtractionResult" in text
        assert "lat=" in text


class TestBeringSeaExtractorBboxOverride:
    """Tests for custom bounding box overrides."""

    def test_bbox_override_applied(self) -> None:
        custom_bbox = {
            "lat_min": 55.0, "lat_max": 60.0,
            "lon_min": -175.0, "lon_max": -160.0,
        }
        extractor = BeringSeaExtractor(bbox_override=custom_bbox)
        bbox = extractor.get_bbox()
        assert bbox["lat_min"] == 55.0
        assert bbox["lat_max"] == 60.0

    def test_custom_bbox_reduces_extent_vs_default(self) -> None:
        default_extractor = BeringSeaExtractor()
        small_extractor = BeringSeaExtractor(bbox_override={
            "lat_min": 55.0, "lat_max": 60.0,
            "lon_min": -175.0, "lon_max": -165.0,
        })
        ds = _make_global_dataset()
        default_result = default_extractor.extract(ds)
        small_result = small_extractor.extract(ds)
        assert small_result.n_lat_points <= default_result.n_lat_points


# ── Monthly mean extraction ───────────────────────────────────────────────────

class TestMonthlyMean:
    """Tests for extract_monthly_mean."""

    @pytest.fixture
    def extractor(self) -> BeringSeaExtractor:
        return BeringSeaExtractor()

    def test_monthly_mean_reduces_time_steps(self, extractor: BeringSeaExtractor) -> None:
        # 60 days of data → expect ~2 monthly means
        ds = _make_global_dataset(n_time=60)
        monthly = extractor.extract_monthly_mean(ds)
        assert monthly["time"].size <= 60
        assert monthly["time"].size >= 1

    def test_monthly_mean_preserves_sst(self, extractor: BeringSeaExtractor) -> None:
        ds = _make_global_dataset(n_time=30)
        monthly = extractor.extract_monthly_mean(ds)
        assert "sst" in monthly.data_vars


# ── Seasonal mean extraction ──────────────────────────────────────────────────

class TestSeasonalMean:
    """Tests for extract_seasonal_mean."""

    @pytest.fixture
    def extractor(self) -> BeringSeaExtractor:
        return BeringSeaExtractor()

    @pytest.mark.parametrize("season", ["DJF", "MAM", "JJA", "SON"])
    def test_valid_seasons_accepted(self, extractor: BeringSeaExtractor, season: str) -> None:
        ds = _make_global_dataset(n_time=365)
        result = extractor.extract_seasonal_mean(ds, season)
        assert "sst" in result.data_vars

    def test_invalid_season_raises(self, extractor: BeringSeaExtractor) -> None:
        ds = _make_global_dataset(n_time=30)
        with pytest.raises(ValueError, match="season must be one of"):
            extractor.extract_seasonal_mean(ds, "WINTER")


# ── Coord name detection ──────────────────────────────────────────────────────

class TestCoordDetection:
    """Tests for lat/lon coordinate name detection."""

    def test_detects_lat_lon(self) -> None:
        ds = xr.Dataset(
            {"sst": (["time", "lat", "lon"], np.ones((5, 10, 10)))},
            coords={
                "time": xr.cftime_range("2020-01-01", periods=5, freq="D"),
                "lat": np.linspace(52, 66, 10),
                "lon": np.linspace(-180, -155, 10),
            },
        )
        lat_name, lon_name = BeringSeaExtractor._detect_coord_names(ds)
        assert lat_name == "lat"
        assert lon_name == "lon"

    def test_detects_latitude_longitude(self) -> None:
        ds = xr.Dataset(
            {"sst": (["time", "latitude", "longitude"], np.ones((5, 10, 10)))},
            coords={
                "time": xr.cftime_range("2020-01-01", periods=5, freq="D"),
                "latitude": np.linspace(52, 66, 10),
                "longitude": np.linspace(-180, -155, 10),
            },
        )
        lat_name, lon_name = BeringSeaExtractor._detect_coord_names(ds)
        assert lat_name == "latitude"
        assert lon_name == "longitude"

    def test_unknown_coords_raise(self) -> None:
        # Use coord names that don't match any of the known patterns
        ds = xr.Dataset({"sst": (["row", "col"], np.ones((5, 5)))})
        with pytest.raises(ValueError):
            BeringSeaExtractor._detect_coord_names(ds)
