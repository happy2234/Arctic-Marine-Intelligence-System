"""
tests.test_validator
=====================
Unit tests for src.data.validator.

Uses synthetic in-memory NetCDF files created with xarray.
No network calls.

Author: happy2234
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from src.data.validator import DatasetValidator, ValidationResult


# ── Synthetic dataset helpers ─────────────────────────────────────────────────

def _make_oisst_dataset(
    n_time: int = 10,
    n_lat: int = 25,
    n_lon: int = 30,
    inject_nan: bool = False,
    all_nan_sst: bool = False,
    missing_var: str | None = None,
    duplicate_times: bool = False,
) -> xr.Dataset:
    """Create a synthetic OISST-like xarray Dataset for testing."""
    times = xr.cftime_range("2020-06-01", periods=n_time, freq="D")
    if duplicate_times:
        times = list(times) + list(times[:2])
        n_time = len(times)

    lats = np.linspace(52.0, 66.0, n_lat)
    lons = np.linspace(-180.0, -155.0, n_lon)

    shape = (n_time, n_lat, n_lon)
    sst_data = np.random.uniform(0.0, 15.0, shape).astype(np.float32)

    if inject_nan:
        sst_data[0, 0, 0] = np.nan
    if all_nan_sst:
        sst_data[:] = np.nan

    anom_data = np.random.uniform(-3.0, 3.0, shape).astype(np.float32)
    err_data = np.random.uniform(0.0, 1.0, shape).astype(np.float32)
    ice_data = np.random.uniform(0.0, 1.0, shape).astype(np.float32)

    data_vars = {
        "sst": (["time", "lat", "lon"], sst_data),
        "anom": (["time", "lat", "lon"], anom_data),
        "err": (["time", "lat", "lon"], err_data),
        "ice": (["time", "lat", "lon"], ice_data),
    }
    if missing_var and missing_var in data_vars:
        del data_vars[missing_var]

    return xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": times,
            "lat": lats,
            "lon": lons,
        },
    )


def _save_dataset(ds: xr.Dataset, path: Path) -> Path:
    """Save a dataset to NetCDF at the given path (uses scipy engine)."""
    ds.to_netcdf(path, engine="scipy")
    return path


# ── ValidationResult ──────────────────────────────────────────────────────────

class TestValidationResult:
    def test_summary_valid(self) -> None:
        result = ValidationResult(
            is_valid=True,
            path=Path("test.nc"),
            checks={"a": True, "b": True},
            n_time_steps=10,
        )
        assert "VALID" in result.summary()

    def test_summary_invalid(self) -> None:
        result = ValidationResult(
            is_valid=False,
            path=Path("bad.nc"),
            checks={"a": True, "b": False},
            errors=["Something missing"],
        )
        assert "INVALID" in result.summary()

    def test_summary_shows_check_counts(self) -> None:
        result = ValidationResult(
            is_valid=True,
            path=Path("test.nc"),
            checks={"a": True, "b": True, "c": False},
        )
        assert "2/3" in result.summary()


# ── DatasetValidator.validate_dataset ─────────────────────────────────────────

class TestValidateDataset:
    """Tests using in-memory datasets (no disk I/O)."""

    @pytest.fixture
    def validator(self) -> DatasetValidator:
        return DatasetValidator()

    def test_valid_dataset_passes(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset()
        result = validator.validate_dataset(ds)
        assert result.is_valid is True
        assert len(result.errors) == 0

    def test_missing_sst_fails(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset(missing_var="sst")
        result = validator.validate_dataset(ds)
        assert result.is_valid is False
        assert result.checks["required_variables"] is False

    def test_missing_anom_fails(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset(missing_var="anom")
        result = validator.validate_dataset(ds)
        assert result.is_valid is False

    def test_all_nan_sst_fails(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset(all_nan_sst=True)
        result = validator.validate_dataset(ds)
        assert result.is_valid is False
        assert result.checks["no_all_nan_sst"] is False

    def test_partial_nan_is_ok(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset(inject_nan=True)
        result = validator.validate_dataset(ds)
        # A single NaN cell is fine; only all-NaN slices fail
        assert result.checks["no_all_nan_sst"] is True

    def test_variables_found_populated(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset()
        result = validator.validate_dataset(ds)
        assert "sst" in result.variables_found
        assert "anom" in result.variables_found

    def test_n_time_steps_populated(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset(n_time=15)
        result = validator.validate_dataset(ds)
        assert result.n_time_steps == 15

    def test_lat_range_populated(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset()
        result = validator.validate_dataset(ds)
        assert result.lat_range is not None
        lat_min, lat_max = result.lat_range
        assert lat_min == pytest.approx(52.0, abs=0.5)
        assert lat_max == pytest.approx(66.0, abs=0.5)

    def test_lon_range_populated(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset()
        result = validator.validate_dataset(ds)
        assert result.lon_range is not None

    def test_spatial_coverage_check_passes(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset()
        result = validator.validate_dataset(ds)
        assert result.checks["spatial_coverage"] is True

    def test_duplicate_times_produces_warning(self, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset(duplicate_times=True)
        result = validator.validate_dataset(ds)
        assert result.checks.get("no_duplicate_times") is False
        assert len(result.warnings) > 0

    def test_custom_required_variables(self) -> None:
        validator = DatasetValidator(required_variables=["sst"])
        # Dataset with only sst should pass
        ds = xr.Dataset(
            {"sst": (["time", "lat", "lon"], np.zeros((5, 10, 10)))},
            coords={
                "time": xr.cftime_range("2020-01-01", periods=5, freq="D"),
                "lat": np.linspace(52, 66, 10),
                "lon": np.linspace(-180, -155, 10),
            },
        )
        result = validator.validate_dataset(ds)
        assert result.checks["required_variables"] is True


# ── DatasetValidator.validate_file ────────────────────────────────────────────

class TestValidateFile:
    """Tests that validate files on disk."""

    @pytest.fixture
    def validator(self) -> DatasetValidator:
        return DatasetValidator()

    def test_nonexistent_file_fails(self, tmp_path: Path, validator: DatasetValidator) -> None:
        result = validator.validate_file(tmp_path / "nonexistent.nc")
        assert result.is_valid is False
        assert result.checks["file_exists"] is False

    def test_too_small_file_fails(self, tmp_path: Path, validator: DatasetValidator) -> None:
        tiny = tmp_path / "tiny.nc"
        tiny.write_bytes(b"x" * 100)
        result = validator.validate_file(tiny)
        assert result.is_valid is False

    def test_valid_file_passes(self, tmp_path: Path, validator: DatasetValidator) -> None:
        ds = _make_oisst_dataset()
        path = _save_dataset(ds, tmp_path / "valid.nc")
        result = validator.validate_file(path)
        assert result.is_valid is True
        assert result.file_size_bytes > 0


# ── DatasetValidator.validate_directory ──────────────────────────────────────

class TestValidateDirectory:
    """Tests for directory-level validation."""

    def test_empty_directory_returns_empty_list(self, tmp_path: Path) -> None:
        validator = DatasetValidator()
        results = validator.validate_directory(tmp_path)
        assert results == []

    def test_finds_multiple_nc_files(self, tmp_path: Path) -> None:
        ds = _make_oisst_dataset()
        _save_dataset(ds, tmp_path / "a.nc")
        _save_dataset(ds, tmp_path / "b.nc")
        validator = DatasetValidator()
        results = validator.validate_directory(tmp_path)
        assert len(results) == 2

    def test_all_valid_files_pass(self, tmp_path: Path) -> None:
        ds = _make_oisst_dataset()
        for name in ["oisst_2020_01.nc", "oisst_2020_02.nc"]:
            _save_dataset(ds, tmp_path / name)
        validator = DatasetValidator()
        results = validator.validate_directory(tmp_path)
        assert all(r.is_valid for r in results)
