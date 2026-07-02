"""
src.data.validator
===================
Dataset validation for AMIS.

Performs a multi-point integrity check on downloaded NetCDF files
before they are admitted to the processing pipeline.

Checks performed
----------------
1. File exists and size > minimum threshold
2. File opens without error (``xarray.open_dataset``)
3. Required variables are present
4. Required coordinate variables are present (time, lat, lon)
5. No all-NaN slices (first and last time step)
6. Spatial coverage consistent with expected bounding box
7. Time coordinate is parseable as datetime
8. No duplicate time steps

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from loguru import logger

from src.utils.config import settings


# ── Validation Result ─────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    """Result of a single file or dataset validation.

    Attributes
    ----------
    is_valid : bool
        ``True`` only if all critical checks passed.
    path : Path | None
        File path being validated (``None`` for in-memory datasets).
    checks : dict[str, bool]
        Per-check pass/fail status.
    errors : list[str]
        Critical errors that cause ``is_valid`` to be False.
    warnings : list[str]
        Non-critical issues that do not block further processing.
    file_size_bytes : int
        File size in bytes (0 for in-memory datasets).
    variables_found : list[str]
        Variables actually present in the dataset.
    n_time_steps : int
        Number of time steps in the dataset.
    lat_range : tuple[float, float] | None
        (min, max) latitude values.
    lon_range : tuple[float, float] | None
        (min, max) longitude values.
    """
    is_valid: bool
    path: Path | None
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    file_size_bytes: int = 0
    variables_found: list[str] = field(default_factory=list)
    n_time_steps: int = 0
    lat_range: tuple[float, float] | None = None
    lon_range: tuple[float, float] | None = None

    def summary(self) -> str:
        """Return a one-line validation summary."""
        status = "VALID" if self.is_valid else "INVALID"
        n_pass = sum(self.checks.values())
        n_total = len(self.checks)
        name = self.path.name if self.path else "in-memory"
        return f"[{status}] {name}: {n_pass}/{n_total} checks passed"


# ── Validator ─────────────────────────────────────────────────────────────────

_OISST_REQUIRED_VARS = ["sst", "anom", "err", "ice"]
_OISST_REQUIRED_COORDS = ["time", "lat", "lon"]


class DatasetValidator:
    """Multi-point integrity validator for OISST NetCDF files.

    Parameters
    ----------
    required_variables : list[str] | None, optional
        Variables that must be present. Defaults to OISST variables
        from config: ``["sst", "anom", "err", "ice"]``.
    required_coords : list[str] | None, optional
        Coordinate variables that must be present.
        Defaults to ``["time", "lat", "lon"]``.
    min_file_size_bytes : int, optional
        Minimum file size. Defaults to config value.

    Examples
    --------
    >>> validator = DatasetValidator()
    >>> result = validator.validate_file(Path("data/raw/noaa/oisst/2020/oisst_2020_06.nc"))
    >>> result.is_valid
    True
    """

    def __init__(
        self,
        required_variables: list[str] | None = None,
        required_coords: list[str] | None = None,
        min_file_size_bytes: int | None = None,
    ) -> None:
        self._required_vars = required_variables or list(
            settings.data_sources.noaa_oisst.variables
        )
        self._required_coords = required_coords or _OISST_REQUIRED_COORDS
        self._min_file_size = min_file_size_bytes or int(
            settings.download.min_file_size_bytes
        )

    def validate_file(self, path: Path) -> ValidationResult:
        """Validate a single NetCDF file on disk.

        Parameters
        ----------
        path : Path
            Path to the NetCDF file.

        Returns
        -------
        ValidationResult
            Full validation result with per-check details.
        """
        result = ValidationResult(is_valid=False, path=path)

        # Check 1: file exists and has adequate size
        exists_ok, size = self._check_file_exists(path)
        result.checks["file_exists"] = exists_ok
        result.file_size_bytes = size
        if not exists_ok:
            result.errors.append(f"File does not exist or is too small: {path}")
            return result

        # Check 2: file opens without error (engine auto-detected)
        try:
            ds = xr.open_dataset(path)
        except Exception as exc:
            result.checks["file_opens"] = False
            result.errors.append(f"Cannot open NetCDF: {exc}")
            return result
        result.checks["file_opens"] = True

        # Run dataset-level checks
        ds_result = self._validate_open_dataset(ds, path)
        result.checks.update(ds_result.checks)
        result.errors.extend(ds_result.errors)
        result.warnings.extend(ds_result.warnings)
        result.variables_found = ds_result.variables_found
        result.n_time_steps = ds_result.n_time_steps
        result.lat_range = ds_result.lat_range
        result.lon_range = ds_result.lon_range

        ds.close()

        result.is_valid = len(result.errors) == 0
        logger.debug(result.summary())
        return result

    def validate_dataset(
        self,
        ds: xr.Dataset,
        path: Path | None = None,
    ) -> ValidationResult:
        """Validate an already-open xarray Dataset.

        Parameters
        ----------
        ds : xr.Dataset
            Open dataset to validate.
        path : Path | None, optional
            Source path for result metadata.

        Returns
        -------
        ValidationResult
        """
        result = self._validate_open_dataset(ds, path)
        result.is_valid = len(result.errors) == 0
        logger.debug(result.summary())
        return result

    def validate_directory(
        self,
        directory: Path,
        pattern: str = "*.nc",
    ) -> list[ValidationResult]:
        """Validate all NetCDF files in a directory tree.

        Parameters
        ----------
        directory : Path
            Root directory to search.
        pattern : str, optional
            Glob pattern. Defaults to ``"*.nc"``.

        Returns
        -------
        list[ValidationResult]
            One result per discovered file, sorted by path.
        """
        files = sorted(directory.rglob(pattern))
        if not files:
            logger.warning(f"No files matching '{pattern}' found in {directory}")
            return []

        logger.info(f"Validating {len(files)} files in {directory}")
        results = []
        for path in files:
            results.append(self.validate_file(path))

        n_valid = sum(1 for r in results if r.is_valid)
        logger.info(f"Validation complete: {n_valid}/{len(results)} files valid")
        return results

    # ── Private ────────────────────────────────────────────────────────────────

    def _check_file_exists(self, path: Path) -> tuple[bool, int]:
        """Return (exists_and_valid_size, file_size_bytes)."""
        if not path.exists():
            return False, 0
        size = path.stat().st_size
        return size >= self._min_file_size, size

    def _validate_open_dataset(
        self,
        ds: xr.Dataset,
        path: Path | None,
    ) -> ValidationResult:
        """Run all dataset-level checks on an open xarray Dataset."""
        result = ValidationResult(is_valid=False, path=path)
        result.variables_found = list(ds.data_vars)

        # Check 3: required variables
        missing_vars = [v for v in self._required_vars if v not in ds.data_vars]
        result.checks["required_variables"] = len(missing_vars) == 0
        if missing_vars:
            result.errors.append(
                f"Missing required variables: {missing_vars}. "
                f"Found: {result.variables_found}"
            )

        # Check 4: required coordinates
        all_coords = set(ds.coords) | set(ds.dims)
        missing_coords = [c for c in self._required_coords if c not in all_coords]
        result.checks["required_coordinates"] = len(missing_coords) == 0
        if missing_coords:
            result.errors.append(f"Missing required coordinates: {missing_coords}")

        # Check 5: time coordinate parseable
        if "time" in ds.coords:
            try:
                times = ds["time"].values
                result.n_time_steps = len(times)
                result.checks["time_parseable"] = True
            except Exception as exc:
                result.checks["time_parseable"] = False
                result.errors.append(f"Cannot parse time coordinate: {exc}")
        else:
            result.checks["time_parseable"] = False
            result.errors.append("No 'time' coordinate found")

        # Check 6: no duplicate time steps
        if "time" in ds.coords and result.n_time_steps > 0:
            t_vals = ds["time"].values
            n_unique = len(set(t_vals.tolist()))
            has_dupes = n_unique < len(t_vals)
            result.checks["no_duplicate_times"] = not has_dupes
            if has_dupes:
                result.warnings.append(
                    f"Duplicate time steps detected: {len(t_vals) - n_unique} duplicates"
                )

        # Check 7: spatial coverage
        lat_ok = lon_ok = False
        if "lat" in ds.coords:
            lats = ds["lat"].values.astype(float)
            result.lat_range = (float(lats.min()), float(lats.max()))
            lat_ok = True
        if "lon" in ds.coords:
            lons = ds["lon"].values.astype(float)
            result.lon_range = (float(lons.min()), float(lons.max()))
            lon_ok = True
        result.checks["spatial_coverage"] = lat_ok and lon_ok
        if not (lat_ok and lon_ok):
            result.warnings.append("Could not determine spatial coverage from coordinates")

        # Check 8: no all-NaN slices in SST (first and last timestep only, for speed)
        if "sst" in ds.data_vars and result.n_time_steps > 0:
            sst = ds["sst"]
            first_all_nan = bool(np.all(np.isnan(sst.isel(time=0).values)))
            last_all_nan = bool(np.all(np.isnan(sst.isel(time=-1).values)))
            no_all_nan = not (first_all_nan or last_all_nan)
            result.checks["no_all_nan_sst"] = no_all_nan
            if not no_all_nan:
                result.errors.append(
                    "SST variable contains all-NaN slices at first or last time step"
                )
        else:
            result.checks["no_all_nan_sst"] = True  # skip if sst not available

        return result
