"""
src.data.extractor
===================
Spatial extraction and subsetting for AMIS.

Provides the :class:`BeringSeaExtractor` which subsets global or large-domain
xarray Datasets to the configured Bering Sea bounding box.

All bounding box values are read from ``config/settings.yaml`` under the
``bering_sea.bbox`` key.  Coordinates are never hardcoded.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import xarray as xr
from loguru import logger

from src.utils.config import settings


# ── Extraction Result ─────────────────────────────────────────────────────────

@dataclass
class ExtractionResult:
    """Result of a spatial extraction operation.

    Attributes
    ----------
    dataset : xr.Dataset
        The spatially subset xarray Dataset.
    lat_min, lat_max : float
        Applied latitude bounds.
    lon_min, lon_max : float
        Applied longitude bounds.
    n_lat_points : int
        Number of latitude grid points after subsetting.
    n_lon_points : int
        Number of longitude grid points after subsetting.
    n_time_steps : int
        Number of time steps in the subset.
    variables : list[str]
        Variables present in the subset dataset.
    coverage_fraction : float
        Fraction of spatial grid cells that are non-NaN for SST
        (averaged across time). Values range 0.0–1.0.
    """
    dataset: xr.Dataset
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    n_lat_points: int
    n_lon_points: int
    n_time_steps: int
    variables: list[str]
    coverage_fraction: float

    def __str__(self) -> str:
        return (
            f"ExtractionResult("
            f"lat=[{self.lat_min:.2f}, {self.lat_max:.2f}], "
            f"lon=[{self.lon_min:.2f}, {self.lon_max:.2f}], "
            f"grid={self.n_lat_points}x{self.n_lon_points}, "
            f"time={self.n_time_steps}, "
            f"coverage={self.coverage_fraction:.1%})"
        )


# ── Extractor ─────────────────────────────────────────────────────────────────

_SEASON_MONTHS: dict[str, list[int]] = {
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
}


class BeringSeaExtractor:
    """Spatially subsets xarray Datasets to the Bering Sea domain.

    The bounding box is read from ``settings.bering_sea.bbox``.
    No coordinates are hardcoded.

    Parameters
    ----------
    bbox_override : dict | None, optional
        Override the config bounding box.
        Keys: ``lat_min``, ``lat_max``, ``lon_min``, ``lon_max``.

    Examples
    --------
    >>> import xarray as xr
    >>> extractor = BeringSeaExtractor()
    >>> ds = xr.open_mfdataset("data/raw/noaa/oisst/2020/*.nc")
    >>> result = extractor.extract(ds)
    >>> result.n_lat_points
    57
    """

    def __init__(self, bbox_override: dict | None = None) -> None:
        bbox_cfg = settings.bering_sea.bbox
        self._lat_min = float(bbox_override["lat_min"] if bbox_override else bbox_cfg.lat_min)
        self._lat_max = float(bbox_override["lat_max"] if bbox_override else bbox_cfg.lat_max)
        self._lon_min = float(bbox_override["lon_min"] if bbox_override else bbox_cfg.lon_min)
        self._lon_max = float(bbox_override["lon_max"] if bbox_override else bbox_cfg.lon_max)
        logger.debug(
            f"BeringSeaExtractor: lat=[{self._lat_min},{self._lat_max}], "
            f"lon=[{self._lon_min},{self._lon_max}]"
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def extract(self, ds: xr.Dataset) -> ExtractionResult:
        """Subset a dataset to the Bering Sea bounding box.

        Supports datasets with coordinate names ``lat``/``lon``
        (OISST convention) or ``latitude``/``longitude`` (CMEMS convention).

        Parameters
        ----------
        ds : xr.Dataset
            Input dataset. Must have spatial and time coordinates.

        Returns
        -------
        ExtractionResult
            Subset dataset plus extraction metadata.

        Raises
        ------
        ValueError
            If no recognised lat/lon coordinates are found.
        """
        lat_name, lon_name = self._detect_coord_names(ds)
        subset = ds.sel(
            {
                lat_name: slice(self._lat_min, self._lat_max),
                lon_name: slice(self._lon_min, self._lon_max),
            }
        )

        n_lat = int(subset[lat_name].size)
        n_lon = int(subset[lon_name].size)
        n_time = int(subset["time"].size) if "time" in subset.coords else 0

        # Compute coverage fraction from SST if available
        coverage = self._compute_coverage(subset)

        result = ExtractionResult(
            dataset=subset,
            lat_min=self._lat_min,
            lat_max=self._lat_max,
            lon_min=self._lon_min,
            lon_max=self._lon_max,
            n_lat_points=n_lat,
            n_lon_points=n_lon,
            n_time_steps=n_time,
            variables=list(subset.data_vars),
            coverage_fraction=coverage,
        )
        logger.debug(str(result))
        return result

    def extract_monthly_mean(self, ds: xr.Dataset) -> xr.Dataset:
        """Subset and then compute monthly means.

        Parameters
        ----------
        ds : xr.Dataset
            Daily input dataset.

        Returns
        -------
        xr.Dataset
            Monthly-mean dataset with ``year`` and ``month`` dimensions
            (via ``xr.Dataset.resample``).
        """
        extraction = self.extract(ds)
        subset = extraction.dataset
        monthly = subset.resample(time="1ME").mean(skipna=True)
        logger.debug(f"Monthly mean computed: {monthly['time'].size} months")
        return monthly

    def extract_seasonal_mean(
        self,
        ds: xr.Dataset,
        season: Literal["DJF", "MAM", "JJA", "SON"],
    ) -> xr.Dataset:
        """Subset and compute a seasonal mean.

        Parameters
        ----------
        ds : xr.Dataset
            Daily or monthly input dataset.
        season : str
            One of ``"DJF"`` (winter), ``"MAM"`` (spring),
            ``"JJA"`` (summer), ``"SON"`` (autumn).

        Returns
        -------
        xr.Dataset
            Seasonal-mean dataset.

        Raises
        ------
        ValueError
            If ``season`` is not one of the four standard seasons.
        """
        if season not in _SEASON_MONTHS:
            raise ValueError(f"season must be one of {list(_SEASON_MONTHS)}, got '{season}'")

        extraction = self.extract(ds)
        subset = extraction.dataset
        months = _SEASON_MONTHS[season]

        seasonal = subset.sel(time=subset["time"].dt.month.isin(months))
        seasonal_mean = seasonal.mean(dim="time", skipna=True)
        logger.debug(f"Seasonal mean ({season}) computed")
        return seasonal_mean

    def get_bbox(self) -> dict[str, float]:
        """Return the configured bounding box as a plain dict.

        Returns
        -------
        dict
            ``{"lat_min": ..., "lat_max": ..., "lon_min": ..., "lon_max": ...}``
        """
        return {
            "lat_min": self._lat_min,
            "lat_max": self._lat_max,
            "lon_min": self._lon_min,
            "lon_max": self._lon_max,
        }

    # ── Private ────────────────────────────────────────────────────────────────

    @staticmethod
    def _detect_coord_names(ds: xr.Dataset) -> tuple[str, str]:
        """Detect lat/lon coordinate names from the dataset.

        Supports OISST (``lat``/``lon``) and CMEMS (``latitude``/``longitude``).

        Parameters
        ----------
        ds : xr.Dataset
            Input dataset.

        Returns
        -------
        tuple[str, str]
            ``(lat_name, lon_name)``

        Raises
        ------
        ValueError
            If no recognised coordinate pair is found.
        """
        coord_keys = set(ds.coords) | set(ds.dims)
        if "lat" in coord_keys and "lon" in coord_keys:
            return "lat", "lon"
        if "latitude" in coord_keys and "longitude" in coord_keys:
            return "latitude", "longitude"
        if "y" in coord_keys and "x" in coord_keys:
            return "y", "x"
        raise ValueError(
            f"Cannot detect lat/lon coordinate names. "
            f"Available: {sorted(coord_keys)}"
        )

    @staticmethod
    def _compute_coverage(subset: xr.Dataset) -> float:
        """Compute the non-NaN fraction of SST across the subset."""
        if "sst" not in subset.data_vars:
            return float("nan")
        sst = subset["sst"]
        total = sst.size
        if total == 0:
            return 0.0
        n_valid = int(np.count_nonzero(~np.isnan(sst.values)))
        return n_valid / total
