"""
src.data.loader
================
Abstract base class and stub implementations for AMIS data loaders.

Each data source (NOAA OISST, AFSC, NSIDC) has a concrete loader
that implements the :class:`DataLoader` interface. This ensures a
consistent API regardless of the underlying data format or access method.

Example
-------
>>> from src.data.loader import OISSTLoader
>>> loader = OISSTLoader()
>>> loader.is_available()
False   # Until data is downloaded
"""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

from src.utils.config import settings, resolve_path


# ── Abstract Base ─────────────────────────────────────────────────────────────

class DataLoader(abc.ABC):
    """Abstract base class for all AMIS data loaders.

    Subclasses must implement :meth:`load`, :meth:`is_available`,
    and :meth:`describe`.

    Parameters
    ----------
    data_dir : Path | None, optional
        Override the default data directory. If ``None``, uses
        the path from ``config/settings.yaml``.
    """

    def __init__(self, data_dir: Path | None = None) -> None:
        self._data_dir = data_dir or resolve_path(settings.paths.data_raw)
        self._processed_dir = resolve_path(settings.paths.data_processed)
        logger.debug(f"{self.__class__.__name__} initialised (data_dir={self._data_dir})")

    @property
    def name(self) -> str:
        """Human-readable dataset name."""
        return self.__class__.__name__

    @abc.abstractmethod
    def load(self, **kwargs: Any) -> Any:
        """Load the dataset and return it.

        Parameters
        ----------
        **kwargs : Any
            Loader-specific keyword arguments (e.g. year range,
            species code, variable name).

        Returns
        -------
        Any
            Loaded dataset — typically a ``pd.DataFrame`` or
            ``xr.Dataset`` depending on the source.

        Raises
        ------
        FileNotFoundError
            If required data files are not present locally.
        RuntimeError
            If the remote data source is unreachable.
        """

    @abc.abstractmethod
    def is_available(self) -> bool:
        """Check whether the dataset is available locally.

        Returns
        -------
        bool
            ``True`` if local data files exist and are non-empty.
        """

    @abc.abstractmethod
    def describe(self) -> dict[str, Any]:
        """Return a metadata dictionary describing the dataset.

        Returns
        -------
        dict[str, Any]
            Keys typically include: ``name``, ``source``, ``temporal_range``,
            ``spatial_resolution``, ``variables``, ``format``.
        """

    def __repr__(self) -> str:
        available = "✓" if self.is_available() else "✗"
        return f"<{self.__class__.__name__} available={available}>"


# ── NOAA OISST ────────────────────────────────────────────────────────────────

class OISSTLoader(DataLoader):
    """Loader for NOAA OISST v2.1 sea surface temperature data.

    Opens cached monthly NetCDF files using ``xarray.open_mfdataset``
    and returns a lazily loaded Dataset. Data must be downloaded first
    via :class:`src.data.downloader.OISSTDownloader`.

    Parameters
    ----------
    data_dir : Path | None, optional
        Override the default OISST cache directory.
    """

    def __init__(self, data_dir: Path | None = None) -> None:
        from src.utils.config import resolve_path
        self._oisst_dir = (
            data_dir
            if data_dir is not None
            else resolve_path(settings.paths.data_raw_oisst)
        )
        super().__init__(data_dir=data_dir)
        logger.debug(f"OISSTLoader OISST dir: {self._oisst_dir}")

    def load(
        self,
        year: int | None = None,
        years: list[int] | None = None,
        lat_min: float | None = None,
        lat_max: float | None = None,
        lon_min: float | None = None,
        lon_max: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Load cached OISST NetCDF files.

        Parameters
        ----------
        year : int | None, optional
            Single calendar year to load.
        years : list[int] | None, optional
            Multiple years to load. Ignored if ``year`` is specified.
        lat_min, lat_max : float | None, optional
            Latitude slice bounds. If None, no spatial subsetting is applied.
        lon_min, lon_max : float | None, optional
            Longitude slice bounds.

        Returns
        -------
        xr.Dataset
            Lazily loaded xarray Dataset with dimensions (time, zlev, lat, lon)
            and variables sst, anom, err, ice.

        Raises
        ------
        FileNotFoundError
            If no cached NetCDF files are found for the requested years.
        """
        import xarray as xr

        if year is not None:
            years_to_load = [year]
        elif years is not None:
            years_to_load = sorted(years)
        else:
            # Load all cached years
            years_to_load = None

        paths = self._find_nc_files(years_to_load)
        if not paths:
            target = f"year(s) {years_to_load}" if years_to_load else "any year"
            raise FileNotFoundError(
                f"No cached OISST NetCDF files found for {target}. "
                f"Run OISSTDownloader first."
            )

        logger.info(f"Opening {len(paths)} OISST NetCDF file(s) ...")
        ds = xr.open_mfdataset(
            paths,
            combine="by_coords",
            engine="netcdf4",
            chunks={"time": 31},
        )

        # Optional spatial subsetting
        sel_kwargs: dict = {}
        if lat_min is not None and lat_max is not None:
            sel_kwargs["lat"] = slice(lat_min, lat_max)
        if lon_min is not None and lon_max is not None:
            sel_kwargs["lon"] = slice(lon_min, lon_max)
        if sel_kwargs:
            ds = ds.sel(**sel_kwargs)

        logger.info(f"Loaded OISST dataset: {ds.dims}")
        return ds

    def is_available(self) -> bool:
        """Return True if any cached OISST NetCDF files exist."""
        if not self._oisst_dir.exists():
            return False
        files = list(self._oisst_dir.rglob("oisst_*.nc"))
        return len(files) > 0

    def describe(self) -> dict[str, Any]:
        cfg = settings.data_sources.noaa_oisst
        return {
            "name": cfg.name,
            "version": cfg.version,
            "description": str(cfg.description),
            "provider": cfg.provider,
            "official_website": cfg.official_website,
            "erddap_url": f"{cfg.erddap_base_url}/{cfg.dataset_id}.html",
            "temporal_resolution": cfg.temporal_resolution,
            "spatial_resolution": f"{cfg.spatial_resolution_deg}°",
            "variables": list(cfg.variables),
            "temporal_range": list(cfg.temporal_range),
            "local_available": self.is_available(),
            "storage_path": str(self._oisst_dir),
            "format": "NetCDF-4",
            "license": cfg.license,
            "citation": cfg.citation,
            "doi": cfg.doi,
        }

    def _find_nc_files(self, years: list[int] | None) -> list[Path]:
        """Discover cached NetCDF files, optionally filtered by year."""
        if not self._oisst_dir.exists():
            return []
        if years is None:
            return sorted(self._oisst_dir.rglob("oisst_*.nc"))
        paths = []
        for y in years:
            year_dir = self._oisst_dir / str(y)
            paths.extend(sorted(year_dir.glob("oisst_*.nc")))
        return paths


# ── NOAA AFSC ────────────────────────────────────────────────────────────────

class AFSCLoader(DataLoader):
    """Loader for NOAA AFSC Bottom Trawl Survey data.

    Fetches species catch records, CPUE (kg/km²), and haul
    metadata from the AFSC FOSS ODS API. Covers the Eastern
    Bering Sea (EBS), Northern Bering Sea (NBS), Gulf of Alaska
    (GOA), and Aleutian Islands (AI) surveys.

    Notes
    -----
    Implementation pending Phase 2.
    """

    def load(
        self,
        survey: str = "EBS",
        species_code: int | None = None,
        year_range: tuple[int, int] = (2000, 2023),
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Load AFSC survey catch records.

        Parameters
        ----------
        survey : str, optional
            Survey region code. One of ``"EBS"``, ``"NBS"``,
            ``"GOA"``, ``"AI"``. Defaults to ``"EBS"``.
        species_code : int | None, optional
            AFSC species code. If ``None``, loads all species.
        year_range : tuple[int, int], optional
            Inclusive year range to load.

        Returns
        -------
        pd.DataFrame
            Tidy DataFrame with columns: ``year``, ``latitude``,
            ``longitude``, ``depth_m``, ``species_code``,
            ``species_name``, ``cpue_kg_km2``.

        Raises
        ------
        NotImplementedError
            Phase 2 implementation pending.
        """
        logger.warning(
            "AFSCLoader.load() is a stub. Data ingestion will be "
            "implemented in Phase 2."
        )
        raise NotImplementedError("AFSC loader not yet implemented (Phase 2).")

    def is_available(self) -> bool:
        pattern = list(self._data_dir.glob("afsc_survey_*.parquet"))
        return len(pattern) > 0

    def describe(self) -> dict[str, Any]:
        cfg = settings.data_sources.noaa_afsc
        return {
            "name": cfg.name,
            "description": cfg.description,
            "source": cfg.base_url,
            "surveys": list(cfg.surveys),
            "temporal_range": list(cfg.temporal_range),
            "local_available": self.is_available(),
            "format": "Parquet",
        }


# ── NSIDC Sea Ice ─────────────────────────────────────────────────────────────

class SeaIceLoader(DataLoader):
    """Loader for NSIDC Sea Ice Index monthly data.

    Downloads monthly sea ice extent and area values (million km²)
    from the NSIDC Sea Ice Index v3. Hemisphere: Northern.

    Notes
    -----
    Implementation pending Phase 2.
    """

    def load(
        self,
        year_range: tuple[int, int] = (1979, 2023),
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Load monthly sea ice extent records.

        Parameters
        ----------
        year_range : tuple[int, int], optional
            Inclusive year range. Defaults to the full record.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: ``year``, ``month``,
            ``extent_million_km2``, ``area_million_km2``.

        Raises
        ------
        NotImplementedError
            Phase 2 implementation pending.
        """
        logger.warning(
            "SeaIceLoader.load() is a stub. Data ingestion will be "
            "implemented in Phase 2."
        )
        raise NotImplementedError("Sea ice loader not yet implemented (Phase 2).")

    def is_available(self) -> bool:
        path = self._data_dir / "seaice_monthly_NH.csv"
        return path.exists() and path.stat().st_size > 0

    def describe(self) -> dict[str, Any]:
        cfg = settings.data_sources.nsidc_sea_ice
        return {
            "name": cfg.name,
            "description": cfg.description,
            "source": cfg.base_url,
            "temporal_resolution": cfg.temporal_resolution,
            "spatial_resolution": f"{cfg.spatial_resolution_km} km",
            "variables": list(cfg.variables),
            "temporal_range": list(cfg.temporal_range),
            "local_available": self.is_available(),
            "format": "CSV",
        }
