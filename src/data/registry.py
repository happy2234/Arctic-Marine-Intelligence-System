"""
src.data.registry
==================
Dataset registry for AMIS.

Maps dataset identifiers to their full scientific metadata records and
loader classes. Provides a unified interface for querying availability,
full provenance metadata, and data access.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from src.data.loader import AFSCLoader, DataLoader, OISSTLoader, SeaIceLoader
from src.utils.config import settings, resolve_path


# ── Dataset Metadata Record ───────────────────────────────────────────────────

@dataclass
class DatasetMetadata:
    """Full scientific metadata for a registered dataset.

    Attributes
    ----------
    key : str
        Registry key (e.g., ``"oisst"``).
    name : str
        Human-readable dataset name.
    version : str
        Dataset version.
    provider : str
        Data provider name.
    official_website : str
        Provider's official dataset page URL.
    license : str
        Data license.
    citation : str
        Preferred citation string.
    doi : str | None
        Dataset DOI (None if not assigned).
    variables : list[str]
        Variable names available in this dataset.
    temporal_resolution : str
        Temporal sampling interval (e.g., "daily", "monthly").
    temporal_range : list[str]
        [start_date, end_date_or_null].
    spatial_resolution : str
        Spatial resolution description.
    storage_path : Path
        Local root directory for this dataset.
    enabled : bool
        Whether this dataset is currently active for download.
    status : str
        One of ``"available"``, ``"pending"``, ``"not_configured"``.
    """
    key: str
    name: str
    version: str
    provider: str
    official_website: str
    license: str
    citation: str
    doi: str | None
    variables: list[str]
    temporal_resolution: str
    temporal_range: list[str]
    spatial_resolution: str
    storage_path: Path
    enabled: bool
    status: str = "not_configured"

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict for JSON serialisation."""
        return {
            "key": self.key,
            "name": self.name,
            "version": self.version,
            "provider": self.provider,
            "official_website": self.official_website,
            "license": self.license,
            "citation": self.citation,
            "doi": self.doi,
            "variables": self.variables,
            "temporal_resolution": self.temporal_resolution,
            "temporal_range": self.temporal_range,
            "spatial_resolution": self.spatial_resolution,
            "storage_path": str(self.storage_path),
            "enabled": self.enabled,
            "status": self.status,
        }

    def disk_usage_bytes(self) -> int:
        """Return total bytes used by locally stored files for this dataset."""
        if not self.storage_path.exists():
            return 0
        return sum(
            f.stat().st_size
            for f in self.storage_path.rglob("*")
            if f.is_file()
        )

    def disk_usage_mb(self) -> float:
        """Return disk usage in megabytes."""
        return self.disk_usage_bytes() / (1024 ** 2)


# ── Dataset metadata definitions ──────────────────────────────────────────────

def _build_metadata() -> dict[str, DatasetMetadata]:
    """Build the metadata registry from config values."""
    oisst_cfg = settings.data_sources.noaa_oisst
    afsc_cfg = settings.data_sources.noaa_afsc
    nsidc_cfg = settings.data_sources.nsidc_sea_ice

    return {
        "oisst": DatasetMetadata(
            key="oisst",
            name=str(oisst_cfg.name),
            version=str(oisst_cfg.version),
            provider=str(oisst_cfg.provider),
            official_website=str(oisst_cfg.official_website),
            license=str(oisst_cfg.license),
            citation=str(oisst_cfg.citation),
            doi=str(oisst_cfg.doi) if oisst_cfg.doi else None,
            variables=list(oisst_cfg.variables),
            temporal_resolution=str(oisst_cfg.temporal_resolution),
            temporal_range=[str(t) for t in oisst_cfg.temporal_range],
            spatial_resolution=f"{oisst_cfg.spatial_resolution_deg}°",
            storage_path=resolve_path(settings.paths.data_raw_oisst),
            enabled=bool(oisst_cfg.enabled),
        ),
        "afsc": DatasetMetadata(
            key="afsc",
            name=str(afsc_cfg.name),
            version=str(afsc_cfg.version),
            provider=str(afsc_cfg.provider),
            official_website=str(afsc_cfg.official_website),
            license=str(afsc_cfg.license),
            citation=str(afsc_cfg.citation),
            doi=None,
            variables=["station", "species", "cpue", "depth", "latitude", "longitude"],
            temporal_resolution="annual survey",
            temporal_range=[str(t) for t in afsc_cfg.temporal_range],
            spatial_resolution="station-level (~20 km grid)",
            storage_path=resolve_path(settings.paths.data_raw_afsc),
            enabled=bool(afsc_cfg.enabled),
        ),
        "sea_ice": DatasetMetadata(
            key="sea_ice",
            name=str(nsidc_cfg.name),
            version=str(nsidc_cfg.version),
            provider=str(nsidc_cfg.provider),
            official_website=str(nsidc_cfg.official_website),
            license=str(nsidc_cfg.license),
            citation=str(nsidc_cfg.citation),
            doi=str(nsidc_cfg.doi) if nsidc_cfg.doi else None,
            variables=list(nsidc_cfg.variables),
            temporal_resolution=str(nsidc_cfg.temporal_resolution),
            temporal_range=[str(t) for t in nsidc_cfg.temporal_range],
            spatial_resolution=f"{nsidc_cfg.spatial_resolution_km} km",
            storage_path=resolve_path(settings.paths.data_raw_nsidc),
            enabled=bool(nsidc_cfg.enabled),
        ),
    }


_LOADER_MAP: dict[str, type[DataLoader]] = {
    "oisst": OISSTLoader,
    "afsc": AFSCLoader,
    "sea_ice": SeaIceLoader,
}


# ── Registry ──────────────────────────────────────────────────────────────────

class DataRegistry:
    """Central registry of all AMIS data sources.

    Combines loader instances with full scientific metadata.
    Provides a single point of access for all dataset-related information.

    Examples
    --------
    >>> from src.data.registry import registry
    >>> registry.list_datasets()
    ['oisst', 'afsc', 'sea_ice']
    >>> registry.full_metadata('oisst').citation
    'Huang, B., et al. ...'
    """

    def __init__(self) -> None:
        self._loaders: dict[str, DataLoader] = {
            key: cls() for key, cls in _LOADER_MAP.items()
        }
        self._metadata: dict[str, DatasetMetadata] = _build_metadata()

        # Update status based on local availability
        for key, meta in self._metadata.items():
            if self._loaders[key].is_available():
                meta.status = "available"
            elif meta.enabled:
                meta.status = "pending"
            else:
                meta.status = "not_configured"

        logger.debug(
            f"DataRegistry initialised with {len(self._loaders)} datasets: "
            + ", ".join(self._loaders.keys())
        )

    def list_datasets(self) -> list[str]:
        """Return registered dataset keys."""
        return list(self._loaders.keys())

    def get_loader(self, dataset_id: str) -> DataLoader:
        """Return the loader for a dataset key.

        Raises
        ------
        KeyError
            If ``dataset_id`` is not registered.
        """
        if dataset_id not in self._loaders:
            raise KeyError(
                f"Unknown dataset: '{dataset_id}'. "
                f"Registered: {self.list_datasets()}"
            )
        return self._loaders[dataset_id]

    def is_available(self, dataset_id: str) -> bool:
        """Return True if the dataset has local files."""
        return self.get_loader(dataset_id).is_available()

    def full_metadata(self, dataset_id: str) -> DatasetMetadata:
        """Return the full :class:`DatasetMetadata` for a dataset.

        Raises
        ------
        KeyError
        """
        if dataset_id not in self._metadata:
            raise KeyError(f"Unknown dataset: '{dataset_id}'")
        return self._metadata[dataset_id]

    def describe(self, dataset_id: str) -> dict[str, Any]:
        """Return a plain dict of metadata for a dataset."""
        meta = self.full_metadata(dataset_id)
        d = meta.to_dict()
        d["local_available"] = self.is_available(dataset_id)
        d["disk_usage_mb"] = round(meta.disk_usage_mb(), 2)
        return d

    def status_report(self) -> dict[str, dict[str, Any]]:
        """Return a status report for all datasets."""
        return {key: self.describe(key) for key in self._loaders}

    def refresh_status(self) -> None:
        """Re-check local availability for all datasets."""
        for key, meta in self._metadata.items():
            if self._loaders[key].is_available():
                meta.status = "available"
            elif meta.enabled:
                meta.status = "pending"
            else:
                meta.status = "not_configured"
        logger.debug("DataRegistry status refreshed")

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{k}={self._metadata[k].status}" for k in self._loaders
        )
        return f"<DataRegistry [{parts}]>"


# ── Module-level singleton ────────────────────────────────────────────────────
registry: DataRegistry = DataRegistry()
