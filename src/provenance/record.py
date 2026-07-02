"""
src.provenance.record
======================
Research provenance record for AMIS.

Every analysis run creates a :class:`ProvenanceRecord` that is serialised
to JSON alongside each output artefact. This guarantees that every figure,
CSV, and summary is fully traceable back to its source data and software state.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from loguru import logger

from src.utils.config import settings


# ── Provenance Record ─────────────────────────────────────────────────────────

@dataclass
class ProvenanceRecord:
    """Full provenance record for a single AMIS pipeline output.

    Attributes
    ----------
    dataset_name : str
        Human-readable dataset name (e.g., "NOAA OISST v2.1").
    dataset_version : str
        Dataset version string.
    dataset_doi : str
        Dataset DOI (or "N/A" if not applicable).
    provider : str
        Data provider name.
    download_url : str
        Official data download URL.
    download_timestamp : str
        ISO 8601 timestamp when the raw data was downloaded
        (or "unknown" if unavailable).
    processing_timestamp : str
        ISO 8601 timestamp when this analysis was run.
    pipeline_version : str
        AMIS pipeline version (from config).
    amis_version : str
        AMIS software version (from config).
    python_version : str
        Python version used.
    key_library_versions : dict[str, str]
        Versions of key scientific libraries (numpy, xarray, scipy, etc.).
    git_commit : str | None
        Git commit hash at time of processing (None if not in a git repo).
    processing_module : str
        Name of the module/class that produced this output.
    bbox : dict[str, float]
        Spatial bounding box used for extraction.
    year_range : list[int]
        [start_year, end_year] of the analysis period.
    n_files_processed : int
        Number of source files consumed.
    output_files : list[str]
        Paths of files produced by this pipeline run.
    notes : str
        Free-text notes.
    """
    dataset_name: str
    dataset_version: str
    dataset_doi: str
    provider: str
    download_url: str
    processing_timestamp: str
    pipeline_version: str
    amis_version: str
    python_version: str
    key_library_versions: dict[str, str]
    processing_module: str
    bbox: dict[str, float]
    year_range: list[int]
    n_files_processed: int
    output_files: list[str] = field(default_factory=list)
    download_timestamp: str = "unknown"
    git_commit: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialise the record to a plain dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialise the record to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


# ── Provenance Tracker ────────────────────────────────────────────────────────

class ProvenanceTracker:
    """Creates, saves, and loads :class:`ProvenanceRecord` objects.

    This is the primary interface for provenance management across AMIS.

    Parameters
    ----------
    output_dir : Path | None, optional
        Directory for saving provenance JSON files.
        Defaults to ``outputs/provenance/`` from config.

    Examples
    --------
    >>> tracker = ProvenanceTracker()
    >>> record = tracker.create_record(
    ...     processing_module="ClimateStatistics",
    ...     bbox=extractor.get_bbox(),
    ...     year_range=[2000, 2023],
    ...     n_files_processed=24,
    ... )
    >>> path = tracker.save(record, stem="sst_trend_2000_2023")
    """

    def __init__(self, output_dir: Path | None = None) -> None:
        from src.utils.config import resolve_path
        self._output_dir = (
            output_dir
            if output_dir is not None
            else resolve_path(settings.paths.outputs_provenance)
        )

    def create_record(
        self,
        processing_module: str,
        bbox: dict[str, float],
        year_range: list[int],
        n_files_processed: int,
        output_files: list[str] | None = None,
        notes: str = "",
    ) -> ProvenanceRecord:
        """Create a provenance record populated with current environment info.

        Parameters
        ----------
        processing_module : str
            Name of the module/class that produced this output.
        bbox : dict[str, float]
            Spatial bounding box (lat/lon bounds).
        year_range : list[int]
            [start_year, end_year].
        n_files_processed : int
            Number of source NetCDF files consumed.
        output_files : list[str] | None, optional
            Paths of generated output files.
        notes : str, optional
            Free-text notes.

        Returns
        -------
        ProvenanceRecord
        """
        oisst_cfg = settings.data_sources.noaa_oisst
        proj_cfg = settings.project

        return ProvenanceRecord(
            dataset_name=str(oisst_cfg.name),
            dataset_version=str(oisst_cfg.version),
            dataset_doi=str(oisst_cfg.doi),
            provider=str(oisst_cfg.provider),
            download_url=f"{oisst_cfg.erddap_base_url}/{oisst_cfg.dataset_id}.html",
            processing_timestamp=datetime.now(timezone.utc).isoformat(),
            pipeline_version=str(proj_cfg.pipeline_version),
            amis_version=str(proj_cfg.version),
            python_version=sys.version.split()[0],
            key_library_versions=self.get_library_versions(),
            git_commit=self.get_git_commit(),
            processing_module=processing_module,
            bbox=bbox,
            year_range=year_range,
            n_files_processed=n_files_processed,
            output_files=output_files or [],
            notes=notes,
        )

    def save(
        self,
        record: ProvenanceRecord,
        stem: str,
        subdir: str | None = None,
    ) -> Path:
        """Save a provenance record as a JSON file.

        Parameters
        ----------
        record : ProvenanceRecord
            Record to save.
        stem : str
            Filename stem (without extension).
            The file will be named ``{stem}.provenance.json``.
        subdir : str | None, optional
            Subdirectory within the provenance output dir.

        Returns
        -------
        Path
            Path to the saved JSON file.
        """
        target_dir = self._output_dir / subdir if subdir else self._output_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"{stem}.provenance.json"
        path.write_text(record.to_json(), encoding="utf-8")
        logger.debug(f"Provenance record saved: {path}")
        return path

    def load(self, path: Path) -> ProvenanceRecord:
        """Load a provenance record from a JSON file.

        Parameters
        ----------
        path : Path
            Path to a ``.provenance.json`` file.

        Returns
        -------
        ProvenanceRecord

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        if not path.exists():
            raise FileNotFoundError(f"Provenance file not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return ProvenanceRecord(**data)

    def attach_to_figure(
        self,
        fig: go.Figure,
        record: ProvenanceRecord,
    ) -> go.Figure:
        """Add a provenance annotation to a Plotly figure.

        Adds a subtle footer annotation with dataset, version, and
        processing timestamp.

        Parameters
        ----------
        fig : go.Figure
            Plotly figure to annotate.
        record : ProvenanceRecord
            Provenance record to attach.

        Returns
        -------
        go.Figure
            The same figure with annotation added.
        """
        ts = record.processing_timestamp[:19].replace("T", " ")
        annotation_text = (
            f"Source: {record.dataset_name} · "
            f"AMIS v{record.amis_version} · "
            f"Pipeline v{record.pipeline_version} · "
            f"Processed: {ts} UTC"
        )
        fig.add_annotation(
            text=annotation_text,
            xref="paper",
            yref="paper",
            x=0.0,
            y=-0.08,
            showarrow=False,
            font=dict(size=9, color="rgba(148,163,184,0.7)"),
            align="left",
            xanchor="left",
        )
        return fig

    def list_records(self) -> list[Path]:
        """List all saved provenance record files.

        Returns
        -------
        list[Path]
            Sorted list of ``.provenance.json`` file paths.
        """
        if not self._output_dir.exists():
            return []
        return sorted(self._output_dir.rglob("*.provenance.json"))

    # ── Static helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def get_git_commit() -> str | None:
        """Return the current git commit hash, or None if unavailable.

        Returns
        -------
        str | None
            Short (8-char) commit hash, or None.
        """
        try:
            result = subprocess.run(
                ["git", "rev-parse", "--short=8", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return None

    @staticmethod
    def get_library_versions() -> dict[str, str]:
        """Return versions of key scientific libraries.

        Returns
        -------
        dict[str, str]
            ``{library_name: version_string}``
        """
        import importlib.metadata

        libraries = [
            "numpy", "pandas", "xarray", "scipy",
            "netCDF4", "requests", "gradio",
        ]
        versions: dict[str, str] = {
            "python": sys.version.split()[0],
            "platform": platform.system(),
        }
        for lib in libraries:
            try:
                versions[lib] = importlib.metadata.version(lib)
            except Exception:
                versions[lib] = "unknown"
        return versions
