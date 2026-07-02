"""
src.data.downloader
====================
NOAA OISST v2.1 downloader for AMIS.

Downloads monthly NetCDF subsets from the NOAA ERDDAP server at
``coastwatch.pfeg.noaa.gov`` for a configurable spatial bounding box.

Design principles
-----------------
- Never re-downloads files that already exist and pass size validation.
- Retries failed requests with exponential backoff.
- Streams large files in chunks to bound memory usage.
- Logs structured progress at INFO level.
- All URLs are constructed deterministically from config — no hardcoded values.

Data policy
-----------
Downloaded files are stored in ``data/raw/noaa/oisst/`` and are never
redistributed. AMIS only exposes derived statistics and visualizations,
not raw NetCDF data.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

import calendar
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterator

import requests
from loguru import logger
from tqdm import tqdm

from src.utils.config import settings, resolve_path


# ── Download Result ───────────────────────────────────────────────────────────

@dataclass
class DownloadResult:
    """Result of a single file download operation.

    Attributes
    ----------
    path : Path
        Local path where the file was saved.
    year : int
        Year of the downloaded data.
    month : int
        Month of the downloaded data.
    was_cached : bool
        ``True`` if the file already existed and was not re-downloaded.
    file_size_bytes : int
        Size of the downloaded (or existing) file in bytes.
    download_duration_seconds : float
        Duration of the HTTP request in seconds (0 if cached).
    url : str
        ERDDAP URL that was (or would have been) fetched.
    success : bool
        Whether the file is now available locally.
    error : str | None
        Error message if download failed.
    """
    path: Path
    year: int
    month: int
    was_cached: bool
    file_size_bytes: int
    download_duration_seconds: float
    url: str
    success: bool
    error: str | None = None


@dataclass
class DownloadSummary:
    """Aggregate summary for a multi-file download operation.

    Attributes
    ----------
    results : list[DownloadResult]
        Individual file download results.
    n_downloaded : int
        Number of newly downloaded files.
    n_cached : int
        Number of files already present locally.
    n_failed : int
        Number of failed downloads.
    total_bytes : int
        Total bytes downloaded (excluding cached files).
    total_duration_seconds : float
        Wall-clock time for the entire operation.
    """
    results: list[DownloadResult] = field(default_factory=list)
    n_downloaded: int = 0
    n_cached: int = 0
    n_failed: int = 0
    total_bytes: int = 0
    total_duration_seconds: float = 0.0

    def success_rate(self) -> float:
        """Return the fraction of successful files (cached + downloaded)."""
        total = len(self.results)
        return (self.n_downloaded + self.n_cached) / total if total > 0 else 0.0

    def __str__(self) -> str:
        mb = self.total_bytes / (1024 ** 2)
        return (
            f"DownloadSummary: {self.n_downloaded} downloaded, "
            f"{self.n_cached} cached, {self.n_failed} failed "
            f"({mb:.1f} MB in {self.total_duration_seconds:.1f}s)"
        )


# ── ERDDAP URL Builder ────────────────────────────────────────────────────────

class ERDDAPUrlBuilder:
    """Constructs NOAA ERDDAP griddap subset URLs for OISST v2.1.

    Parameters
    ----------
    base_url : str
        ERDDAP griddap base URL (from config).
    dataset_id : str
        ERDDAP dataset identifier.
    variables : list[str]
        Variables to include in the request.
    """

    def __init__(
        self,
        base_url: str,
        dataset_id: str,
        variables: list[str],
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._dataset_id = dataset_id
        self._variables = variables

    def build_monthly_url(
        self,
        year: int,
        month: int,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
    ) -> str:
        """Build an ERDDAP griddap URL for one month of OISST data.

        The URL requests daily data for all days in the specified month,
        subset to the bounding box, at the surface depth level (0.0 m).

        Parameters
        ----------
        year : int
            Year (e.g., 2020).
        month : int
            Month (1–12).
        lat_min, lat_max : float
            Latitude bounds in decimal degrees (WGS84).
        lon_min, lon_max : float
            Longitude bounds in decimal degrees (PM180 convention).

        Returns
        -------
        str
            Full ERDDAP request URL.

        Examples
        --------
        >>> builder = ERDDAPUrlBuilder(...)
        >>> url = builder.build_monthly_url(2020, 1, 52.0, 66.0, -180.0, -155.0)
        """
        last_day = calendar.monthrange(year, month)[1]
        t_start = f"{year:04d}-{month:02d}-01T12:00:00Z"
        t_end = f"{year:04d}-{month:02d}-{last_day:02d}T12:00:00Z"

        # Snap coordinates to OISST 0.25° grid
        lat_min_snap = round(lat_min * 4) / 4
        lat_max_snap = round(lat_max * 4) / 4
        lon_min_snap = round(lon_min * 4) / 4
        lon_max_snap = round(lon_max * 4) / 4

        # Build dimension constraints for each variable
        dim_constraint = (
            f"[({t_start}):1:({t_end})]"
            f"[(0.0):1:(0.0)]"
            f"[({lat_min_snap}):1:({lat_max_snap})]"
            f"[({lon_min_snap}):1:({lon_max_snap})]"
        )

        variable_parts = "&".join(
            f"{var}{dim_constraint}" for var in self._variables
        )

        url = (
            f"{self._base_url}/{self._dataset_id}.nc"
            f"?{variable_parts}"
        )
        return url

    def dataset_info_url(self) -> str:
        """Return the ERDDAP dataset info page URL."""
        return f"{self._base_url}/{self._dataset_id}.html"


# ── Downloader ────────────────────────────────────────────────────────────────

class OISSTDownloader:
    """Downloads NOAA OISST v2.1 monthly NetCDF files for the Bering Sea.

    Files are stored in ``data/raw/noaa/oisst/YYYY/oisst_YYYY_MM.nc``.
    Existing valid files are never re-downloaded.

    Parameters
    ----------
    output_dir : Path | None, optional
        Override the default raw data directory for OISST.
        If ``None``, uses ``paths.data_raw_oisst`` from config.

    Examples
    --------
    >>> dl = OISSTDownloader()
    >>> result = dl.download_month(2020, 6)
    >>> result.success
    True
    """

    def __init__(self, output_dir: Path | None = None) -> None:
        self._output_dir = (
            output_dir
            if output_dir is not None
            else resolve_path(settings.paths.data_raw_oisst)
        )
        cfg = settings.data_sources.noaa_oisst
        dl_cfg = settings.download

        self._url_builder = ERDDAPUrlBuilder(
            base_url=cfg.erddap_base_url,
            dataset_id=cfg.dataset_id,
            variables=list(cfg.variables),
        )
        self._max_retries = int(dl_cfg.max_retries)
        self._backoff = float(dl_cfg.retry_backoff_seconds)
        self._timeout = int(dl_cfg.timeout_seconds)
        self._chunk_size = int(dl_cfg.chunk_size_bytes)
        self._min_file_size = int(dl_cfg.min_file_size_bytes)
        self._show_progress = bool(dl_cfg.show_progress)

        bbox = settings.bering_sea.bbox
        self._lat_min = float(bbox.lat_min)
        self._lat_max = float(bbox.lat_max)
        self._lon_min = float(bbox.lon_min)
        self._lon_max = float(bbox.lon_max)

        logger.debug(
            f"OISSTDownloader initialised. Output: {self._output_dir}, "
            f"BBox: lat=[{self._lat_min},{self._lat_max}], "
            f"lon=[{self._lon_min},{self._lon_max}]"
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def download_month(
        self,
        year: int,
        month: int,
        bbox_override: dict | None = None,
    ) -> DownloadResult:
        """Download one month of OISST data.

        Parameters
        ----------
        year : int
            Year to download.
        month : int
            Month to download (1–12).
        bbox_override : dict | None, optional
            Override the bounding box from config.
            Keys: ``lat_min``, ``lat_max``, ``lon_min``, ``lon_max``.

        Returns
        -------
        DownloadResult
            Download result including path, size, and cache status.
        """
        if not 1 <= month <= 12:
            raise ValueError(f"month must be 1–12, got {month}")
        if year < 1981 or year > date.today().year:
            raise ValueError(f"year {year} is out of valid range (1981–present)")

        lat_min = bbox_override.get("lat_min", self._lat_min) if bbox_override else self._lat_min
        lat_max = bbox_override.get("lat_max", self._lat_max) if bbox_override else self._lat_max
        lon_min = bbox_override.get("lon_min", self._lon_min) if bbox_override else self._lon_min
        lon_max = bbox_override.get("lon_max", self._lon_max) if bbox_override else self._lon_max

        dest_path = self._file_path(year, month)
        url = self._url_builder.build_monthly_url(
            year, month, lat_min, lat_max, lon_min, lon_max
        )

        # Skip if already cached and valid
        if self._file_is_valid(dest_path):
            logger.debug(f"Cache hit: {dest_path.name}")
            return DownloadResult(
                path=dest_path,
                year=year,
                month=month,
                was_cached=True,
                file_size_bytes=dest_path.stat().st_size,
                download_duration_seconds=0.0,
                url=url,
                success=True,
            )

        logger.info(f"Downloading OISST {year}-{month:02d} ...")
        return self._download_with_retry(url, dest_path, year, month)

    def download_year(
        self,
        year: int,
        months: list[int] | None = None,
    ) -> list[DownloadResult]:
        """Download all (or selected) months for a given year.

        Parameters
        ----------
        year : int
            Year to download.
        months : list[int] | None, optional
            Months to download. Defaults to all 12 months.

        Returns
        -------
        list[DownloadResult]
            One result per month.
        """
        months = months or list(range(1, 13))
        results = []
        for month in months:
            result = self.download_month(year, month)
            results.append(result)
        return results

    def download_years(
        self,
        years: list[int] | None = None,
    ) -> DownloadSummary:
        """Download all benchmark years defined in config.

        Parameters
        ----------
        years : list[int] | None, optional
            Override the benchmark years from config.

        Returns
        -------
        DownloadSummary
            Aggregate summary of all download operations.
        """
        years = years or list(settings.download.benchmark_years)
        summary = DownloadSummary()
        t_start = time.monotonic()

        logger.info(f"Starting multi-year OISST download: {years}")
        for year in years:
            logger.info(f"--- Year {year} ---")
            year_results = self.download_year(year)
            for r in year_results:
                summary.results.append(r)
                if not r.success:
                    summary.n_failed += 1
                elif r.was_cached:
                    summary.n_cached += 1
                else:
                    summary.n_downloaded += 1
                    summary.total_bytes += r.file_size_bytes

        summary.total_duration_seconds = time.monotonic() - t_start
        logger.info(str(summary))
        return summary

    def list_cached_files(self) -> list[Path]:
        """Return all valid cached OISST NetCDF files.

        Returns
        -------
        list[Path]
            Sorted list of existing NetCDF file paths.
        """
        if not self._output_dir.exists():
            return []
        files = sorted(self._output_dir.rglob("oisst_*.nc"))
        return [f for f in files if self._file_is_valid(f)]

    def cache_status(self) -> dict[str, dict[int, list[int]]]:
        """Return a structured report of which years/months are cached.

        Returns
        -------
        dict
            ``{"cached": {year: [months]}, "total_bytes": int}``
        """
        cached: dict[int, list[int]] = {}
        total_bytes = 0
        for path in self.list_cached_files():
            # Parse year and month from filename: oisst_YYYY_MM.nc
            parts = path.stem.split("_")
            if len(parts) == 3:
                try:
                    y, m = int(parts[1]), int(parts[2])
                    cached.setdefault(y, []).append(m)
                    total_bytes += path.stat().st_size
                except ValueError:
                    pass
        return {"cached": cached, "total_bytes": total_bytes}

    # ── Private helpers ─────────────────────────────────────────────────────────

    def _file_path(self, year: int, month: int) -> Path:
        """Return the canonical local path for a monthly OISST file."""
        year_dir = self._output_dir / str(year)
        year_dir.mkdir(parents=True, exist_ok=True)
        return year_dir / f"oisst_{year:04d}_{month:02d}.nc"

    def _file_is_valid(self, path: Path) -> bool:
        """Return True if file exists and exceeds the minimum size threshold."""
        return path.exists() and path.stat().st_size >= self._min_file_size

    def _download_with_retry(
        self,
        url: str,
        dest_path: Path,
        year: int,
        month: int,
    ) -> DownloadResult:
        """Download a file with exponential-backoff retry logic.

        Parameters
        ----------
        url : str
            ERDDAP URL to fetch.
        dest_path : Path
            Local destination path.
        year : int
            Data year (for result metadata).
        month : int
            Data month (for result metadata).

        Returns
        -------
        DownloadResult
        """
        last_error: str | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                t_start = time.monotonic()
                n_bytes = self._stream_download(url, dest_path)
                duration = time.monotonic() - t_start

                logger.info(
                    f"Downloaded {dest_path.name}: "
                    f"{n_bytes / 1024:.1f} KB in {duration:.1f}s"
                )
                return DownloadResult(
                    path=dest_path,
                    year=year,
                    month=month,
                    was_cached=False,
                    file_size_bytes=n_bytes,
                    download_duration_seconds=duration,
                    url=url,
                    success=True,
                )

            except Exception as exc:
                last_error = str(exc)
                if attempt < self._max_retries:
                    wait = self._backoff * (2 ** (attempt - 1))
                    logger.warning(
                        f"Download attempt {attempt}/{self._max_retries} failed "
                        f"for {dest_path.name}: {exc}. Retrying in {wait:.0f}s..."
                    )
                    time.sleep(wait)
                else:
                    logger.error(
                        f"All {self._max_retries} download attempts failed "
                        f"for {dest_path.name}: {exc}"
                    )
                # Remove partial file if it exists
                if dest_path.exists():
                    dest_path.unlink()

        return DownloadResult(
            path=dest_path,
            year=year,
            month=month,
            was_cached=False,
            file_size_bytes=0,
            download_duration_seconds=0.0,
            url=url,
            success=False,
            error=last_error,
        )

    def _stream_download(self, url: str, dest_path: Path) -> int:
        """Stream a URL to a file in chunks.

        Parameters
        ----------
        url : str
            URL to fetch.
        dest_path : Path
            Destination file path.

        Returns
        -------
        int
            Number of bytes written.

        Raises
        ------
        requests.HTTPError
            If the server returns a non-2xx status code.
        IOError
            If writing to disk fails.
        """
        with requests.get(url, stream=True, timeout=self._timeout) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0)) or None

            n_bytes = 0
            tmp_path = dest_path.with_suffix(".nc.tmp")

            with open(tmp_path, "wb") as fh:
                if self._show_progress:
                    progress = tqdm(
                        total=total,
                        unit="B",
                        unit_scale=True,
                        desc=dest_path.name,
                        leave=False,
                    )
                for chunk in resp.iter_content(chunk_size=self._chunk_size):
                    if chunk:
                        fh.write(chunk)
                        n_bytes += len(chunk)
                        if self._show_progress:
                            progress.update(len(chunk))
                if self._show_progress:
                    progress.close()

            # Atomic rename — avoids leaving partial files visible
            tmp_path.rename(dest_path)
            return n_bytes


# ── CLI entry point ───────────────────────────────────────────────────────────

def _cli() -> None:
    """Minimal CLI for manual integration testing.

    Usage:
        python -m src.data.downloader --year 2020 --month 6
        python -m src.data.downloader --years 2010 2015 2020
    """
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    from src.utils.logging import setup_logging
    setup_logging()

    parser = argparse.ArgumentParser(description="AMIS OISST Downloader")
    parser.add_argument("--year", type=int, help="Single year to download")
    parser.add_argument("--month", type=int, help="Single month (requires --year)")
    parser.add_argument("--years", type=int, nargs="+", help="Multiple years")
    args = parser.parse_args()

    dl = OISSTDownloader()

    if args.year and args.month:
        result = dl.download_month(args.year, args.month)
        print(f"Result: success={result.success}, path={result.path}, cached={result.was_cached}")
    elif args.year:
        results = dl.download_year(args.year)
        ok = sum(1 for r in results if r.success)
        print(f"Year {args.year}: {ok}/12 months successful")
    elif args.years:
        summary = dl.download_years(args.years)
        print(summary)
    else:
        parser.print_help()


if __name__ == "__main__":
    _cli()
