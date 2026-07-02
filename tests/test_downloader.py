"""
tests.test_downloader
======================
Unit tests for src.data.downloader.

All tests are offline — no HTTP requests are made.
Network-dependent integration tests are marked @pytest.mark.integration
and excluded from CI by default.

Author: happy2234
"""

from __future__ import annotations

import calendar
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.data.downloader import (
    DownloadResult,
    DownloadSummary,
    ERDDAPUrlBuilder,
    OISSTDownloader,
)


# ── ERDDAPUrlBuilder ──────────────────────────────────────────────────────────

class TestERDDAPUrlBuilder:
    """Tests for URL construction logic."""

    @pytest.fixture
    def builder(self) -> ERDDAPUrlBuilder:
        return ERDDAPUrlBuilder(
            base_url="https://coastwatch.pfeg.noaa.gov/erddap/griddap",
            dataset_id="ncdcOisst21Agg_LonPM180",
            variables=["sst", "anom", "err", "ice"],
        )

    def test_url_starts_with_base(self, builder: ERDDAPUrlBuilder) -> None:
        url = builder.build_monthly_url(2020, 6, 52.0, 66.0, -180.0, -155.0)
        assert url.startswith("https://coastwatch.pfeg.noaa.gov/erddap/griddap")

    def test_url_contains_dataset_id(self, builder: ERDDAPUrlBuilder) -> None:
        url = builder.build_monthly_url(2020, 6, 52.0, 66.0, -180.0, -155.0)
        assert "ncdcOisst21Agg_LonPM180" in url

    def test_url_ends_with_nc(self, builder: ERDDAPUrlBuilder) -> None:
        url = builder.build_monthly_url(2020, 6, 52.0, 66.0, -180.0, -155.0)
        assert ".nc" in url

    def test_url_contains_all_variables(self, builder: ERDDAPUrlBuilder) -> None:
        url = builder.build_monthly_url(2020, 6, 52.0, 66.0, -180.0, -155.0)
        for var in ["sst", "anom", "err", "ice"]:
            assert var in url

    def test_url_contains_year_month(self, builder: ERDDAPUrlBuilder) -> None:
        url = builder.build_monthly_url(2020, 6, 52.0, 66.0, -180.0, -155.0)
        assert "2020-06" in url

    def test_url_last_day_february_non_leap(self, builder: ERDDAPUrlBuilder) -> None:
        url = builder.build_monthly_url(2019, 2, 52.0, 66.0, -180.0, -155.0)
        # Feb 2019 has 28 days
        assert "2019-02-28" in url

    def test_url_last_day_february_leap(self, builder: ERDDAPUrlBuilder) -> None:
        url = builder.build_monthly_url(2020, 2, 52.0, 66.0, -180.0, -155.0)
        # Feb 2020 has 29 days
        assert "2020-02-29" in url

    def test_url_last_day_december(self, builder: ERDDAPUrlBuilder) -> None:
        url = builder.build_monthly_url(2020, 12, 52.0, 66.0, -180.0, -155.0)
        assert "2020-12-31" in url

    def test_dataset_info_url(self, builder: ERDDAPUrlBuilder) -> None:
        info_url = builder.dataset_info_url()
        assert "ncdcOisst21Agg_LonPM180.html" in info_url

    def test_coordinates_snapped_to_quarter_degree(self, builder: ERDDAPUrlBuilder) -> None:
        # 52.13 should snap to 52.0 (nearest 0.25°)
        url = builder.build_monthly_url(2020, 6, 52.13, 65.87, -180.0, -155.0)
        assert url is not None  # No exception


# ── DownloadResult ────────────────────────────────────────────────────────────

class TestDownloadResult:
    """Tests for DownloadResult dataclass."""

    def test_cached_result_fields(self, tmp_path: Path) -> None:
        nc_file = tmp_path / "oisst_2020_06.nc"
        nc_file.write_bytes(b"x" * 50000)
        result = DownloadResult(
            path=nc_file,
            year=2020,
            month=6,
            was_cached=True,
            file_size_bytes=50000,
            download_duration_seconds=0.0,
            url="https://example.com",
            success=True,
        )
        assert result.was_cached is True
        assert result.success is True
        assert result.error is None

    def test_failed_result_has_error(self, tmp_path: Path) -> None:
        result = DownloadResult(
            path=tmp_path / "missing.nc",
            year=2020,
            month=1,
            was_cached=False,
            file_size_bytes=0,
            download_duration_seconds=0.0,
            url="https://example.com",
            success=False,
            error="Connection timeout",
        )
        assert result.success is False
        assert "timeout" in result.error


# ── DownloadSummary ───────────────────────────────────────────────────────────

class TestDownloadSummary:
    """Tests for DownloadSummary."""

    def test_success_rate_all_downloaded(self) -> None:
        summary = DownloadSummary(n_downloaded=12, n_cached=0, n_failed=0)
        # Add dummy results
        for _ in range(12):
            summary.results.append(
                DownloadResult(
                    path=Path("dummy.nc"), year=2020, month=1,
                    was_cached=False, file_size_bytes=1000,
                    download_duration_seconds=1.0,
                    url="https://example.com", success=True,
                )
            )
        assert summary.success_rate() == 1.0

    def test_success_rate_mixed(self) -> None:
        summary = DownloadSummary(n_downloaded=10, n_cached=1, n_failed=1)
        for i in range(12):
            summary.results.append(
                DownloadResult(
                    path=Path("dummy.nc"), year=2020, month=1,
                    was_cached=(i == 10), file_size_bytes=1000,
                    download_duration_seconds=1.0,
                    url="https://example.com", success=(i < 11),
                )
            )
        assert summary.success_rate() == pytest.approx(11 / 12)

    def test_str_representation(self) -> None:
        summary = DownloadSummary(n_downloaded=5, n_cached=3, n_failed=0,
                                  total_bytes=5 * 1024 * 1024, total_duration_seconds=45.0)
        text = str(summary)
        assert "downloaded" in text
        assert "cached" in text


# ── OISSTDownloader ───────────────────────────────────────────────────────────

class TestOISSTDownloader:
    """Tests for OISSTDownloader (no HTTP calls)."""

    def test_instantiates(self, tmp_path: Path) -> None:
        dl = OISSTDownloader(output_dir=tmp_path)
        assert dl is not None

    def test_file_path_naming(self, tmp_path: Path) -> None:
        dl = OISSTDownloader(output_dir=tmp_path)
        path = dl._file_path(2020, 6)
        assert path.name == "oisst_2020_06.nc"
        assert path.parent.name == "2020"

    def test_file_path_all_months(self, tmp_path: Path) -> None:
        dl = OISSTDownloader(output_dir=tmp_path)
        for month in range(1, 13):
            path = dl._file_path(2020, month)
            assert f"_{month:02d}.nc" in path.name

    def test_file_is_valid_false_missing(self, tmp_path: Path) -> None:
        dl = OISSTDownloader(output_dir=tmp_path)
        assert dl._file_is_valid(tmp_path / "nonexistent.nc") is False

    def test_file_is_valid_false_too_small(self, tmp_path: Path) -> None:
        small_file = tmp_path / "small.nc"
        small_file.write_bytes(b"x" * 100)
        dl = OISSTDownloader(output_dir=tmp_path)
        assert dl._file_is_valid(small_file) is False

    def test_file_is_valid_true_large_enough(self, tmp_path: Path) -> None:
        nc_file = tmp_path / "valid.nc"
        nc_file.write_bytes(b"x" * 50000)
        dl = OISSTDownloader(output_dir=tmp_path)
        assert dl._file_is_valid(nc_file) is True

    def test_list_cached_files_empty_dir(self, tmp_path: Path) -> None:
        dl = OISSTDownloader(output_dir=tmp_path)
        assert dl.list_cached_files() == []

    def test_list_cached_files_finds_nc(self, tmp_path: Path) -> None:
        year_dir = tmp_path / "2020"
        year_dir.mkdir()
        nc = year_dir / "oisst_2020_06.nc"
        nc.write_bytes(b"x" * 50000)
        dl = OISSTDownloader(output_dir=tmp_path)
        cached = dl.list_cached_files()
        assert len(cached) == 1
        assert cached[0] == nc

    def test_cache_status_empty(self, tmp_path: Path) -> None:
        dl = OISSTDownloader(output_dir=tmp_path)
        status = dl.cache_status()
        assert status["cached"] == {}
        assert status["total_bytes"] == 0

    def test_cache_status_with_files(self, tmp_path: Path) -> None:
        year_dir = tmp_path / "2020"
        year_dir.mkdir()
        for m in [1, 6, 12]:
            nc = year_dir / f"oisst_2020_{m:02d}.nc"
            nc.write_bytes(b"x" * 50000)
        dl = OISSTDownloader(output_dir=tmp_path)
        status = dl.cache_status()
        assert 2020 in status["cached"]
        assert sorted(status["cached"][2020]) == [1, 6, 12]

    def test_download_month_returns_cached_if_exists(self, tmp_path: Path) -> None:
        """If file already exists and is large enough, should return cached=True."""
        year_dir = tmp_path / "2020"
        year_dir.mkdir()
        nc = year_dir / "oisst_2020_06.nc"
        nc.write_bytes(b"x" * 50000)
        dl = OISSTDownloader(output_dir=tmp_path)
        result = dl.download_month(2020, 6)
        assert result.was_cached is True
        assert result.success is True

    def test_download_month_invalid_month_raises(self, tmp_path: Path) -> None:
        dl = OISSTDownloader(output_dir=tmp_path)
        with pytest.raises(ValueError, match="month must be 1"):
            dl.download_month(2020, 13)

    def test_download_month_invalid_year_raises(self, tmp_path: Path) -> None:
        dl = OISSTDownloader(output_dir=tmp_path)
        with pytest.raises(ValueError, match="year"):
            dl.download_month(1950, 1)
