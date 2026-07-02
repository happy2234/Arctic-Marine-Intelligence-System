"""
tests.test_provenance
======================
Unit tests for src.provenance.record.

Author: happy2234
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.provenance.record import ProvenanceRecord, ProvenanceTracker


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_record(**overrides) -> ProvenanceRecord:
    """Return a minimal valid ProvenanceRecord."""
    defaults = dict(
        dataset_name="NOAA OISST v2.1",
        dataset_version="2.1",
        dataset_doi="10.1175/JCLI-D-20-0166.1",
        provider="NOAA NCEI",
        download_url="https://coastwatch.pfeg.noaa.gov/erddap/griddap/ncdcOisst21Agg_LonPM180.html",
        processing_timestamp="2026-07-02T14:00:00+00:00",
        pipeline_version="2.0",
        amis_version="0.2.0",
        python_version="3.11.0",
        key_library_versions={"numpy": "1.26.4", "xarray": "2024.6.0"},
        processing_module="ClimateStatistics",
        bbox={"lat_min": 52.0, "lat_max": 66.0, "lon_min": -180.0, "lon_max": -155.0},
        year_range=[2000, 2023],
        n_files_processed=24,
    )
    defaults.update(overrides)
    return ProvenanceRecord(**defaults)


# ── ProvenanceRecord ──────────────────────────────────────────────────────────

class TestProvenanceRecord:
    """Tests for the ProvenanceRecord dataclass."""

    def test_to_dict_has_all_fields(self) -> None:
        record = _make_record()
        d = record.to_dict()
        for key in [
            "dataset_name", "dataset_version", "dataset_doi", "provider",
            "processing_timestamp", "pipeline_version", "amis_version",
            "python_version", "key_library_versions", "processing_module",
            "bbox", "year_range", "n_files_processed",
        ]:
            assert key in d, f"Missing key: {key}"

    def test_to_json_is_valid_json(self) -> None:
        record = _make_record()
        json_str = record.to_json()
        parsed = json.loads(json_str)
        assert parsed["dataset_name"] == "NOAA OISST v2.1"

    def test_to_json_indent_applied(self) -> None:
        record = _make_record()
        json_str = record.to_json(indent=4)
        assert "    " in json_str  # 4-space indent

    def test_bbox_preserved(self) -> None:
        bbox = {"lat_min": 52.0, "lat_max": 66.0, "lon_min": -180.0, "lon_max": -155.0}
        record = _make_record(bbox=bbox)
        assert record.bbox["lat_min"] == 52.0

    def test_output_files_default_empty(self) -> None:
        record = _make_record()
        assert record.output_files == []

    def test_git_commit_default_none(self) -> None:
        record = _make_record()
        assert record.git_commit is None

    def test_notes_default_empty(self) -> None:
        record = _make_record()
        assert record.notes == ""

    def test_year_range_stored(self) -> None:
        record = _make_record(year_range=[2010, 2020])
        assert record.year_range == [2010, 2020]

    def test_library_versions_stored(self) -> None:
        libs = {"numpy": "1.26.4", "xarray": "2024.6.0", "scipy": "1.13.0"}
        record = _make_record(key_library_versions=libs)
        assert record.key_library_versions["numpy"] == "1.26.4"


# ── ProvenanceTracker ─────────────────────────────────────────────────────────

class TestProvenanceTracker:
    """Tests for ProvenanceTracker."""

    @pytest.fixture
    def tracker(self, tmp_path: Path) -> ProvenanceTracker:
        return ProvenanceTracker(output_dir=tmp_path)

    def test_instantiates(self, tmp_path: Path) -> None:
        tracker = ProvenanceTracker(output_dir=tmp_path)
        assert tracker is not None

    def test_create_record_returns_record(self, tracker: ProvenanceTracker) -> None:
        record = tracker.create_record(
            processing_module="ClimateStatistics",
            bbox={"lat_min": 52.0, "lat_max": 66.0, "lon_min": -180.0, "lon_max": -155.0},
            year_range=[2000, 2023],
            n_files_processed=24,
        )
        assert isinstance(record, ProvenanceRecord)

    def test_create_record_timestamp_present(self, tracker: ProvenanceTracker) -> None:
        record = tracker.create_record(
            processing_module="TestModule",
            bbox={}, year_range=[2020, 2020], n_files_processed=1,
        )
        assert record.processing_timestamp != ""

    def test_create_record_python_version(self, tracker: ProvenanceTracker) -> None:
        import sys
        record = tracker.create_record(
            processing_module="Test", bbox={}, year_range=[2020, 2020], n_files_processed=1,
        )
        assert record.python_version == sys.version.split()[0]

    def test_create_record_has_library_versions(self, tracker: ProvenanceTracker) -> None:
        record = tracker.create_record(
            processing_module="Test", bbox={}, year_range=[2020, 2020], n_files_processed=1,
        )
        assert "numpy" in record.key_library_versions

    def test_save_creates_json_file(self, tracker: ProvenanceTracker, tmp_path: Path) -> None:
        record = _make_record()
        path = tracker.save(record, stem="test_run")
        assert path.exists()
        assert path.suffix == ".json"
        assert "provenance" in path.name

    def test_save_json_is_parseable(self, tracker: ProvenanceTracker, tmp_path: Path) -> None:
        record = _make_record()
        path = tracker.save(record, stem="test_run")
        content = json.loads(path.read_text())
        assert content["dataset_name"] == "NOAA OISST v2.1"

    def test_save_with_subdir_creates_subdir(
        self, tracker: ProvenanceTracker, tmp_path: Path
    ) -> None:
        record = _make_record()
        path = tracker.save(record, stem="test_run", subdir="2020")
        assert (tmp_path / "2020").is_dir()
        assert path.parent.name == "2020"

    def test_load_roundtrip(self, tracker: ProvenanceTracker) -> None:
        record = _make_record()
        path = tracker.save(record, stem="roundtrip_test")
        loaded = tracker.load(path)
        assert loaded.dataset_name == record.dataset_name
        assert loaded.pipeline_version == record.pipeline_version
        assert loaded.year_range == record.year_range
        assert loaded.bbox == record.bbox

    def test_load_nonexistent_raises(self, tracker: ProvenanceTracker, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            tracker.load(tmp_path / "does_not_exist.json")

    def test_list_records_empty(self, tracker: ProvenanceTracker) -> None:
        assert tracker.list_records() == []

    def test_list_records_finds_saved_files(self, tracker: ProvenanceTracker) -> None:
        record = _make_record()
        tracker.save(record, stem="run_a")
        tracker.save(record, stem="run_b")
        records = tracker.list_records()
        assert len(records) == 2


class TestProvenanceStaticHelpers:
    """Tests for static helper methods."""

    def test_get_library_versions_returns_dict(self) -> None:
        versions = ProvenanceTracker.get_library_versions()
        assert isinstance(versions, dict)
        assert "numpy" in versions
        assert "xarray" in versions

    def test_get_library_versions_numpy_not_unknown(self) -> None:
        versions = ProvenanceTracker.get_library_versions()
        assert versions["numpy"] != "unknown"

    def test_get_git_commit_returns_str_or_none(self) -> None:
        commit = ProvenanceTracker.get_git_commit()
        assert commit is None or isinstance(commit, str)

    def test_get_git_commit_length_if_present(self) -> None:
        commit = ProvenanceTracker.get_git_commit()
        if commit is not None:
            assert 1 <= len(commit) <= 16  # short hash


class TestProvenanceFigureAnnotation:
    """Tests for attach_to_figure."""

    def test_attach_to_figure_returns_figure(self, tmp_path: Path) -> None:
        import plotly.graph_objects as go
        tracker = ProvenanceTracker(output_dir=tmp_path)
        fig = go.Figure(go.Scatter(x=[1, 2, 3], y=[4, 5, 6]))
        record = _make_record()
        result = tracker.attach_to_figure(fig, record)
        # Should return the same figure object (mutated)
        assert result is fig

    def test_attach_to_figure_adds_annotation(self, tmp_path: Path) -> None:
        import plotly.graph_objects as go
        tracker = ProvenanceTracker(output_dir=tmp_path)
        fig = go.Figure()
        record = _make_record()
        tracker.attach_to_figure(fig, record)
        assert len(fig.layout.annotations) == 1

    def test_annotation_contains_dataset_name(self, tmp_path: Path) -> None:
        import plotly.graph_objects as go
        tracker = ProvenanceTracker(output_dir=tmp_path)
        fig = go.Figure()
        record = _make_record()
        tracker.attach_to_figure(fig, record)
        annotation_text = fig.layout.annotations[0].text
        assert "OISST" in annotation_text
