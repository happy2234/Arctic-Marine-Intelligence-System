"""
tests/test_config.py
=====================
Smoke tests for configuration loading.
"""

from __future__ import annotations

from pathlib import Path

import pytest


class TestConfigLoading:
    """Tests for src.utils.config module."""

    def test_settings_loads_without_error(self) -> None:
        """Config should load from config/settings.yaml without exception."""
        from src.utils.config import get_settings
        s = get_settings()
        assert s is not None

    def test_project_name_present(self) -> None:
        from src.utils.config import settings
        assert hasattr(settings, "project")
        assert settings.project.name == "Arctic Marine Intelligence System"

    def test_app_port_is_integer(self) -> None:
        from src.utils.config import settings
        assert isinstance(settings.app.port, int)
        assert settings.app.port > 0

    def test_domain_bbox_valid(self) -> None:
        from src.utils.config import settings
        bbox = settings.domain.bbox
        assert bbox.lat_min < bbox.lat_max
        assert -90 <= bbox.lat_min <= 90
        assert -90 <= bbox.lat_max <= 90

    def test_all_expected_sections_present(self) -> None:
        from src.utils.config import settings
        for section in ["project", "app", "domain", "paths", "data_sources",
                        "analysis", "models", "features", "visualization"]:
            assert hasattr(settings, section), f"Missing config section: {section}"

    def test_resolve_path_returns_path_object(self, project_root: Path) -> None:
        from src.utils.config import resolve_path
        p = resolve_path("config/settings.yaml")
        assert isinstance(p, Path)
        assert p.exists()

    def test_get_project_root_exists(self) -> None:
        from src.utils.config import get_project_root
        root = get_project_root()
        assert root.exists()
        assert (root / "config" / "settings.yaml").exists()

    def test_attr_dict_access(self) -> None:
        from src.utils.config import settings
        # Nested access should work — erddap_base_url replaces base_url
        url = settings.data_sources.noaa_oisst.erddap_base_url
        assert isinstance(url, str)
        assert url.startswith("http")

    def test_missing_key_raises_attribute_error(self) -> None:
        from src.utils.config import settings
        with pytest.raises(AttributeError):
            _ = settings.nonexistent_section_xyz


class TestSpeciesConfig:
    """Tests for config/species.yaml."""

    def test_species_yaml_exists(self, config_dir: Path) -> None:
        assert (config_dir / "species.yaml").exists()

    def test_species_yaml_loads(self, config_dir: Path) -> None:
        import yaml
        with open(config_dir / "species.yaml") as fh:
            data = yaml.safe_load(fh)
        assert "species" in data
        assert len(data["species"]) > 0

    def test_each_species_has_required_fields(self, config_dir: Path) -> None:
        import yaml
        with open(config_dir / "species.yaml") as fh:
            data = yaml.safe_load(fh)
        required = ["common_name", "scientific_name", "afsc_code", "family", "guild", "surveys"]
        for s in data["species"]:
            for field in required:
                assert field in s, f"Species '{s.get('common_name')}' missing field: {field}"

    def test_walleye_pollock_present(self, config_dir: Path) -> None:
        import yaml
        with open(config_dir / "species.yaml") as fh:
            data = yaml.safe_load(fh)
        names = [s["common_name"] for s in data["species"]]
        assert "Walleye Pollock" in names


class TestVariableConfig:
    """Tests for config/variables.yaml."""

    def test_variables_yaml_exists(self, config_dir: Path) -> None:
        assert (config_dir / "variables.yaml").exists()

    def test_sst_variable_defined(self, config_dir: Path) -> None:
        import yaml
        with open(config_dir / "variables.yaml") as fh:
            data = yaml.safe_load(fh)
        assert "sst" in data["variables"]
        assert "units" in data["variables"]["sst"]
        assert data["variables"]["sst"]["units"] == "°C"
