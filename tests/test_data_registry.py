"""
tests/test_data_registry.py
=============================
Smoke tests for the data registry and loaders.
"""

from __future__ import annotations

import pytest


class TestDataRegistry:
    """Tests for src.data.registry.DataRegistry."""

    def test_registry_instantiates(self) -> None:
        from src.data.registry import DataRegistry
        r = DataRegistry()
        assert r is not None

    def test_module_level_singleton_exists(self) -> None:
        from src.data.registry import registry
        assert registry is not None

    def test_list_datasets_returns_expected_keys(self) -> None:
        from src.data.registry import registry
        datasets = registry.list_datasets()
        assert "oisst" in datasets
        assert "afsc" in datasets
        assert "sea_ice" in datasets

    def test_get_loader_returns_loader_instance(self) -> None:
        from src.data.registry import registry
        from src.data.loader import DataLoader
        loader = registry.get_loader("oisst")
        assert isinstance(loader, DataLoader)

    def test_get_loader_unknown_key_raises(self) -> None:
        from src.data.registry import registry
        with pytest.raises(KeyError):
            registry.get_loader("nonexistent_dataset_xyz")

    def test_is_available_returns_bool(self) -> None:
        from src.data.registry import registry
        for key in registry.list_datasets():
            result = registry.is_available(key)
            assert isinstance(result, bool)

    def test_describe_returns_dict(self) -> None:
        from src.data.registry import registry
        for key in registry.list_datasets():
            desc = registry.describe(key)
            assert isinstance(desc, dict)
            assert "name" in desc

    def test_status_report_covers_all_datasets(self) -> None:
        from src.data.registry import registry
        report = registry.status_report()
        for key in registry.list_datasets():
            assert key in report


class TestLoaders:
    """Tests for individual data loader stubs."""

    def test_oisst_loader_instantiates(self) -> None:
        from src.data.loader import OISSTLoader
        loader = OISSTLoader()
        assert loader is not None

    def test_afsc_loader_instantiates(self) -> None:
        from src.data.loader import AFSCLoader
        loader = AFSCLoader()
        assert loader is not None

    def test_sea_ice_loader_instantiates(self) -> None:
        from src.data.loader import SeaIceLoader
        loader = SeaIceLoader()
        assert loader is not None

    def test_oisst_load_raises_when_no_cache(self) -> None:
        """OISSTLoader.load() raises FileNotFoundError when no local files exist."""
        from src.data.loader import OISSTLoader
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            loader = OISSTLoader(data_dir=Path(tmp))
            with pytest.raises(FileNotFoundError):
                loader.load(year=2020)

    def test_afsc_load_raises_not_implemented(self) -> None:
        from src.data.loader import AFSCLoader
        loader = AFSCLoader()
        with pytest.raises(NotImplementedError):
            loader.load()

    def test_sea_ice_load_raises_not_implemented(self) -> None:
        from src.data.loader import SeaIceLoader
        loader = SeaIceLoader()
        with pytest.raises(NotImplementedError):
            loader.load()

    def test_oisst_describe_has_required_keys(self) -> None:
        from src.data.loader import OISSTLoader
        desc = OISSTLoader().describe()
        for key in ["name", "description", "erddap_url", "temporal_resolution",
                    "variables", "local_available", "license", "citation"]:
            assert key in desc, f"Missing key in OISSTLoader.describe(): {key}"

    def test_loader_repr_shows_availability(self) -> None:
        from src.data.loader import OISSTLoader
        repr_str = repr(OISSTLoader())
        assert "OISSTLoader" in repr_str
        assert ("✓" in repr_str or "✗" in repr_str)
