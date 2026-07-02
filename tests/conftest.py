"""
tests/conftest.py
==================
Shared pytest fixtures for AMIS tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure project root is importable from tests/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the absolute project root path."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def config_dir(project_root: Path) -> Path:
    """Return the config/ directory path."""
    return project_root / "config"
