"""
src.utils.config
=================
Configuration loader for AMIS.

Reads ``config/settings.yaml`` at startup and provides typed,
dot-accessible configuration throughout the application.

Example
-------
>>> from src.utils.config import settings
>>> settings.app.port
7860
>>> settings.domain.bbox.lat_min
55.0
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from loguru import logger


# ── Helpers ───────────────────────────────────────────────────────────────────

def _project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parents[2]


class _AttrDict(dict):
    """A dictionary subclass that allows attribute-style access.

    Parameters
    ----------
    *args : Any
        Positional arguments passed to ``dict``.
    **kwargs : Any
        Keyword arguments passed to ``dict``.

    Examples
    --------
    >>> d = _AttrDict({"a": {"b": 1}})
    >>> d.a.b
    1
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = _AttrDict(value)
            elif isinstance(value, list):
                self[key] = [
                    _AttrDict(item) if isinstance(item, dict) else item
                    for item in value
                ]

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(
                f"Configuration key '{name}' not found. "
                "Check config/settings.yaml."
            ) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


# ── Loader ────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_settings(config_path: Path) -> _AttrDict:
    """Load and cache the settings YAML file.

    Parameters
    ----------
    config_path : Path
        Absolute path to the ``settings.yaml`` file.

    Returns
    -------
    _AttrDict
        Nested attribute-accessible configuration object.

    Raises
    ------
    FileNotFoundError
        If the settings file does not exist at ``config_path``.
    yaml.YAMLError
        If the YAML file is malformed.
    """
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            "Ensure you are running from the project root directory."
        )
    with open(config_path, "r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    logger.debug(f"Configuration loaded from {config_path}")
    return _AttrDict(raw)


def get_settings(config_file: str = "config/settings.yaml") -> _AttrDict:
    """Return the global AMIS settings object.

    Parameters
    ----------
    config_file : str, optional
        Path to the settings file, relative to the project root.
        Defaults to ``config/settings.yaml``.

    Returns
    -------
    _AttrDict
        Nested attribute-accessible configuration object.
    """
    root = _project_root()
    config_path = root / config_file
    return _load_settings(config_path)


def get_project_root() -> Path:
    """Return the absolute path to the project root.

    Returns
    -------
    Path
        Resolved project root directory.
    """
    return _project_root()


def resolve_path(relative_path: str) -> Path:
    """Resolve a path relative to the project root.

    Parameters
    ----------
    relative_path : str
        A path string relative to the project root, e.g.
        ``"data/raw"`` or ``"models"``.

    Returns
    -------
    Path
        The absolute path.
    """
    return _project_root() / relative_path


# ── Module-level singleton ────────────────────────────────────────────────────
# Import this directly for convenient access:
#   from src.utils.config import settings
settings: _AttrDict = get_settings()
