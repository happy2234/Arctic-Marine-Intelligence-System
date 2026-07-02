"""
src.utils.logging
==================
Logging setup for AMIS using loguru.

Call ``setup_logging()`` once at application startup. After that,
all modules should obtain a logger via::

    from loguru import logger

and use it directly — loguru uses a global logger with module
context automatically inferred.

Example
-------
>>> from src.utils.logging import setup_logging
>>> setup_logging()
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml
from loguru import logger


def setup_logging(
    config_file: str = "config/logging.yaml",
    level_override: str | None = None,
) -> None:
    """Configure loguru handlers from the logging YAML file.

    This function removes the default loguru handler and replaces it
    with handlers defined in ``config/logging.yaml``.

    Parameters
    ----------
    config_file : str, optional
        Path to the logging configuration file, relative to the
        project root. Defaults to ``config/logging.yaml``.
    level_override : str | None, optional
        If provided, overrides the log level for all handlers.
        Useful for ``--debug`` CLI flags.

    Notes
    -----
    The outputs log file directory (``outputs/``) must exist.
    This function creates it automatically if missing.
    """
    root = Path(__file__).resolve().parents[2]
    config_path = root / config_file

    # Ensure outputs directory exists for the file sink
    (root / "outputs").mkdir(parents=True, exist_ok=True)

    # Remove the default loguru handler
    logger.remove()

    if not config_path.exists():
        # Fallback: simple stderr logger
        logger.add(
            sys.stderr,
            level=level_override or "INFO",
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{line}</cyan> — "
                "<level>{message}</level>"
            ),
            colorize=True,
        )
        logger.warning(
            f"Logging config not found at {config_path}. Using defaults."
        )
        return

    with open(config_path, "r", encoding="utf-8") as fh:
        config: dict[str, Any] = yaml.safe_load(fh)

    loguru_config = config.get("loguru", {})
    handlers = loguru_config.get("handlers", [])
    module_levels: dict[str, str] = loguru_config.get("module_levels", {})

    for handler in handlers:
        sink = handler.pop("sink", "stderr")
        level = level_override or handler.pop("level", "INFO")

        if sink == "stderr":
            sink = sys.stderr
        elif sink == "stdout":
            sink = sys.stdout
        else:
            # File path — resolve relative to project root
            sink_path = root / sink
            sink_path.parent.mkdir(parents=True, exist_ok=True)
            sink = str(sink_path)

        logger.add(sink, level=level, **handler)

    # Apply module-level overrides (suppress noisy third-party libs)
    for module_name, level in module_levels.items():
        logger.disable(module_name) if level == "DISABLED" else None

    logger.debug("Logging configured successfully.")
