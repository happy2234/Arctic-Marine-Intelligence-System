"""
app.components.maps
====================
Map component helpers for Gradio HTML embedding.
"""

from __future__ import annotations

from src.visualization.maps import (
    build_arctic_basemap,
    add_sst_layer,
    add_species_layer,
    map_to_html,
    build_placeholder_map_html,
)

__all__ = [
    "build_arctic_basemap",
    "add_sst_layer",
    "add_species_layer",
    "map_to_html",
    "build_placeholder_map_html",
]
