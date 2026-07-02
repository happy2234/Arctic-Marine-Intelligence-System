"""
app.components.charts
======================
Thin wrappers connecting src.visualization.plotly_charts to Gradio.

Returns plotly Figure objects ready for gr.Plot components.
"""

from __future__ import annotations

from loguru import logger

from src.visualization.plotly_charts import (
    plot_sst_trend,
    plot_sst_anomaly,
    plot_ice_extent,
    plot_species_distribution,
    plot_feature_importance,
)

# Re-export for app page imports
__all__ = [
    "plot_sst_trend",
    "plot_sst_anomaly",
    "plot_ice_extent",
    "plot_species_distribution",
    "plot_feature_importance",
]
