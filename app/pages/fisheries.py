"""
app.pages.fisheries
====================
Fisheries Survey tab.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

import gradio as gr

from app.components.cards import section_header, alert_box, placeholder_panel
from app.components.charts import plot_species_distribution


def render_fisheries_tab(controls: dict) -> dict:
    """Render the Fisheries Survey tab."""

    gr.HTML(section_header(
        title="Fisheries Survey Explorer",
        subtitle="NOAA AFSC Bottom Trawl Survey — species distribution and CPUE",
        icon_name="ship",
    ))
    gr.HTML(alert_box(
        "AFSC survey data ingestion will be implemented in Phase 2. "
        "This page shows the planned interface layout.",
        kind="info",
    ))

    # Distribution map + summary panel
    gr.HTML(section_header(title="Species Distribution Map", icon_name="map"))
    with gr.Row():
        with gr.Column(scale=2):
            survey_map = gr.HTML(
                value=placeholder_panel(
                    "Species distribution map will render here when AFSC data is available (Phase 2)",
                    height=380,
                ),
                elem_id="fisheries-survey-map",
            )
        with gr.Column(scale=1):
            gr.HTML("""
<div class="amis-card">
    <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:10px;font-weight:600;">Survey Summary</div>
    <table style="font-size:12px;color:var(--text-secondary);width:100%;border-collapse:collapse;">
        <tr style="border-bottom:1px solid var(--border);">
            <td style="padding:5px 0;color:var(--text-muted);">Survey Region</td>
            <td style="text-align:right;color:var(--text-primary);font-family:var(--font-mono);">EBS</td>
        </tr>
        <tr style="border-bottom:1px solid var(--border);">
            <td style="padding:5px 0;color:var(--text-muted);">Species</td>
            <td style="text-align:right;color:var(--text-muted);font-family:var(--font-mono);">not loaded</td>
        </tr>
        <tr style="border-bottom:1px solid var(--border);">
            <td style="padding:5px 0;color:var(--text-muted);">Year Range</td>
            <td style="text-align:right;color:var(--text-primary);font-family:var(--font-mono);">2000-2023</td>
        </tr>
        <tr style="border-bottom:1px solid var(--border);">
            <td style="padding:5px 0;color:var(--text-muted);">Total Hauls</td>
            <td style="text-align:right;color:var(--text-muted);font-family:var(--font-mono);">&mdash;</td>
        </tr>
        <tr style="border-bottom:1px solid var(--border);">
            <td style="padding:5px 0;color:var(--text-muted);">Mean CPUE (kg/km&sup2;)</td>
            <td style="text-align:right;color:var(--text-muted);font-family:var(--font-mono);">&mdash;</td>
        </tr>
        <tr>
            <td style="padding:5px 0;color:var(--text-muted);">Presence Rate</td>
            <td style="text-align:right;color:var(--text-muted);font-family:var(--font-mono);">&mdash;</td>
        </tr>
    </table>
</div>
""")

    # CPUE chart
    gr.HTML(section_header(title="CPUE Distribution", icon_name="bar-chart"))
    cpue_plot = gr.Plot(
        value=plot_species_distribution(survey_df=None, species_name="Selected Species"),
        label="Species CPUE (kg/km2)",
        elem_id="fisheries-cpue-plot",
    )

    # Annual trend placeholder
    gr.HTML(section_header(title="Annual CPUE Trend", icon_name="chart-line"))
    gr.HTML(placeholder_panel(
        "Annual CPUE trend chart will render here after data ingestion (Phase 3)",
        height=200,
    ))

    # Data table
    gr.HTML(section_header(title="Survey Records", icon_name="file-text"))
    survey_table = gr.Dataframe(
        headers=["Year", "Survey", "Species", "Latitude", "Longitude", "Depth (m)", "CPUE (kg/km2)"],
        value=[],
        label="Survey Records (first 500 rows)",
        elem_id="fisheries-data-table",
        interactive=False,
    )

    return {
        "map": survey_map,
        "cpue_plot": cpue_plot,
        "table": survey_table,
    }
