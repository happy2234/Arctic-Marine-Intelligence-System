"""
app.pages.forecast
===================
Species Distribution Forecast tab.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

import gradio as gr

from app.components.cards import section_header, alert_box, placeholder_panel
from app.components.charts import plot_feature_importance


def render_forecast_tab(controls: dict) -> dict:
    """Render the Species Forecast tab."""

    gr.HTML(section_header(
        title="Species Distribution Forecast",
        subtitle="Machine learning forecast of Arctic fisheries distribution",
        icon_name="chart-line",
    ))
    gr.HTML(alert_box(
        "Species forecasting requires Phase 2 (data) and Phase 4 (ML pipeline). "
        "This page shows the planned forecast interface.",
        kind="warning",
    ))

    gr.HTML(section_header(title="Model Configuration", icon_name="settings"))
    gr.HTML("""
<div class="amis-card">
    <table style="font-size:12px;color:var(--text-secondary);width:100%;border-collapse:collapse;">
        <thead><tr style="border-bottom:1px solid var(--border);">
            <th style="text-align:left;padding:5px 0;font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em;">Parameter</th>
            <th style="text-align:right;padding:5px 0;font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em;">Value</th>
        </tr></thead>
        <tbody>
            <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;color:var(--text-muted);">Model</td><td style="text-align:right;font-family:var(--font-mono);color:var(--text-primary);">Random Forest</td></tr>
            <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;color:var(--text-muted);">Task</td><td style="text-align:right;font-family:var(--font-mono);color:var(--text-primary);">Classification</td></tr>
            <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;color:var(--text-muted);">Features</td><td style="text-align:right;font-family:var(--font-mono);color:var(--text-primary);">8 + lag terms</td></tr>
            <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;color:var(--text-muted);">Training status</td><td style="text-align:right;font-family:var(--font-mono);color:var(--accent-amber);">Not trained</td></tr>
            <tr><td style="padding:5px 0;color:var(--text-muted);">Forecast year</td><td style="text-align:right;font-family:var(--font-mono);color:var(--accent-blue);">2025</td></tr>
        </tbody>
    </table>
</div>
""")

    gr.HTML(section_header(title="Forecast Distribution Map", icon_name="map"))
    with gr.Row():
        with gr.Column(scale=2):
            forecast_map = gr.HTML(
                value=placeholder_panel(
                    "Forecast distribution map will appear here after model training (Phase 4)",
                    height=360,
                ),
                elem_id="forecast-map",
            )
        with gr.Column(scale=1):
            gr.HTML("""
<div class="amis-card">
    <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:10px;font-weight:600;">Model Performance</div>
    <table style="font-size:12px;width:100%;border-collapse:collapse;">
        <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;color:var(--text-muted);">ROC-AUC</td><td style="text-align:right;font-family:var(--font-mono);color:var(--text-muted);">&mdash;</td></tr>
        <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;color:var(--text-muted);">Precision</td><td style="text-align:right;font-family:var(--font-mono);color:var(--text-muted);">&mdash;</td></tr>
        <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;color:var(--text-muted);">Recall</td><td style="text-align:right;font-family:var(--font-mono);color:var(--text-muted);">&mdash;</td></tr>
        <tr><td style="padding:5px 0;color:var(--text-muted);">R&sup2;</td><td style="text-align:right;font-family:var(--font-mono);color:var(--text-muted);">&mdash;</td></tr>
    </table>
</div>
""")

    gr.HTML(section_header(title="Feature Importance", icon_name="bar-chart"))
    importance_plot = gr.Plot(
        value=plot_feature_importance(importances=None),
        label="Feature Importances",
        elem_id="forecast-feature-importance-plot",
    )

    return {"map": forecast_map, "importance": importance_plot}
