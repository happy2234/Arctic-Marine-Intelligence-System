"""
app.pages.explainability
=========================
Model Explainability tab.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

import gradio as gr

from app.components.cards import section_header, alert_box, placeholder_panel
from app.components.charts import plot_feature_importance


def render_explainability_tab(controls: dict) -> dict:
    """Render the Model Explainability tab."""

    gr.HTML(section_header(
        title="Model Explainability",
        subtitle="SHAP-based interpretation of species distribution forecasts",
        icon_name="search",
    ))
    gr.HTML(alert_box(
        "SHAP explanations require a trained model (Phase 4). "
        "This page shows the planned explainability interface.",
        kind="warning",
    ))

    # Global importance
    gr.HTML(section_header(title="Global Feature Importance", icon_name="bar-chart"))
    gr.HTML("""
<div class="research-summary" style="margin-bottom:12px;">
    <strong>Global importance</strong> shows which environmental variables most strongly
    influence the model's predictions across all survey hauls. Mean absolute SHAP values
    are used to rank features. Variables such as sea surface temperature and ice
    concentration are expected to dominate for Arctic species with strong thermal affinities.
</div>
""")
    with gr.Row():
        global_importance_plot = gr.Plot(
            value=plot_feature_importance(importances=None, title="Global Feature Importance (mean |SHAP|)"),
            label="Global SHAP Importance",
            elem_id="xai-global-importance-plot",
        )
        gr.HTML("""
<div class="amis-card" style="min-width:200px;">
    <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:10px;font-weight:600;">Expected Top Drivers</div>
    <table style="font-size:12px;width:100%;border-collapse:collapse;color:var(--text-secondary);">
        <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;font-family:var(--font-mono);color:var(--accent-blue);">01</td><td style="padding:5px 0 5px 10px;">Sea Surface Temperature</td></tr>
        <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;font-family:var(--font-mono);color:var(--accent-blue);">02</td><td style="padding:5px 0 5px 10px;">SST Anomaly</td></tr>
        <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;font-family:var(--font-mono);color:var(--accent-blue);">03</td><td style="padding:5px 0 5px 10px;">Ice Concentration</td></tr>
        <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;font-family:var(--font-mono);color:var(--accent-blue);">04</td><td style="padding:5px 0 5px 10px;">Depth</td></tr>
        <tr><td style="padding:5px 0;font-family:var(--font-mono);color:var(--accent-blue);">05</td><td style="padding:5px 0 5px 10px;">Latitude</td></tr>
    </table>
    <div style="font-size:11px;color:var(--text-muted);margin-top:10px;font-style:italic;">Hypothetical ranking pending Phase 4</div>
</div>
""")

    # Local explanation
    gr.HTML(section_header(title="Local Prediction Explanation", icon_name="activity"))
    gr.HTML("""
<div class="research-summary" style="margin-bottom:12px;">
    <strong>Local explanations</strong> show why the model made a specific prediction for a
    single survey station or grid cell. SHAP waterfall plots decompose the prediction into
    per-feature contributions relative to the model's base rate.
</div>
""")
    gr.HTML(placeholder_panel(
        "SHAP waterfall plot will render here. Select a prediction point on the forecast map to explain it (Phase 4).",
        height=240,
    ))

    # Confidence summary
    gr.HTML(section_header(title="Model Confidence Summary", icon_name="cpu"))
    gr.HTML("""
<div class="amis-card">
    <table style="font-size:12px;width:100%;border-collapse:collapse;color:var(--text-secondary);">
        <thead><tr style="border-bottom:1px solid var(--border);">
            <th style="text-align:left;padding:5px 0;font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em;">Metric</th>
            <th style="text-align:right;padding:5px 0;font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em;">Value</th>
            <th style="text-align:right;padding:5px 0;font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em;">Notes</th>
        </tr></thead>
        <tbody>
            <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;">Baseline probability (SHAP base value)</td><td style="text-align:right;font-family:var(--font-mono);color:var(--text-muted);">&mdash;</td><td style="text-align:right;font-size:11px;color:var(--text-muted);">E[f(x)]</td></tr>
            <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;">Explained variance (SHAP approximation)</td><td style="text-align:right;font-family:var(--font-mono);color:var(--text-muted);">&mdash;</td><td style="text-align:right;font-size:11px;color:var(--text-muted);">R&sup2;</td></tr>
            <tr><td style="padding:5px 0;">Samples explained</td><td style="text-align:right;font-family:var(--font-mono);color:var(--text-muted);">&mdash;</td><td style="text-align:right;font-size:11px;color:var(--text-muted);">test set</td></tr>
        </tbody>
    </table>
</div>
""")

    return {"global_importance": global_importance_plot}
