"""
app.pages.export
=================
Export tab.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

import gradio as gr

from app.components.cards import section_header, alert_box


def render_export_tab(controls: dict) -> dict:
    """Render the Export tab."""

    gr.HTML(section_header(
        title="Export Research Outputs",
        subtitle="Download publication-quality figures, processed datasets, and research summaries",
        icon_name="download",
    ))
    gr.HTML(alert_box(
        "Export functionality will be activated after data ingestion and model training (Phase 4+).",
        kind="info",
    ))

    # Figure export
    gr.HTML(section_header(title="Figure Export", icon_name="file-text"))
    gr.HTML("""
<div class="amis-card" style="margin-bottom:12px;">
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;">
        <div>
            <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;font-weight:600;">Available Figures</div>
            <table style="font-size:12px;width:100%;border-collapse:collapse;color:var(--text-secondary);">
                <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;">SST Trend (PNG / SVG)</td><td style="text-align:right;color:var(--text-muted);">pending</td></tr>
                <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;">SST Anomaly (PNG / SVG)</td><td style="text-align:right;color:var(--text-muted);">pending</td></tr>
                <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;">Sea Ice Extent (PNG / SVG)</td><td style="text-align:right;color:var(--text-muted);">pending</td></tr>
                <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;">Species Distribution Map (PNG)</td><td style="text-align:right;color:var(--text-muted);">pending</td></tr>
                <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;">Forecast Map (PNG)</td><td style="text-align:right;color:var(--text-muted);">pending</td></tr>
                <tr><td style="padding:5px 0;">SHAP Feature Importance (PNG / SVG)</td><td style="text-align:right;color:var(--text-muted);">pending</td></tr>
            </table>
        </div>
        <div>
            <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;font-weight:600;">Export Settings</div>
            <table style="font-size:12px;width:100%;border-collapse:collapse;color:var(--text-secondary);">
                <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;color:var(--text-muted);">Format</td><td style="text-align:right;font-family:var(--font-mono);">PNG (300 DPI)</td></tr>
                <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;color:var(--text-muted);">Width</td><td style="text-align:right;font-family:var(--font-mono);">1920 px</td></tr>
                <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;color:var(--text-muted);">Height</td><td style="text-align:right;font-family:var(--font-mono);">1080 px</td></tr>
                <tr><td style="padding:5px 0;color:var(--text-muted);">Font</td><td style="text-align:right;font-family:var(--font-mono);">Inter</td></tr>
            </table>
        </div>
    </div>
</div>
""")
    export_fig_btn = gr.Button(
        "Download Figures (ZIP)",
        variant="primary",
        interactive=False,
        elem_id="export-figures-btn",
    )
    export_fig_file = gr.File(label="Figure Archive", elem_id="export-figures-file", visible=False)

    # Dataset export
    gr.HTML(section_header(title="Dataset Export", icon_name="database"))
    gr.HTML("""
<div class="amis-card" style="margin-bottom:12px;">
    <table style="font-size:12px;width:100%;border-collapse:collapse;color:var(--text-secondary);">
        <thead><tr style="border-bottom:1px solid var(--border);">
            <th style="text-align:left;padding:5px 0;font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em;">Dataset</th>
            <th style="text-align:right;padding:5px 0;font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em;">Format</th>
            <th style="text-align:right;padding:5px 0;font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.08em;">Status</th>
        </tr></thead>
        <tbody>
            <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;">Processed SST (Arctic subset, 1982-2023, 0.25 deg)</td><td style="text-align:right;font-family:var(--font-mono);">NetCDF-4</td><td style="text-align:right;color:var(--text-muted);">pending</td></tr>
            <tr style="border-bottom:1px solid var(--border);"><td style="padding:5px 0;">AFSC Survey Records (EBS+NBS, 2000-2023)</td><td style="text-align:right;font-family:var(--font-mono);">Parquet</td><td style="text-align:right;color:var(--text-muted);">pending</td></tr>
            <tr><td style="padding:5px 0;">Feature Matrix (model-ready format)</td><td style="text-align:right;font-family:var(--font-mono);">Parquet</td><td style="text-align:right;color:var(--text-muted);">pending</td></tr>
        </tbody>
    </table>
</div>
""")
    export_data_btn = gr.Button(
        "Download Dataset (Parquet / CSV)",
        variant="secondary",
        interactive=False,
        elem_id="export-dataset-btn",
    )
    export_data_file = gr.File(label="Dataset", elem_id="export-dataset-file", visible=False)

    # Research summary
    gr.HTML(section_header(title="Research Summary Report", icon_name="file-text"))
    summary_output = gr.Textbox(
        value=(
            "AMIS Research Summary\n"
            "=====================\n"
            "Platform version: 0.1.0 (Phase 1)\n"
            "Author: happy2234\n"
            "Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System\n\n"
            "Data Sources Configured\n"
            "-----------------------\n"
            "  NOAA OISST v2.1            [pending download]\n"
            "  NOAA AFSC Bottom Trawl     [pending download]\n"
            "  NSIDC Sea Ice Index v3     [pending download]\n\n"
            "Analysis Status\n"
            "---------------\n"
            "  Climate trend analysis     [requires Phase 2]\n"
            "  Species distribution model [requires Phase 4]\n"
            "  SHAP explainability        [requires Phase 4]\n\n"
            "This report will auto-populate with results after\n"
            "data ingestion and model training are complete.\n"
        ),
        label="Research Summary",
        lines=14,
        interactive=False,
        elem_id="export-summary-text",
    )
    export_summary_btn = gr.Button(
        "Download Summary (TXT)",
        variant="secondary",
        interactive=False,
        elem_id="export-summary-btn",
    )

    return {
        "export_fig_btn": export_fig_btn,
        "export_fig_file": export_fig_file,
        "export_data_btn": export_data_btn,
        "export_data_file": export_data_file,
        "summary": summary_output,
        "export_summary_btn": export_summary_btn,
    }
