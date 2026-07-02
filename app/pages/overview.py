"""
app.pages.overview
===================
Research Overview tab — AMIS dashboard landing page.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

import gradio as gr

from app.components.cards import (
    amis_header,
    metric_card,
    dataset_status_card,
    section_header,
    alert_box,
)
from src.data.registry import registry


def _dataset_status_panels() -> str:
    meta = {
        "oisst":    ("NOAA OISST v2.1",          "Daily 0.25-degree SST grids, 1981 to present",                                 "1981 to present", "NOAA NCEI"),
        "afsc":     ("NOAA AFSC Bottom Trawl",   "Groundfish survey catch records for EBS, NBS, GOA, and AI survey regions",    "1982 to present", "NOAA AFSC"),
        "sea_ice":  ("NSIDC Sea Ice Index v3",   "Monthly Northern Hemisphere sea ice extent and area from passive microwave",   "1979 to present", "NSIDC"),
    }
    html = ""
    for key, (name, desc, trange, source) in meta.items():
        status = "available" if registry.is_available(key) else "pending"
        html += dataset_status_card(name=name, status=status, description=desc,
                                    temporal_range=trange, source=source)
    return html


def render_overview_tab() -> None:
    """Render the Research Overview tab. Must be called inside a gr.Tab block."""

    gr.HTML(section_header(
        title="Research Overview",
        subtitle="Platform status, dataset availability, and quick-start guidance",
        icon_name="globe",
    ))

    # Mission statement
    gr.HTML("""
<div class="research-summary">
    <strong>Primary Research Question:</strong><br>
    How does climate change alter Arctic marine ecosystems, and can machine learning
    forecast future changes in fish distribution using environmental observations?
    <br><br>
    AMIS integrates multi-decade satellite observations (NOAA OISST, NSIDC Sea Ice),
    bottom trawl survey records (NOAA AFSC), and supervised machine learning
    (Random Forest, XGBoost) to model and forecast the distribution of commercially
    and ecologically important fish species across the Bering Sea and broader Arctic domain.
    <br><br>
    <strong>Study region:</strong> 55&deg;N to 90&deg;N &nbsp;&middot;&nbsp;
    <strong>Period of record:</strong> 1979 to 2023 &nbsp;&middot;&nbsp;
    <strong>Key taxa:</strong> Gadidae, Pleuronectidae, Brachyura, Salmonidae
</div>
""")

    # Metrics row
    gr.HTML('<div style="margin-top:16px;">')
    with gr.Row():
        gr.HTML(metric_card(
            value="+1.9",
            label="Arctic Warming Rate (deg C/decade)",
            note="Estimated 2000-2023, study region",
            icon_name="thermometer",
            value_color="var(--accent-red)",
        ))
        gr.HTML(metric_card(
            value="-13",
            label="September Ice Trend (%/decade)",
            note="NSIDC record since 1979",
            icon_name="snowflake",
            value_color="var(--accent-blue)",
        ))
        gr.HTML(metric_card(
            value="40+",
            label="Survey Years (AFSC record)",
            note="Bottom trawl since 1982",
            icon_name="ship",
        ))
        gr.HTML(metric_card(
            value="11",
            label="Target Species",
            note="Fish, crab, salmon",
            icon_name="fish",
        ))
    gr.HTML("</div>")

    # Dataset status
    gr.HTML(section_header(
        title="Data Source Availability",
        subtitle="Local availability of scientific datasets required for analysis",
        icon_name="database",
    ))
    gr.HTML(_dataset_status_panels())
    gr.HTML(alert_box(
        "Data download will be implemented in Phase 2. "
        "Use the sidebar controls to explore the platform interface and structure.",
        kind="info",
    ))

    # Quick start
    gr.HTML(section_header(title="Quick Start Guide", icon_name="activity"))
    gr.HTML("""
<div class="amis-card">
    <ol style="font-size:13px;color:var(--text-secondary);line-height:2.0;padding-left:18px;margin:0;">
        <li>Select a <strong style="color:var(--text-primary);">dataset</strong> from the sidebar dropdown</li>
        <li>Choose a <strong style="color:var(--text-primary);">target species</strong> and survey region</li>
        <li>Set the <strong style="color:var(--text-primary);">analysis period</strong> using the year slider</li>
        <li>Navigate to the <strong style="color:var(--text-primary);">Climate Explorer</strong> tab for SST and sea ice trends</li>
        <li>Use the <strong style="color:var(--text-primary);">Fisheries Survey</strong> tab to explore catch distributions</li>
        <li>Click <strong style="color:var(--accent-blue);">Forecast</strong> to run the species distribution model</li>
        <li>Review model explanations in the <strong style="color:var(--text-primary);">Explainability</strong> tab</li>
        <li>Export figures and datasets from the <strong style="color:var(--text-primary);">Export</strong> tab</li>
    </ol>
</div>
""")

    # System info
    gr.HTML(section_header(title="System Information", icon_name="settings"))
    gr.HTML("""
<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
    <div class="amis-card">
        <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:10px;font-weight:600;">Platform</div>
        <table style="font-size:12px;color:var(--text-secondary);width:100%;border-collapse:collapse;">
            <tr><td style="padding:3px 0;color:var(--text-muted);">Version</td><td style="text-align:right;color:var(--text-primary);font-family:var(--font-mono);">0.1.0 (Phase 1)</td></tr>
            <tr><td style="padding:3px 0;color:var(--text-muted);">Frontend</td><td style="text-align:right;color:var(--text-primary);font-family:var(--font-mono);">Gradio 4.x</td></tr>
            <tr><td style="padding:3px 0;color:var(--text-muted);">License</td><td style="text-align:right;color:var(--text-primary);font-family:var(--font-mono);">Apache 2.0</td></tr>
            <tr><td style="padding:3px 0;color:var(--text-muted);">Author</td><td style="text-align:right;color:var(--text-primary);font-family:var(--font-mono);">happy2234</td></tr>
        </table>
    </div>
    <div class="amis-card">
        <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:10px;font-weight:600;">ML Pipeline</div>
        <table style="font-size:12px;color:var(--text-secondary);width:100%;border-collapse:collapse;">
            <tr><td style="padding:3px 0;color:var(--text-muted);">Models</td><td style="text-align:right;color:var(--text-primary);font-family:var(--font-mono);">RF, XGBoost</td></tr>
            <tr><td style="padding:3px 0;color:var(--text-muted);">Explainability</td><td style="text-align:right;color:var(--text-primary);font-family:var(--font-mono);">SHAP</td></tr>
            <tr><td style="padding:3px 0;color:var(--text-muted);">Features</td><td style="text-align:right;color:var(--text-primary);font-family:var(--font-mono);">8 + lag vars</td></tr>
            <tr><td style="padding:3px 0;color:var(--text-muted);">Status</td><td style="text-align:right;color:var(--accent-amber);font-family:var(--font-mono);">Phase 2 pending</td></tr>
        </table>
    </div>
</div>
""")
