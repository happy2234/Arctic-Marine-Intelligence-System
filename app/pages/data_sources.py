"""
app.pages.data_sources
========================
Data Sources tab for the AMIS Gradio dashboard.

Displays full scientific metadata for each registered dataset:
provider, version, license, citation, DOI, storage path, disk usage,
and verification status.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

import gradio as gr

from src.data.registry import registry


def _format_status_badge(status: str) -> str:
    """Return an HTML status badge for a dataset status string."""
    colour_map = {
        "available": "#22c55e",
        "pending": "#f59e0b",
        "not_configured": "#6b7280",
    }
    label_map = {
        "available": "Available",
        "pending": "Pending Download",
        "not_configured": "Not Configured",
    }
    colour = colour_map.get(status, "#6b7280")
    label = label_map.get(status, status.replace("_", " ").title())
    return (
        f'<span style="display:inline-block; padding:3px 10px; border-radius:12px; '
        f'background:{colour}22; color:{colour}; border:1px solid {colour}44; '
        f'font-size:0.8rem; font-weight:600; letter-spacing:0.03em;">'
        f'{label}</span>'
    )


def _build_metadata_html(key: str) -> str:
    """Build a full HTML metadata card for a dataset."""
    try:
        meta = registry.full_metadata(key)
    except KeyError:
        return f"<p style='color:#f87171;'>Unknown dataset: {key}</p>"

    rows = [
        ("Provider", meta.provider),
        ("Version", meta.version),
        ("Temporal Resolution", meta.temporal_resolution),
        ("Spatial Resolution", meta.spatial_resolution),
        ("Temporal Range", " → ".join(
            t if t and t != "None" else "Present"
            for t in meta.temporal_range
        )),
        ("Variables", ", ".join(meta.variables)),
        ("License", meta.license),
        ("DOI", (
            f'<a href="https://doi.org/{meta.doi}" target="_blank" '
            f'style="color:#38bdf8;">{meta.doi}</a>'
            if meta.doi else "N/A"
        )),
        ("Official Website", (
            f'<a href="{meta.official_website}" target="_blank" '
            f'style="color:#38bdf8;">{meta.official_website}</a>'
        )),
        ("Local Storage", str(meta.storage_path)),
        ("Disk Usage", f"{meta.disk_usage_mb():.1f} MB"),
        ("Status", _format_status_badge(meta.status)),
    ]

    table_rows = "".join(
        f"<tr>"
        f"<td style='padding:8px 12px; color:#94a3b8; font-size:0.85rem; white-space:nowrap;'>{label}</td>"
        f"<td style='padding:8px 12px; color:#e2e8f0; font-size:0.85rem;'>{value}</td>"
        f"</tr>"
        for label, value in rows
    )

    citation_block = (
        f"<blockquote style='"
        f"border-left:3px solid #38bdf8; padding:10px 16px; margin:16px 0 0 0; "
        f"background:rgba(56,189,248,0.06); border-radius:4px; color:#94a3b8; "
        f"font-size:0.82rem; font-style:italic;'>"
        f"{meta.citation}</blockquote>"
    )

    return (
        f"<table style='width:100%; border-collapse:collapse;'>"
        f"<tbody>{table_rows}</tbody></table>"
        f"<div style='margin-top:8px; color:#64748b; font-size:0.78rem;'>Preferred Citation</div>"
        f"{citation_block}"
    )


def _refresh_all() -> tuple[str, str, str]:
    """Refresh metadata for all three datasets and return HTML strings."""
    registry.refresh_status()
    return (
        _build_metadata_html("oisst"),
        _build_metadata_html("afsc"),
        _build_metadata_html("sea_ice"),
    )


def create_data_sources_page() -> gr.Tab:
    """Build and return the Data Sources Gradio tab.

    Returns
    -------
    gr.Tab
        Configured Gradio tab component.
    """
    with gr.Tab("Data Sources") as tab:
        gr.HTML("""
        <div style="padding: 24px 0 16px 0;">
            <h2 style="margin:0 0 4px 0; font-size:1.4rem; font-weight:700; color:#f1f5f9;">
                Scientific Data Sources
            </h2>
            <p style="margin:0; color:#94a3b8; font-size:0.9rem;">
                Full provenance metadata for all AMIS datasets.
                AMIS never redistributes raw third-party data.
                Only derived statistics and visualisations are generated.
            </p>
        </div>
        """)

        with gr.Row():
            refresh_btn = gr.Button(
                "Refresh Status",
                variant="secondary",
                size="sm",
                elem_id="ds-refresh-btn",
            )

        # ── NOAA OISST ─────────────────────────────────────────────────────────
        with gr.Accordion("NOAA OISST v2.1 — Sea Surface Temperature", open=True):
            gr.HTML("""
            <div style="padding:8px 0 4px 0; color:#94a3b8; font-size:0.83rem;">
                Daily 0.25° global SST analysis. Primary dataset for AMIS
                sea surface temperature climatology and trend analysis.
                Phase 2 primary data source.
            </div>
            """)
            oisst_html = gr.HTML(
                value=_build_metadata_html("oisst"),
                elem_id="ds-oisst-metadata",
            )

        # ── NOAA AFSC ──────────────────────────────────────────────────────────
        with gr.Accordion("NOAA AFSC Bottom Trawl Survey — Fisheries", open=False):
            gr.HTML("""
            <div style="padding:8px 0 4px 0; color:#94a3b8; font-size:0.83rem;">
                Annual bottom trawl survey catch records for the Eastern Bering Sea.
                Integration planned for Phase 3 fisheries modelling.
            </div>
            """)
            afsc_html = gr.HTML(
                value=_build_metadata_html("afsc"),
                elem_id="ds-afsc-metadata",
            )

        # ── NSIDC Sea Ice ──────────────────────────────────────────────────────
        with gr.Accordion("NSIDC Sea Ice Index v3 — Sea Ice Extent", open=False):
            gr.HTML("""
            <div style="padding:8px 0 4px 0; color:#94a3b8; font-size:0.83rem;">
                Monthly sea ice extent from passive microwave satellite data.
                Integration planned for Phase 3.
            </div>
            """)
            nsidc_html = gr.HTML(
                value=_build_metadata_html("sea_ice"),
                elem_id="ds-nsidc-metadata",
            )

        # ── Data Policy Notice ─────────────────────────────────────────────────
        gr.HTML("""
        <div style="
            margin-top: 24px;
            padding: 14px 18px;
            border-left: 3px solid #f59e0b;
            background: rgba(245,158,11,0.06);
            border-radius: 4px;">
            <div style="color:#fbbf24; font-weight:600; font-size:0.85rem; margin-bottom:4px;">
                Data Policy
            </div>
            <div style="color:#94a3b8; font-size:0.82rem; line-height:1.6;">
                AMIS downloads raw datasets directly from official provider servers.
                Raw NetCDF and CSV files are stored locally for analysis only and are
                never exposed via the dashboard or API.
                All outputs (figures, statistics, CSV exports) are derived products.
                Users who download AMIS outputs should cite the original data providers
                as listed above.
            </div>
        </div>
        """)

        # ── Wire up refresh button ─────────────────────────────────────────────
        refresh_btn.click(
            fn=_refresh_all,
            inputs=[],
            outputs=[oisst_html, afsc_html, nsidc_html],
        )

    return tab
