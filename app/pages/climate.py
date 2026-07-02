"""
app.pages.climate
==================
Climate Explorer tab — Phase 2 live data integration.

Connects the AMIS data pipeline (OISSTDownloader, OISSTLoader,
BeringSeaExtractor, ClimateStatistics) to the Gradio dashboard.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.components.cards import section_header, alert_box
from src.data.downloader import OISSTDownloader
from src.data.extractor import BeringSeaExtractor
from src.data.loader import OISSTLoader
from src.utils.config import settings


# ── Helpers ───────────────────────────────────────────────────────────────────

def _status_badge(label: str, colour: str) -> str:
    return (
        f'<span style="display:inline-block; padding:2px 9px; border-radius:10px; '
        f'background:{colour}22; color:{colour}; border:1px solid {colour}44; '
        f'font-size:0.78rem; font-weight:600;">{label}</span>'
    )


def _make_placeholder_fig(message: str) -> go.Figure:
    """Return an empty dark-theme figure with a centred message."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=14, color="#64748b"),
        align="center",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15,23,42,0.0)",
        plot_bgcolor="rgba(15,23,42,0.0)",
        margin=dict(l=40, r=20, t=40, b=40),
        height=380,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def _cache_status_html(dl: OISSTDownloader) -> str:
    """Build an HTML summary of locally cached OISST files."""
    status = dl.cache_status()
    cached = status["cached"]
    total_mb = status["total_bytes"] / (1024 ** 2)

    if not cached:
        return (
            "<div style='color:#f59e0b; font-size:0.85rem;'>"
            "No OISST data cached. Use the download button below.</div>"
        )

    years_with_counts = sorted(
        (yr, len(months)) for yr, months in cached.items()
    )
    badges = " ".join(
        _status_badge(f"{yr} ({n}/12)", "#22c55e" if n == 12 else "#f59e0b")
        for yr, n in years_with_counts
    )
    return (
        f"<div style='line-height:2;'>{badges}</div>"
        f"<div style='color:#64748b; font-size:0.78rem; margin-top:6px;'>"
        f"Total cached: {total_mb:.1f} MB across {len(cached)} year(s)</div>"
    )


# ── Analysis function ─────────────────────────────────────────────────────────

def run_analysis(
    selected_years_str: str,
) -> tuple[go.Figure, go.Figure, pd.DataFrame | None, str]:
    """Load cached OISST data, extract Bering Sea, and compute statistics.

    Parameters
    ----------
    selected_years_str : str
        Comma-separated years, e.g. "2010, 2015, 2020".

    Returns
    -------
    tuple[go.Figure, go.Figure, pd.DataFrame | None, str]
        (sst_trend_fig, climatology_fig, stats_df, status_message)
    """
    from src.climate.statistics import ClimateStatistics
    from src.provenance.record import ProvenanceTracker

    # Parse years
    try:
        years = [int(y.strip()) for y in selected_years_str.split(",") if y.strip()]
    except ValueError:
        empty = _make_placeholder_fig("Invalid year input.")
        return empty, empty, None, "Error: invalid year list."

    loader = OISSTLoader()
    extractor = BeringSeaExtractor()
    stats_engine = ClimateStatistics()

    annual_datasets: dict[int, object] = {}
    missing_years: list[int] = []

    for year in years:
        try:
            ds = loader.load(year=year)
            extraction = extractor.extract(ds)
            annual_datasets[year] = extraction.dataset
        except FileNotFoundError:
            missing_years.append(year)

    if missing_years:
        if not annual_datasets:
            msg = (
                f"No cached data found for any of years {years}. "
                "Download data first using the button below."
            )
            empty = _make_placeholder_fig(msg)
            return empty, empty, None, msg
        # Partial data available
        msg_prefix = (
            f"Warning: no cached data for year(s) {missing_years}. "
            f"Showing results for: {sorted(annual_datasets.keys())}."
        )
    else:
        msg_prefix = f"Analysis complete for {sorted(annual_datasets.keys())}."

    # Compute multi-year statistics
    try:
        multi = stats_engine.compute_multi_year(annual_datasets)
    except Exception as exc:
        err_fig = _make_placeholder_fig(f"Statistics error: {exc}")
        return err_fig, err_fig, None, f"Error computing statistics: {exc}"

    # ── SST Trend Figure ──────────────────────────────────────────────────────
    df = multi.to_dataframe()
    trend = multi.sst_trend

    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=df["year"],
        y=df["mean_sst"],
        mode="markers+lines",
        name="Annual Mean SST",
        marker=dict(size=8, color="#38bdf8"),
        line=dict(color="#38bdf8", width=2),
        hovertemplate="<b>%{x}</b><br>Mean SST: %{y:.3f}°C<extra></extra>",
    ))
    # Trend line
    x_vals = np.array(df["year"].tolist(), dtype=float)
    y_trend = trend.slope_per_year * x_vals + trend.intercept
    sig_colour = "#f87171" if trend.is_significant else "#f59e0b"
    fig_trend.add_trace(go.Scatter(
        x=x_vals,
        y=y_trend,
        mode="lines",
        name=f"Trend ({trend.slope_per_decade:+.3f}°C/decade)",
        line=dict(color=sig_colour, width=2, dash="dash"),
        hovertemplate="Trend<extra></extra>",
    ))
    fig_trend.update_layout(
        template="plotly_dark",
        title=dict(
            text="Bering Sea Annual Mean SST",
            font=dict(size=15, color="#f1f5f9"),
        ),
        xaxis=dict(title="Year", color="#94a3b8"),
        yaxis=dict(title="SST (°C)", color="#94a3b8"),
        paper_bgcolor="rgba(15,23,42,0.0)",
        plot_bgcolor="rgba(15,23,42,0.0)",
        legend=dict(orientation="h", y=-0.15, x=0),
        margin=dict(l=60, r=20, t=55, b=80),
        height=380,
    )
    # Provenance annotation
    fig_trend.add_annotation(
        text=(
            f"Source: NOAA OISST v2.1 · Bering Sea 52°N–66°N · "
            f"AMIS Pipeline v{settings.project.pipeline_version}"
        ),
        xref="paper", yref="paper",
        x=0.0, y=-0.14,
        showarrow=False,
        font=dict(size=8, color="rgba(148,163,184,0.6)"),
        align="left",
        xanchor="left",
    )

    # ── Climatology Figure ────────────────────────────────────────────────────
    clim = multi.climatology
    month_labels = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    fig_clim = go.Figure()
    fig_clim.add_trace(go.Bar(
        x=month_labels,
        y=clim["mean_sst"].tolist(),
        error_y=dict(type="data", array=clim["std_sst"].tolist(), visible=True),
        marker_color="#38bdf8",
        marker_opacity=0.85,
        name="Monthly Climatology",
        hovertemplate="<b>%{x}</b><br>Mean SST: %{y:.3f}°C<extra></extra>",
    ))
    fig_clim.update_layout(
        template="plotly_dark",
        title=dict(
            text="Monthly SST Climatology — Bering Sea",
            font=dict(size=15, color="#f1f5f9"),
        ),
        xaxis=dict(title="Month", color="#94a3b8"),
        yaxis=dict(title="Mean SST (°C)", color="#94a3b8"),
        paper_bgcolor="rgba(15,23,42,0.0)",
        plot_bgcolor="rgba(15,23,42,0.0)",
        margin=dict(l=60, r=20, t=55, b=60),
        height=380,
    )

    # ── Statistics table ──────────────────────────────────────────────────────
    stats_df = df[["year", "mean_sst", "min_sst", "max_sst",
                   "std_sst", "mean_anomaly", "mean_ice_fraction",
                   "missing_fraction", "n_observations"]].copy()
    stats_df.columns = [
        "Year", "Mean SST (°C)", "Min SST (°C)", "Max SST (°C)",
        "Std Dev (°C)", "Mean Anomaly (°C)", "Mean Ice Fraction",
        "Missing Fraction", "N Observations",
    ]

    trend_sig = "significant" if trend.is_significant else "not significant"
    status = (
        f"{msg_prefix} "
        f"Trend: {trend.slope_per_decade:+.3f}°C/decade "
        f"(R²={trend.r_squared:.3f}, p={trend.p_value:.4f}, {trend_sig})."
    )
    return fig_trend, fig_clim, stats_df, status


# ── Download function ─────────────────────────────────────────────────────────

def download_data(year_str: str) -> tuple[str, str]:
    """Download OISST data for a single year.

    Parameters
    ----------
    year_str : str
        Year as string, e.g. "2020".

    Returns
    -------
    tuple[str, str]
        (status_message, updated_cache_html)
    """
    try:
        year = int(year_str.strip())
    except ValueError:
        return f"Invalid year: {year_str!r}", ""

    dl = OISSTDownloader()
    try:
        results = dl.download_year(year)
        ok = sum(1 for r in results if r.success)
        cached = sum(1 for r in results if r.was_cached)
        status = (
            f"Year {year}: {ok}/12 months successful "
            f"({cached} already cached, {ok - cached} newly downloaded)."
        )
    except Exception as exc:
        status = f"Download failed: {exc}"

    cache_html = _cache_status_html(OISSTDownloader())
    return status, cache_html


# ── Page builder ──────────────────────────────────────────────────────────────

def create_climate_page() -> gr.Tab:
    """Build and return the Climate Explorer Gradio tab."""

    dl = OISSTDownloader()
    benchmark_years = list(settings.download.benchmark_years)
    default_year_str = ", ".join(str(y) for y in benchmark_years)

    with gr.Tab("Climate Explorer") as tab:
        gr.HTML(section_header(
            title="Climate Explorer",
            subtitle="Bering Sea SST trends, anomalies, and climatology from NOAA OISST v2.1",
            icon_name="thermometer",
        ))

        # ── Data status panel ──────────────────────────────────────────────
        with gr.Accordion("Dataset Status & Download", open=True):
            gr.HTML(
                "<div style='color:#94a3b8; font-size:0.83rem; margin-bottom:8px;'>"
                "Cached OISST monthly files (year / months available):"
                "</div>"
            )
            cache_status_html = gr.HTML(
                value=_cache_status_html(dl),
                elem_id="climate-cache-status",
            )
            with gr.Row():
                download_year_input = gr.Textbox(
                    label="Download Year",
                    placeholder="e.g. 2020",
                    value="2020",
                    scale=1,
                    elem_id="climate-download-year-input",
                )
                download_btn = gr.Button(
                    "Download OISST Year",
                    variant="primary",
                    scale=2,
                    elem_id="climate-download-btn",
                )
            download_status = gr.Textbox(
                label="Download Status",
                interactive=False,
                placeholder="Download results will appear here.",
                elem_id="climate-download-status",
            )

        # ── Analysis controls ──────────────────────────────────────────────
        gr.HTML(section_header(
            title="Analysis Controls",
            icon_name="adjustments-horizontal",
        ))
        with gr.Row():
            years_input = gr.Textbox(
                label="Years to Analyse (comma-separated)",
                value=default_year_str,
                scale=3,
                elem_id="climate-years-input",
            )
            run_btn = gr.Button(
                "Run Analysis",
                variant="primary",
                scale=1,
                elem_id="climate-run-btn",
            )

        analysis_status = gr.Textbox(
            label="Analysis Status",
            interactive=False,
            placeholder="Results will appear here after running analysis.",
            elem_id="climate-analysis-status",
        )

        # ── Charts ────────────────────────────────────────────────────────
        gr.HTML(section_header(
            title="Multi-Year SST Trend",
            icon_name="chart-line",
        ))
        sst_trend_plot = gr.Plot(
            value=_make_placeholder_fig("Run analysis to populate this chart."),
            label="Annual Mean SST Trend",
            elem_id="climate-sst-trend-plot",
        )

        gr.HTML(section_header(
            title="Monthly SST Climatology",
            icon_name="calendar",
        ))
        climatology_plot = gr.Plot(
            value=_make_placeholder_fig("Run analysis to populate this chart."),
            label="Monthly Climatology",
            elem_id="climate-climatology-plot",
        )

        # ── Statistics table ───────────────────────────────────────────────
        gr.HTML(section_header(
            title="Annual Statistics",
            icon_name="table",
        ))
        stats_table = gr.DataFrame(
            label="Annual Statistics Table",
            interactive=False,
            elem_id="climate-stats-table",
        )

        # ── Wire up events ─────────────────────────────────────────────────
        run_btn.click(
            fn=run_analysis,
            inputs=[years_input],
            outputs=[sst_trend_plot, climatology_plot, stats_table, analysis_status],
        )
        download_btn.click(
            fn=download_data,
            inputs=[download_year_input],
            outputs=[download_status, cache_status_html],
        )

    return tab
