"""
src.visualization.plotly_charts
=================================
Plotly-based chart factory for AMIS dashboard visualizations.

All functions return ``plotly.graph_objects.Figure`` objects that
can be embedded directly in Gradio or exported as static images
via Kaleido.

Design principles:
- Dark theme (``plotly_dark`` template) by default
- Consistent color palettes matching the AMIS brand
- Publication-quality formatting (axis labels, titles, fonts)
- All figures include descriptive hover tooltips

Notes
-----
Charts using real data will be implemented in Phase 3.
These stubs return correctly formatted placeholder figures.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from loguru import logger

from src.utils.config import settings


# ── Theme Constants ───────────────────────────────────────────────────────────

_TEMPLATE = settings.visualization.plotly_template   # "plotly_dark"
_FONT_FAMILY = "Inter, system-ui, sans-serif"
_TITLE_FONT_SIZE = 16
_AXIS_FONT_SIZE = 12

# AMIS brand palette
_COLORS = {
    "primary": "#38BDF8",    # Sky blue
    "secondary": "#818CF8",  # Indigo
    "accent": "#34D399",     # Emerald
    "warm": "#FB923C",       # Orange
    "danger": "#F87171",     # Red
    "muted": "#64748B",      # Slate
}


def _base_layout(**kwargs: Any) -> dict[str, Any]:
    """Return a consistent base layout for all AMIS figures."""
    return dict(
        template=_TEMPLATE,
        font=dict(family=_FONT_FAMILY, size=_AXIS_FONT_SIZE),
        title_font=dict(family=_FONT_FAMILY, size=_TITLE_FONT_SIZE, color="white"),
        paper_bgcolor="rgba(15,23,42,0.0)",
        plot_bgcolor="rgba(15,23,42,0.0)",
        margin=dict(l=60, r=20, t=60, b=60),
        **kwargs,
    )


# ── SST Charts ────────────────────────────────────────────────────────────────

def plot_sst_trend(
    annual_sst: pd.Series | None = None,
    title: str = "Arctic Sea Surface Temperature — Annual Mean Trend",
    show_trendline: bool = True,
) -> go.Figure:
    """Plot the annual mean SST time series with a linear trend overlay.

    Parameters
    ----------
    annual_sst : pd.Series | None, optional
        Annual mean SST indexed by year. If ``None``, renders a
        labelled placeholder.
    title : str, optional
        Chart title.
    show_trendline : bool, optional
        Overlay OLS trendline. Defaults to ``True``.

    Returns
    -------
    go.Figure
        Plotly figure object.
    """
    fig = go.Figure()

    if annual_sst is not None and not annual_sst.empty:
        years = annual_sst.index.astype(float)
        values = annual_sst.values

        fig.add_trace(go.Scatter(
            x=years,
            y=values,
            mode="lines+markers",
            name="Annual Mean SST",
            line=dict(color=_COLORS["primary"], width=2),
            marker=dict(size=5),
            hovertemplate="<b>Year:</b> %{x}<br><b>SST:</b> %{y:.2f} °C<extra></extra>",
        ))

        if show_trendline:
            coef = np.polyfit(years, values, 1)
            trend = np.polyval(coef, years)
            fig.add_trace(go.Scatter(
                x=years,
                y=trend,
                mode="lines",
                name=f"Trend ({coef[0]*10:.3f} °C/decade)",
                line=dict(color=_COLORS["warm"], width=2, dash="dash"),
                hoverinfo="skip",
            ))
    else:
        _add_placeholder_annotation(fig, "SST data not yet loaded\n(Phase 2)")

    fig.update_layout(
        **_base_layout(
            title=dict(text=title, x=0.5),
            xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
            yaxis=dict(title="SST (°C)", showgrid=True, gridcolor="rgba(255,255,255,0.1)"),
            legend=dict(x=0.01, y=0.99),
            hovermode="x unified",
        )
    )
    return fig


def plot_sst_anomaly(
    anomaly_series: pd.Series | None = None,
    title: str = "Arctic SST Anomaly (relative to 1991–2020 baseline)",
) -> go.Figure:
    """Plot SST anomaly time series as a colour-coded bar chart.

    Parameters
    ----------
    anomaly_series : pd.Series | None, optional
        Annual anomaly indexed by year (°C).
    title : str, optional
        Chart title.

    Returns
    -------
    go.Figure
        Plotly figure with positive anomalies in red, negative in blue.
    """
    fig = go.Figure()

    if anomaly_series is not None and not anomaly_series.empty:
        colors = [
            _COLORS["danger"] if v > 0 else _COLORS["primary"]
            for v in anomaly_series.values
        ]
        fig.add_trace(go.Bar(
            x=anomaly_series.index,
            y=anomaly_series.values,
            marker_color=colors,
            name="SST Anomaly",
            hovertemplate=(
                "<b>Year:</b> %{x}<br>"
                "<b>Anomaly:</b> %{y:+.2f} °C<extra></extra>"
            ),
        ))
        fig.add_hline(y=0, line_width=1, line_color="white", opacity=0.5)
    else:
        _add_placeholder_annotation(fig, "Anomaly data not yet loaded\n(Phase 2)")

    fig.update_layout(
        **_base_layout(
            title=dict(text=title, x=0.5),
            xaxis=dict(title="Year"),
            yaxis=dict(title="SST Anomaly (°C)"),
            bargap=0.1,
        )
    )
    return fig


# ── Sea Ice Charts ────────────────────────────────────────────────────────────

def plot_ice_extent(
    monthly_ice: pd.DataFrame | None = None,
    title: str = "Arctic Sea Ice Extent — Monthly Record",
) -> go.Figure:
    """Plot the monthly sea ice extent time series.

    Parameters
    ----------
    monthly_ice : pd.DataFrame | None, optional
        Monthly ice data with columns ``date`` and ``extent_million_km2``.
    title : str, optional
        Chart title.

    Returns
    -------
    go.Figure
        Time series figure with September minimum highlighted.
    """
    fig = go.Figure()

    if monthly_ice is not None and not monthly_ice.empty:
        fig.add_trace(go.Scatter(
            x=monthly_ice["date"],
            y=monthly_ice["extent_million_km2"],
            mode="lines",
            name="Sea Ice Extent",
            line=dict(color=_COLORS["secondary"], width=1.5),
            fill="tozeroy",
            fillcolor="rgba(129,140,248,0.15)",
            hovertemplate=(
                "<b>Date:</b> %{x|%Y-%m}<br>"
                "<b>Extent:</b> %{y:.2f} million km²<extra></extra>"
            ),
        ))

        # Highlight September minima
        sep = monthly_ice[pd.to_datetime(monthly_ice["date"]).dt.month == 9]
        if not sep.empty:
            fig.add_trace(go.Scatter(
                x=sep["date"],
                y=sep["extent_million_km2"],
                mode="markers",
                name="September Minimum",
                marker=dict(color=_COLORS["danger"], size=6),
                hovertemplate=(
                    "<b>September %{x|%Y}</b><br>"
                    "Extent: %{y:.2f} million km²<extra></extra>"
                ),
            ))
    else:
        _add_placeholder_annotation(fig, "Sea ice data not yet loaded\n(Phase 2)")

    fig.update_layout(
        **_base_layout(
            title=dict(text=title, x=0.5),
            xaxis=dict(title="Date"),
            yaxis=dict(title="Ice Extent (million km²)"),
            legend=dict(x=0.01, y=0.99),
        )
    )
    return fig


# ── Species Distribution Charts ───────────────────────────────────────────────

def plot_species_distribution(
    survey_df: pd.DataFrame | None = None,
    species_name: str = "Species",
    cpue_col: str = "cpue_kg_km2",
    title: str | None = None,
) -> go.Figure:
    """Plot a bubble map of species CPUE from survey hauls.

    Parameters
    ----------
    survey_df : pd.DataFrame | None, optional
        Survey DataFrame with ``latitude``, ``longitude``, and CPUE columns.
    species_name : str, optional
        Species name for the legend and title.
    cpue_col : str, optional
        CPUE column name. Defaults to ``"cpue_kg_km2"``.
    title : str | None, optional
        Chart title. Auto-generated from species name if ``None``.

    Returns
    -------
    go.Figure
        Bubble scatter map on Plotly geo axis.
    """
    title = title or f"{species_name} — Survey CPUE Distribution"
    fig = go.Figure()

    if survey_df is not None and not survey_df.empty and cpue_col in survey_df.columns:
        fig.add_trace(go.Scattergeo(
            lat=survey_df["latitude"],
            lon=survey_df["longitude"],
            marker=dict(
                size=np.sqrt(survey_df[cpue_col].clip(lower=0) + 1) * 3,
                color=survey_df[cpue_col],
                colorscale="YlOrRd",
                showscale=True,
                colorbar=dict(title="CPUE (kg/km²)"),
                opacity=0.7,
                line=dict(width=0),
            ),
            hovertemplate=(
                "<b>Lat:</b> %{lat:.2f}°<br>"
                "<b>Lon:</b> %{lon:.2f}°<br>"
                f"<b>CPUE:</b> %{{marker.color:.1f}} kg/km²<extra>{species_name}</extra>"
            ),
        ))
    else:
        fig.add_annotation(
            text="Survey data not yet loaded (Phase 2)",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=14, color=_COLORS["muted"]),
        )

    fig.update_geos(
        projection_type="azimuthal equal area",
        center=dict(lat=72, lon=-155),
        lataxis=dict(range=[55, 90]),
        lonaxis=dict(range=[-180, -120]),
        showland=True,
        landcolor="rgba(30,41,59,0.8)",
        showocean=True,
        oceancolor="rgba(15,23,42,0.6)",
        showcoastlines=True,
        coastlinecolor="rgba(148,163,184,0.5)",
        showlakes=False,
        showrivers=False,
    )

    fig.update_layout(
        **_base_layout(title=dict(text=title, x=0.5)),
        geo=dict(bgcolor="rgba(15,23,42,0)"),
    )
    return fig


def plot_feature_importance(
    importances: pd.Series | None = None,
    title: str = "Feature Importance",
    top_n: int = 10,
) -> go.Figure:
    """Plot a horizontal bar chart of feature importances.

    Parameters
    ----------
    importances : pd.Series | None, optional
        Feature importances indexed by feature name.
    title : str, optional
        Chart title.
    top_n : int, optional
        Number of top features to display. Defaults to 10.

    Returns
    -------
    go.Figure
        Horizontal bar chart.
    """
    fig = go.Figure()

    if importances is not None and not importances.empty:
        top = importances.nlargest(top_n).sort_values()
        colors = px.colors.sequential.Blues[2:]
        bar_colors = colors * (len(top) // len(colors) + 1)
        fig.add_trace(go.Bar(
            x=top.values,
            y=top.index,
            orientation="h",
            marker=dict(color=bar_colors[:len(top)]),
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        ))
    else:
        _add_placeholder_annotation(fig, "Train a model to see feature importance")

    fig.update_layout(
        **_base_layout(
            title=dict(text=title, x=0.5),
            xaxis=dict(title="Importance"),
            yaxis=dict(title=""),
        )
    )
    return fig


# ── Helpers ───────────────────────────────────────────────────────────────────

def _add_placeholder_annotation(fig: go.Figure, text: str) -> None:
    """Add a centred placeholder annotation to an empty figure."""
    fig.add_annotation(
        text=text.replace("\n", "<br>"),
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=14, color=_COLORS["muted"]),
        align="center",
    )
    fig.update_layout(
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
    )
