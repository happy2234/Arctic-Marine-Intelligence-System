"""
app.components.cards
=====================
Reusable HTML card components for the AMIS dashboard.

All functions return HTML strings for use in ``gr.HTML`` components.
Uses Tabler Icons (SVG) — no emojis.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations


# ── SVG Icon Library ──────────────────────────────────────────────────────────
# Subset of Tabler Icons used across the dashboard.

_ICONS = {
    "thermometer": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M10 13.5a4 4 0 1 0 4 0V5a2 2 0 0 0-4 0v8.5z"/><line x1="12" y1="9" x2="14" y2="9"/><line x1="12" y1="12" x2="14" y2="12"/></svg>',
    "snowflake": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="2" x2="12" y2="22"/><path d="m20 10-8-8-8 8"/><path d="m20 14-8 8-8-8"/><line x1="2" y1="12" x2="22" y2="12"/><path d="m10 4-2 2 2 2"/><path d="m14 4 2 2-2 2"/><path d="m10 20-2-2 2-2"/><path d="m14 20 2-2-2-2"/></svg>',
    "ship": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 20a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2"/><path d="M5 20a2 2 0 0 1-2-2v-1l7-3 7 3v1a2 2 0 0 1-2 2z"/><path d="M12 15V3"/><path d="M9 6l3-3 3 3"/></svg>',
    "fish": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M18 6.002C15.4 3.4 11 2 7 4 4 5.5 2 8.5 2 12s2 6.5 5 8c4 2 8.4.6 11-2.002"/><path d="M15 9.5c0 3-2 5-4 6.5"/><path d="M19.5 8.5 22 12l-2.5 3.5"/><path d="M17 12h5"/></svg>',
    "chart-line": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>',
    "database": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4.03 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4.03 3 9 3s9-1.34 9-3"/></svg>',
    "search": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
    "download": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
    "info": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
    "alert-triangle": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "check-circle": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "map": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polygon points="1 6 1 22 8 18 16 22 23 18 23 2 16 6 8 2 1 6"/><line x1="8" y1="2" x2="8" y2="18"/><line x1="16" y1="6" x2="16" y2="22"/></svg>',
    "settings": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>',
    "bar-chart": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/><line x1="2" y1="20" x2="22" y2="20"/></svg>',
    "cpu": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M9 2v2M15 20v2M9 20v2M2 15h2M2 9h2M20 15h2M20 9h2"/></svg>',
    "activity": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "globe": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>',
    "file-text": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg>',
    "package": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="16.5" y1="9.4" x2="7.5" y2="4.21"/><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>',
}


def icon(name: str, size: int = 14, color: str = "currentColor") -> str:
    """Return an SVG icon string by Tabler icon name.

    Parameters
    ----------
    name : str
        Icon name from the internal library.
    size : int, optional
        Icon size in pixels. Defaults to 14.
    color : str, optional
        SVG stroke color. Defaults to ``currentColor``.

    Returns
    -------
    str
        SVG string, or empty string if name not found.
    """
    svg = _ICONS.get(name, "")
    if svg and size != 16:
        svg = svg.replace('width="16"', f'width="{size}"').replace('height="16"', f'height="{size}"')
    if svg and color != "currentColor":
        svg = svg.replace('stroke="currentColor"', f'stroke="{color}"')
    return svg


# ── Card Components ───────────────────────────────────────────────────────────

def metric_card(
    value: str,
    label: str,
    note: str = "",
    icon_name: str = "activity",
    value_color: str = "var(--accent-blue)",
) -> str:
    """Render a metric summary card.

    Parameters
    ----------
    value : str
        Primary metric value (displayed prominently in monospace).
    label : str
        Short metric label.
    note : str, optional
        Secondary note or context string.
    icon_name : str, optional
        Tabler icon name.
    value_color : str, optional
        CSS color for the value text.

    Returns
    -------
    str
        HTML string.
    """
    note_html = f'<div class="metric-note">{note}</div>' if note else ""
    return f"""
<div class="amis-metric-card">
    <div style="color:{value_color};display:flex;justify-content:center;margin-bottom:6px;">
        {icon(icon_name, size=18, color=value_color)}
    </div>
    <div class="metric-value" style="color:{value_color};">{value}</div>
    <div class="metric-label">{label}</div>
    {note_html}
</div>
"""


def dataset_status_card(
    name: str,
    status: str,
    description: str,
    temporal_range: str = "",
    source: str = "",
) -> str:
    """Render a dataset availability status card.

    Parameters
    ----------
    name : str
        Dataset name.
    status : str
        One of ``"available"``, ``"pending"``, ``"unavailable"``.
    description : str
        Short description of the dataset.
    temporal_range : str, optional
        Temporal coverage string.
    source : str, optional
        Provider abbreviation.

    Returns
    -------
    str
        HTML string.
    """
    status_config = {
        "available":   ("status-available",   "Available"),
        "pending":     ("status-pending",     "Pending Download"),
        "unavailable": ("status-unavailable", "Not Configured"),
    }
    cls, label = status_config.get(status, ("status-unavailable", "Unknown"))

    meta_parts = []
    if temporal_range:
        meta_parts.append(f'<span style="color:var(--text-muted);font-size:11px;">{temporal_range}</span>')
    if source:
        meta_parts.append(f'<span style="color:var(--text-muted);font-size:11px;">{source}</span>')
    meta_html = (
        '<div style="display:flex;gap:16px;margin-top:8px;">' + "".join(meta_parts) + "</div>"
        if meta_parts else ""
    )

    return f"""
<div class="amis-card" style="padding:14px 16px; margin-bottom:8px;">
    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px;">
        <span style="font-weight:600;font-size:13px;color:var(--text-primary);">{name}</span>
        <span class="status-badge {cls}">
            <span class="status-dot"></span>{label}
        </span>
    </div>
    <div style="font-size:12px;color:var(--text-secondary);line-height:1.5;">{description}</div>
    {meta_html}
</div>
"""


def section_header(title: str, subtitle: str = "", icon_name: str = "") -> str:
    """Render a section header.

    Parameters
    ----------
    title : str
        Section title.
    subtitle : str, optional
        Descriptive subtitle.
    icon_name : str, optional
        Tabler icon name.

    Returns
    -------
    str
        HTML string.
    """
    icon_html = f'<span style="color:var(--accent-blue);">{icon(icon_name, 14)}</span>' if icon_name else ""
    subtitle_html = (
        f'<p style="font-size:12px;color:var(--text-muted);margin:3px 0 0 0;">{subtitle}</p>'
        if subtitle else ""
    )
    return f"""
<div style="margin-bottom:12px;">
    <div class="amis-section-header">
        {icon_html}
        {title}
    </div>
    {subtitle_html}
</div>
"""


def alert_box(text: str, kind: str = "info") -> str:
    """Render an information/warning/success alert box.

    Parameters
    ----------
    text : str
        Alert message.
    kind : str, optional
        One of ``"info"``, ``"warning"``, ``"success"``.

    Returns
    -------
    str
        HTML string.
    """
    config = {
        "info":    ("amis-alert-info",    "info",           "var(--accent-blue)"),
        "warning": ("amis-alert-warning", "alert-triangle", "var(--accent-amber)"),
        "success": ("amis-alert-success", "check-circle",   "var(--accent-green)"),
    }
    cls, icon_name, color = config.get(kind, config["info"])
    return f"""
<div class="amis-alert {cls}">
    <span style="color:{color};">{icon(icon_name, 15)}</span>
    <span>{text}</span>
</div>
"""


def placeholder_panel(message: str, height: int = 360) -> str:
    """Return a styled placeholder panel for unloaded content.

    Parameters
    ----------
    message : str
        Message to display.
    height : int, optional
        Panel minimum height in pixels.

    Returns
    -------
    str
        HTML string.
    """
    return f"""
<div class="amis-placeholder" style="min-height:{height}px;">
    {icon("globe", 36, "#253048")}
    <p style="margin:0;text-align:center;max-width:320px;line-height:1.5;">{message}</p>
</div>
"""


def amis_header() -> str:
    """Return the AMIS application header HTML.

    Returns
    -------
    str
        Header HTML with SVG logo, title, subtitle, and version badge.
    """
    logo_svg = """
<svg id="amis-logo" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
    <circle cx="18" cy="18" r="17" stroke="#253048" stroke-width="1"/>
    <circle cx="18" cy="18" r="17" stroke="#38bdf8" stroke-width="1" stroke-dasharray="4 2" opacity="0.4"/>
    <path d="M8 24 Q12 10 18 18 Q24 26 28 14" stroke="#38bdf8" stroke-width="1.5" fill="none" stroke-linecap="round"/>
    <circle cx="18" cy="18" r="2" fill="#38bdf8" opacity="0.8"/>
    <circle cx="8"  cy="24" r="1.5" fill="#38bdf8" opacity="0.4"/>
    <circle cx="28" cy="14" r="1.5" fill="#38bdf8" opacity="0.4"/>
</svg>
"""
    return f"""
<div id="amis-header">
    {logo_svg}
    <div>
        <h1 id="amis-title">Arctic Marine Intelligence System</h1>
        <p id="amis-subtitle">Scientific Software Platform &middot; Arctic Ecosystem Research</p>
    </div>
    <div class="amis-header-spacer"></div>
    <span id="amis-version-badge">AMIS v0.1.0</span>
</div>
"""


def amis_footer() -> str:
    """Return the application footer HTML.

    Returns
    -------
    str
        Footer with data attribution and license.
    """
    return """
<div id="amis-footer">
    <span>Data Sources: NOAA OISST &middot; NOAA AFSC &middot; NSIDC Sea Ice Index &middot; Copernicus Marine</span>
    <span>AMIS &mdash; Apache License 2.0 &mdash; github.com/happy2234/Arctic-Marine-Intelligence-System</span>
</div>
"""
