"""
app.components.theme
=====================
AMIS Gradio theme and global CSS.

Implements a professional dark scientific interface inspired by
NASA Earthdata, NOAA Climate Dashboard, and Copernicus Marine Service.

Color palette
-------------
- Background:     #0a0f1e  (Near-black navy)
- Surface:        #111827  (Slate 900)
- Surface raised: #1a2236  (Slate 800)
- Border:         #253048  (Slate 700)
- Text primary:   #e2e8f0  (Slate 200)
- Text secondary: #94a3b8  (Slate 400)
- Text muted:     #475569  (Slate 600)
- Accent blue:    #38bdf8  (Sky 400)
- Accent indigo:  #818cf8  (Indigo 400)
- Accent green:   #34d399  (Emerald 400)
- Accent amber:   #fbbf24  (Amber 400)
- Danger:         #f87171  (Red 400)

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

import gradio as gr


# ── Custom CSS ────────────────────────────────────────────────────────────────

AMIS_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* Tabler Icons CDN — loaded for SVG icon usage */

:root {
    --bg-base:          #0a0f1e;
    --bg-surface:       #111827;
    --bg-raised:        #1a2236;
    --bg-elevated:      #1e2d47;
    --border:           #253048;
    --border-accent:    rgba(56,189,248,0.25);
    --border-subtle:    rgba(37,48,72,0.8);
    --text-primary:     #e2e8f0;
    --text-secondary:   #94a3b8;
    --text-muted:       #475569;
    --accent-blue:      #38bdf8;
    --accent-indigo:    #818cf8;
    --accent-green:     #34d399;
    --accent-amber:     #fbbf24;
    --accent-red:       #f87171;
    --accent-blue-dim:  rgba(56,189,248,0.08);
    --radius-sm:        4px;
    --radius:           6px;
    --radius-lg:        10px;
    --shadow-sm:        0 1px 3px rgba(0,0,0,0.4);
    --shadow:           0 4px 16px rgba(0,0,0,0.5);
    --shadow-lg:        0 8px 32px rgba(0,0,0,0.6);
    --transition:       0.15s ease;
    --font-mono:        'JetBrains Mono', 'Fira Code', 'Cascadia Code', monospace;
    --font-sans:        'Inter', system-ui, -apple-system, sans-serif;
}

/* ── Base ──────────────────────────────────────────────────────────────────── */
html, body, .gradio-container {
    background: var(--bg-base) !important;
    color: var(--text-primary) !important;
    font-family: var(--font-sans) !important;
    font-size: 14px;
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
}

* { box-sizing: border-box; }

/* ── Application Header ────────────────────────────────────────────────────── */
#amis-header {
    background: linear-gradient(180deg, #0d1526 0%, #0a0f1e 100%);
    border-bottom: 1px solid var(--border);
    padding: 14px 28px;
    display: flex;
    align-items: center;
    gap: 14px;
}

#amis-logo {
    width: 36px;
    height: 36px;
    flex-shrink: 0;
}

#amis-title {
    font-size: 18px;
    font-weight: 600;
    letter-spacing: -0.2px;
    color: var(--text-primary);
    margin: 0;
    line-height: 1.3;
}

#amis-subtitle {
    font-size: 11px;
    color: var(--text-muted);
    margin: 1px 0 0 0;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    font-weight: 400;
}

.amis-header-spacer { flex: 1; }

#amis-version-badge {
    padding: 3px 10px;
    background: var(--bg-raised);
    border: 1px solid var(--border);
    border-radius: 20px;
    font-size: 11px;
    color: var(--text-secondary);
    font-family: var(--font-mono);
    white-space: nowrap;
}

/* ── Navigation Tabs ───────────────────────────────────────────────────────── */
.tab-nav, .tabs > .tab-nav {
    background: var(--bg-surface) !important;
    border-bottom: 1px solid var(--border) !important;
    padding: 0 12px !important;
    gap: 0 !important;
}

.tab-nav button {
    color: var(--text-muted) !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
    padding: 10px 16px !important;
    border: none !important;
    background: transparent !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    transition: color var(--transition), border-color var(--transition) !important;
    letter-spacing: 0.01em !important;
    margin: 0 !important;
}

.tab-nav button:hover {
    color: var(--text-secondary) !important;
    background: rgba(255,255,255,0.03) !important;
}

.tab-nav button.selected {
    color: var(--accent-blue) !important;
    background: transparent !important;
    border-bottom-color: var(--accent-blue) !important;
}

/* ── Layout ────────────────────────────────────────────────────────────────── */
.gradio-container > .main {
    background: var(--bg-base) !important;
}

/* ── Sidebar ───────────────────────────────────────────────────────────────── */
.amis-sidebar {
    background: var(--bg-surface);
    border-right: 1px solid var(--border);
    padding: 16px 14px;
    min-height: calc(100vh - 80px);
}

.sidebar-group-label {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 18px 0 6px 2px;
    display: flex;
    align-items: center;
    gap: 6px;
}

.sidebar-group-label:first-child {
    margin-top: 4px;
}

.sidebar-divider {
    height: 1px;
    background: var(--border);
    margin: 6px 0 12px;
}

/* ── Gradio Input Overrides ─────────────────────────────────────────────────── */
.gradio-dropdown > label > span,
.gradio-slider > label > span,
label span {
    font-size: 11.5px !important;
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}

select, .wrap-inner {
    background: var(--bg-raised) !important;
    border-color: var(--border) !important;
    color: var(--text-primary) !important;
    border-radius: var(--radius) !important;
    font-size: 13px !important;
}

input[type="range"] {
    accent-color: var(--accent-blue);
}

/* ── Buttons ───────────────────────────────────────────────────────────────── */
.amis-btn-primary {
    background: var(--accent-blue) !important;
    color: #0a0f1e !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    border: none !important;
    border-radius: var(--radius) !important;
    padding: 8px 16px !important;
    width: 100% !important;
    transition: opacity var(--transition) !important;
    letter-spacing: 0.01em !important;
}

.amis-btn-primary:hover { opacity: 0.88 !important; }

.amis-btn-secondary {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 8px 16px !important;
    width: 100% !important;
    transition: border-color var(--transition), color var(--transition) !important;
}

.amis-btn-secondary:hover {
    border-color: var(--accent-blue) !important;
    color: var(--accent-blue) !important;
}

/* ── Cards ─────────────────────────────────────────────────────────────────── */
.amis-card {
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 18px 20px;
}

.amis-card-raised {
    background: var(--bg-raised);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 18px 20px;
}

.amis-metric-card {
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 16px 18px;
    text-align: center;
}

.metric-value {
    font-size: 26px;
    font-weight: 700;
    color: var(--accent-blue);
    font-family: var(--font-mono);
    line-height: 1.2;
    letter-spacing: -0.5px;
}

.metric-label {
    font-size: 10.5px;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 5px;
    font-weight: 500;
}

.metric-note {
    font-size: 11px;
    color: var(--text-muted);
    margin-top: 3px;
    font-style: italic;
}

/* ── Status Indicators ─────────────────────────────────────────────────────── */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 500;
    font-family: var(--font-mono);
}

.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    flex-shrink: 0;
}

.status-available .status-dot  { background: var(--accent-green); }
.status-pending .status-dot    { background: var(--accent-amber); }
.status-unavailable .status-dot{ background: var(--text-muted); }

.status-available  { background: rgba(52,211,153,0.08);  border: 1px solid rgba(52,211,153,0.2);  color: var(--accent-green); }
.status-pending    { background: rgba(251,191,36,0.08);  border: 1px solid rgba(251,191,36,0.2);  color: var(--accent-amber); }
.status-unavailable{ background: rgba(71,85,105,0.1);   border: 1px solid var(--border);          color: var(--text-muted); }

/* ── Section Headers ───────────────────────────────────────────────────────── */
.amis-section-header {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 20px 0 10px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 8px;
}

.amis-section-header svg {
    flex-shrink: 0;
    color: var(--accent-blue);
}

/* ── Info and Alert Boxes ──────────────────────────────────────────────────── */
.amis-alert {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 11px 14px;
    border-radius: var(--radius);
    font-size: 13px;
    line-height: 1.5;
}

.amis-alert svg { flex-shrink: 0; margin-top: 2px; }

.amis-alert-info    { background: var(--accent-blue-dim); border: 1px solid rgba(56,189,248,0.15); color: var(--text-secondary); }
.amis-alert-warning { background: rgba(251,191,36,0.06);  border: 1px solid rgba(251,191,36,0.2);  color: var(--text-secondary); }
.amis-alert-success { background: rgba(52,211,153,0.06);  border: 1px solid rgba(52,211,153,0.2);  color: var(--text-secondary); }

/* ── Research Summary ──────────────────────────────────────────────────────── */
.research-summary {
    background: var(--bg-raised);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent-blue);
    border-radius: var(--radius);
    padding: 16px 20px;
    font-size: 13px;
    line-height: 1.75;
    color: var(--text-secondary);
}

.research-summary strong { color: var(--text-primary); font-weight: 600; }

/* ── Data Table Override ───────────────────────────────────────────────────── */
.gradio-dataframe table {
    background: var(--bg-surface) !important;
    border-color: var(--border) !important;
}

.gradio-dataframe th {
    background: var(--bg-raised) !important;
    color: var(--text-secondary) !important;
    font-size: 11px !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600 !important;
}

.gradio-dataframe td {
    color: var(--text-primary) !important;
    font-family: var(--font-mono) !important;
    font-size: 12.5px !important;
    border-color: var(--border) !important;
}

/* ── Plot Container ─────────────────────────────────────────────────────────── */
.gradio-plot {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-lg) !important;
}

/* ── Placeholder ────────────────────────────────────────────────────────────── */
.amis-placeholder {
    width: 100%;
    min-height: 360px;
    background: var(--bg-surface);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 10px;
    color: var(--text-muted);
    font-size: 13px;
}

.amis-placeholder svg { color: var(--border); }

/* ── Footer ─────────────────────────────────────────────────────────────────── */
#amis-footer {
    border-top: 1px solid var(--border);
    padding: 10px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11px;
    color: var(--text-muted);
    background: var(--bg-surface);
    font-family: var(--font-mono);
    letter-spacing: 0.02em;
}

/* ── Scrollbar ──────────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--text-muted); }
"""


def get_theme() -> gr.Theme:
    """Return the AMIS Gradio dark scientific theme.

    Returns
    -------
    gr.Theme
        Professional dark theme for the AMIS dashboard.
    """
    return gr.themes.Base(
        primary_hue=gr.themes.colors.sky,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
    ).set(
        body_background_fill="#0a0f1e",
        body_background_fill_dark="#0a0f1e",
        body_text_color="#e2e8f0",
        body_text_color_dark="#e2e8f0",
        block_background_fill="#111827",
        block_background_fill_dark="#111827",
        block_border_color="#253048",
        block_border_color_dark="#253048",
        block_label_text_color="#94a3b8",
        block_label_text_color_dark="#94a3b8",
        input_background_fill="#1a2236",
        input_background_fill_dark="#1a2236",
        input_border_color="#253048",
        input_border_color_dark="#253048",
        button_primary_background_fill="#38bdf8",
        button_primary_text_color="#0a0f1e",
        button_secondary_background_fill="transparent",
        button_secondary_text_color="#94a3b8",
        button_secondary_border_color="#253048",
    )
