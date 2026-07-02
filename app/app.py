"""
app.app
========
AMIS Gradio Application — Main Entry Point

Assembles the full AMIS dashboard from page and component modules.
No emojis — tab labels use plain text only.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0

Launch
------
    conda activate amis
    python app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on the Python path when run directly
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import gradio as gr
from loguru import logger

from src.utils.logging import setup_logging
from src.utils.config import settings

from app.components.theme import get_theme, AMIS_CSS
from app.components.cards import amis_header, amis_footer
from app.components.sidebar import build_sidebar
from app.pages.overview import render_overview_tab
from app.pages.data_sources import create_data_sources_page
from app.pages.climate import create_climate_page
from app.pages.fisheries import render_fisheries_tab
from app.pages.forecast import render_forecast_tab
from app.pages.explainability import render_explainability_tab
from app.pages.export import render_export_tab


# ── Logging ────────────────────────────────────────────────────────────────────
setup_logging()
logger.info("Starting AMIS v0.1.0")


# ── Application builder ────────────────────────────────────────────────────────

def build_app() -> gr.Blocks:
    """Assemble and return the AMIS Gradio application.

    Returns
    -------
    gr.Blocks
        Configured Gradio Blocks application.
    """
    theme = get_theme()

    with gr.Blocks(
        title="AMIS — Arctic Marine Intelligence System",
        analytics_enabled=False,
    ) as demo:

        # ── Header ─────────────────────────────────────────────────────────────
        gr.HTML(amis_header())

        # ── Main Layout ────────────────────────────────────────────────────────
        with gr.Row(equal_height=False):

            # ── Sidebar ────────────────────────────────────────────────────────
            with gr.Column(scale=1, min_width=250, elem_classes=["amis-sidebar"]):
                gr.HTML("""
<div style="font-size:11px;font-weight:600;color:var(--text-secondary);
            letter-spacing:0.08em;text-transform:uppercase;
            border-bottom:1px solid var(--border);padding-bottom:8px;
            margin-bottom:4px;">Controls</div>
""")
                controls = build_sidebar()

            # ── Main Panel ─────────────────────────────────────────────────────
            with gr.Column(scale=4):
                with gr.Tabs(elem_id="amis-main-tabs"):

                    with gr.Tab("Research Overview", id="tab-overview"):
                        render_overview_tab()

                    create_data_sources_page()
                    create_climate_page()

                    with gr.Tab("Fisheries Survey", id="tab-fisheries"):
                        fisheries_components = render_fisheries_tab(controls)

                    with gr.Tab("Species Forecast", id="tab-forecast"):
                        forecast_components = render_forecast_tab(controls)

                    with gr.Tab("Explainability", id="tab-explainability"):
                        xai_components = render_explainability_tab(controls)

                    with gr.Tab("Export", id="tab-export"):
                        export_components = render_export_tab(controls)

        # ── Footer ─────────────────────────────────────────────────────────────
        gr.HTML(amis_footer())

        # ── Callbacks ──────────────────────────────────────────────────────────

        logger.info("AMIS application assembled successfully.")

    return demo


# ── Entry Point ────────────────────────────────────────────────────────────────

def main() -> None:
    """Launch the AMIS dashboard."""
    demo = build_app()
    demo.launch(
        server_name=settings.app.host,
        server_port=settings.app.port,
        share=settings.app.share,
        show_error=True,
        theme=get_theme(),
        css=AMIS_CSS,
    )


if __name__ == "__main__":
    main()
