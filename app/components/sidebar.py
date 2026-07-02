"""
app.components.sidebar
=======================
Reusable sidebar control factory for the AMIS dashboard.

Creates the standard control panel used across all pages.
No emojis — section labels use text only.

Author: happy2234
Repository: https://github.com/happy2234/Arctic-Marine-Intelligence-System
License: Apache 2.0
"""

from __future__ import annotations

import yaml
from pathlib import Path
from loguru import logger
import gradio as gr

from src.utils.config import resolve_path


# ── Data loaders ──────────────────────────────────────────────────────────────

def _load_species_choices() -> list[tuple[str, str]]:
    try:
        path = resolve_path("config/species.yaml")
        with open(path, "r") as fh:
            catalog = yaml.safe_load(fh)
        return [
            (f"{s['common_name']} ({s['scientific_name']})", str(s["afsc_code"]))
            for s in catalog.get("species", [])
        ]
    except Exception as exc:
        logger.warning(f"Could not load species catalog: {exc}")
        return [("Walleye Pollock (Gadus chalcogrammus)", "21740")]


def _load_variable_choices() -> list[tuple[str, str]]:
    try:
        path = resolve_path("config/variables.yaml")
        with open(path, "r") as fh:
            var_cfg = yaml.safe_load(fh)
        climate_vars = var_cfg.get("variable_groups", {}).get("climate", {}).get("variables", [])
        variables = var_cfg.get("variables", {})
        return [(variables[k]["label"], k) for k in climate_vars if k in variables]
    except Exception as exc:
        logger.warning(f"Could not load variable config: {exc}")
        return [
            ("Sea Surface Temperature", "sst"),
            ("SST Anomaly", "sst_anomaly"),
            ("Sea Ice Concentration", "ice_concentration"),
        ]


# ── Sidebar builder ────────────────────────────────────────────────────────────

def build_sidebar() -> dict[str, gr.components.Component]:
    """Build the AMIS sidebar controls.

    Returns a dictionary of named Gradio components for callback wiring.
    Must be called inside a ``gr.Column`` block.

    Returns
    -------
    dict[str, gr.components.Component]
        Named control components.
    """
    species_choices = _load_species_choices()
    variable_choices = _load_variable_choices()

    survey_choices = [
        ("Eastern Bering Sea (EBS)", "EBS"),
        ("Northern Bering Sea (NBS)", "NBS"),
        ("Gulf of Alaska (GOA)", "GOA"),
        ("Aleutian Islands (AI)", "AI"),
    ]
    dataset_choices = [
        ("NOAA OISST v2.1 — Sea Surface Temperature", "oisst"),
        ("NOAA AFSC — Fisheries Survey", "afsc"),
        ("NSIDC Sea Ice Index v3", "sea_ice"),
    ]
    model_choices = [
        ("Random Forest", "random_forest"),
        ("XGBoost", "xgboost"),
    ]

    # ── Dataset group ──────────────────────────────────────────────────────────
    gr.HTML('<div class="sidebar-group-label">Dataset</div><div class="sidebar-divider"></div>')
    dataset_selector = gr.Dropdown(
        choices=dataset_choices,
        value="oisst",
        label="Active Dataset",
        elem_id="sidebar-dataset",
    )

    # ── Species group ──────────────────────────────────────────────────────────
    gr.HTML('<div class="sidebar-group-label" style="margin-top:14px;">Species</div><div class="sidebar-divider"></div>')
    species_selector = gr.Dropdown(
        choices=species_choices,
        value=species_choices[0][1] if species_choices else None,
        label="Target Species",
        elem_id="sidebar-species",
    )
    survey_selector = gr.Dropdown(
        choices=survey_choices,
        value="EBS",
        label="Survey Region",
        elem_id="sidebar-survey",
    )

    # ── Climate variable ───────────────────────────────────────────────────────
    gr.HTML('<div class="sidebar-group-label" style="margin-top:14px;">Climate Variable</div><div class="sidebar-divider"></div>')
    variable_selector = gr.Dropdown(
        choices=variable_choices,
        value=variable_choices[0][1] if variable_choices else "sst",
        label="Variable",
        elem_id="sidebar-variable",
    )

    # ── Time range ─────────────────────────────────────────────────────────────
    gr.HTML('<div class="sidebar-group-label" style="margin-top:14px;">Time Range</div><div class="sidebar-divider"></div>')
    year_range_slider = gr.Slider(
        minimum=1982,
        maximum=2023,
        value=[2000, 2023],
        step=1,
        label="Analysis Period",
        elem_id="sidebar-year-range",
    )
    forecast_year_slider = gr.Slider(
        minimum=2024,
        maximum=2035,
        value=2025,
        step=1,
        label="Forecast Year",
        elem_id="sidebar-forecast-year",
    )

    # ── Model ──────────────────────────────────────────────────────────────────
    gr.HTML('<div class="sidebar-group-label" style="margin-top:14px;">Model</div><div class="sidebar-divider"></div>')
    model_selector = gr.Dropdown(
        choices=model_choices,
        value="random_forest",
        label="Forecast Model",
        elem_id="sidebar-model",
    )

    # ── Actions ────────────────────────────────────────────────────────────────
    gr.HTML('<div class="sidebar-group-label" style="margin-top:16px;">Actions</div><div class="sidebar-divider"></div>')
    analyze_btn = gr.Button(
        "Analyze",
        variant="primary",
        elem_id="sidebar-analyze-btn",
        elem_classes=["amis-btn-primary"],
    )
    forecast_btn = gr.Button(
        "Forecast",
        variant="secondary",
        elem_id="sidebar-forecast-btn",
        elem_classes=["amis-btn-secondary"],
    )
    export_btn = gr.Button(
        "Export",
        variant="secondary",
        elem_id="sidebar-export-btn",
        elem_classes=["amis-btn-secondary"],
    )

    return {
        "dataset": dataset_selector,
        "species": species_selector,
        "survey": survey_selector,
        "variable": variable_selector,
        "year_range": year_range_slider,
        "forecast_year": forecast_year_slider,
        "model": model_selector,
        "analyze": analyze_btn,
        "forecast": forecast_btn,
        "export": export_btn,
    }
