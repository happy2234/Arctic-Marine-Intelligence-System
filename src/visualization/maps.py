"""
src.visualization.maps
=======================
Folium/Leafmap interactive map factories for AMIS.

Returns ``folium.Map`` or HTML strings suitable for embedding
in Gradio ``gr.HTML`` components.

Design
------
- Base map: CartoDB Dark Matter (dark scientific aesthetic)
- Arctic projection centred on 72°N, 155°W
- Consistent layer naming for easy toggle
- All maps include a scale bar and layer control

Notes
-----
Tile-based maps are returned as HTML strings for Gradio embedding.
"""

from __future__ import annotations

from typing import Any

from loguru import logger


def build_arctic_basemap(
    center_lat: float = 72.0,
    center_lon: float = -155.0,
    zoom: int = 3,
    tiles: str = "CartoDB dark_matter",
) -> "folium.Map":
    """Build the standard AMIS Arctic base map.

    Parameters
    ----------
    center_lat : float, optional
        Map centre latitude. Defaults to 72°N.
    center_lon : float, optional
        Map centre longitude. Defaults to 155°W.
    zoom : int, optional
        Initial zoom level. Defaults to 3.
    tiles : str, optional
        Tile layer name. Defaults to CartoDB Dark Matter.

    Returns
    -------
    folium.Map
        Configured base map without data layers.

    Raises
    ------
    ImportError
        If folium is not installed.
    """
    try:
        import folium
    except ImportError as exc:
        raise ImportError(
            "folium is required for interactive maps. "
            "Install with: pip install folium"
        ) from exc

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        tiles=tiles,
        control_scale=True,
    )
    folium.LayerControl().add_to(m)
    logger.debug(f"Arctic base map created (centre={center_lat}°N, {abs(center_lon)}°W).")
    return m


def add_sst_layer(
    m: "folium.Map",
    sst_grid: "pd.DataFrame | None" = None,
    layer_name: str = "Sea Surface Temperature",
) -> "folium.Map":
    """Add an SST heatmap layer to an existing folium map.

    Parameters
    ----------
    m : folium.Map
        Base map to add the layer to.
    sst_grid : pd.DataFrame | None, optional
        DataFrame with columns: latitude, longitude, sst.
        If ``None``, skips layer creation (no data yet).
    layer_name : str, optional
        Layer name in the LayerControl.

    Returns
    -------
    folium.Map
        Map with SST layer added (or unchanged if no data).
    """
    if sst_grid is None or sst_grid.empty:
        logger.debug("add_sst_layer: no data provided; layer not added.")
        return m

    try:
        from folium.plugins import HeatMap
    except ImportError as exc:
        raise ImportError("folium.plugins is required for HeatMap.") from exc

    heat_data = [
        [row["latitude"], row["longitude"], row["sst"]]
        for _, row in sst_grid.iterrows()
    ]
    HeatMap(
        heat_data,
        name=layer_name,
        radius=15,
        blur=20,
        min_opacity=0.4,
        gradient={"0.0": "blue", "0.5": "yellow", "1.0": "red"},
    ).add_to(m)

    logger.debug(f"SST heatmap layer added ({len(heat_data)} points).")
    return m


def add_species_layer(
    m: "folium.Map",
    survey_df: "pd.DataFrame | None" = None,
    species_name: str = "Species",
    cpue_col: str = "cpue_kg_km2",
    layer_name: str | None = None,
) -> "folium.Map":
    """Add species CPUE point markers to an existing folium map.

    Parameters
    ----------
    m : folium.Map
        Base map.
    survey_df : pd.DataFrame | None, optional
        Survey DataFrame with latitude, longitude, and CPUE columns.
    species_name : str, optional
        Species common name for popup labels.
    cpue_col : str, optional
        CPUE column name.
    layer_name : str | None, optional
        Layer control label.

    Returns
    -------
    folium.Map
        Map with species markers.
    """
    if survey_df is None or survey_df.empty:
        logger.debug("add_species_layer: no data provided; layer not added.")
        return m

    import folium
    layer_name = layer_name or f"{species_name} Survey"
    group = folium.FeatureGroup(name=layer_name)

    for _, row in survey_df.iterrows():
        cpue = row.get(cpue_col, 0.0)
        radius = max(3, min(20, float(cpue) ** 0.4))
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=radius,
            color="#FB923C",
            fill=True,
            fill_color="#FB923C",
            fill_opacity=0.6,
            tooltip=f"{species_name}: {cpue:.1f} kg/km²",
            popup=folium.Popup(
                f"<b>{species_name}</b><br>"
                f"CPUE: {cpue:.2f} kg/km²<br>"
                f"Lat: {row['latitude']:.2f}°, Lon: {row['longitude']:.2f}°",
                max_width=200,
            ),
        ).add_to(group)

    group.add_to(m)
    logger.debug(f"Species layer '{layer_name}' added ({len(survey_df)} hauls).")
    return m


def map_to_html(m: "folium.Map") -> str:
    """Render a folium map to an HTML string for Gradio embedding.

    Parameters
    ----------
    m : folium.Map
        Folium map object.

    Returns
    -------
    str
        HTML string with embedded JavaScript and CSS.
    """
    html = m._repr_html_()
    logger.debug("Map rendered to HTML string.")
    return html


def build_placeholder_map_html(message: str = "Map will load when data is available.") -> str:
    """Return a styled placeholder HTML string for an empty map panel.

    Parameters
    ----------
    message : str, optional
        Message to display in the placeholder.

    Returns
    -------
    str
        HTML string.
    """
    return f"""
<div style="
    width: 100%;
    height: 400px;
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border: 1px solid rgba(56,189,248,0.2);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 12px;
">
    <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="1.5">
        <path d="M3 12a9 9 0 1 0 18 0 9 9 0 0 0-18 0Z"/>
        <path d="M3.6 9h16.8M3.6 15h16.8M11.5 3a17 17 0 0 0 0 18M12.5 3a17 17 0 0 1 0 18"/>
    </svg>
    <p style="color:#64748B; font-family:Inter,sans-serif; font-size:14px; margin:0; text-align:center;">
        {message}
    </p>
</div>
"""
