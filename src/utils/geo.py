"""
src.utils.geo
==============
Geographic utilities for Arctic domain operations.

Provides bounding box constants, coordinate validation,
CRS helpers, and spatial filtering utilities for the
Arctic study region defined in ``config/settings.yaml``.

Notes
-----
All functions assume WGS84 (EPSG:4326) lon/lat input unless
explicitly stated otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from loguru import logger


# ── Constants ─────────────────────────────────────────────────────────────────

#: Default Arctic study region bounding box (WGS84)
ARCTIC_BBOX = {
    "lon_min": -180.0,
    "lon_max": 180.0,
    "lat_min": 55.0,
    "lat_max": 90.0,
}

#: NSIDC Sea Ice Polar Stereographic North (for sea ice grids)
ARCTIC_CRS = "EPSG:3413"

#: Standard WGS84
WGS84_CRS = "EPSG:4326"

#: Map center for visualization (approximate centroid of Arctic Ocean)
ARCTIC_MAP_CENTER: tuple[float, float] = (72.0, -155.0)


# ── Types ─────────────────────────────────────────────────────────────────────

class BoundingBox(NamedTuple):
    """Axis-aligned geographic bounding box in WGS84 degrees.

    Attributes
    ----------
    lon_min : float
        Western longitude boundary (−180 to 180).
    lon_max : float
        Eastern longitude boundary (−180 to 180).
    lat_min : float
        Southern latitude boundary (−90 to 90).
    lat_max : float
        Northern latitude boundary (−90 to 90).
    """

    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float

    def as_dict(self) -> dict[str, float]:
        """Return the bounding box as a plain dictionary."""
        return {
            "lon_min": self.lon_min,
            "lon_max": self.lon_max,
            "lat_min": self.lat_min,
            "lat_max": self.lat_max,
        }

    def as_shapely(self) -> "shapely.geometry.box":  # type: ignore[name-defined]
        """Return the bounding box as a Shapely box polygon.

        Returns
        -------
        shapely.geometry.Polygon
            Rectangle polygon.

        Raises
        ------
        ImportError
            If Shapely is not installed.
        """
        try:
            from shapely.geometry import box
        except ImportError as exc:
            raise ImportError(
                "Shapely is required for as_shapely(). "
                "Install with: pip install shapely"
            ) from exc
        return box(self.lon_min, self.lat_min, self.lon_max, self.lat_max)


#: Arctic study region as a BoundingBox named tuple
ARCTIC_DOMAIN = BoundingBox(
    lon_min=-180.0,
    lon_max=180.0,
    lat_min=55.0,
    lat_max=90.0,
)


# ── Validators ────────────────────────────────────────────────────────────────

def validate_latitude(lat: float) -> float:
    """Validate a latitude value is within −90 to 90 degrees.

    Parameters
    ----------
    lat : float
        Latitude in decimal degrees.

    Returns
    -------
    float
        The validated latitude.

    Raises
    ------
    ValueError
        If latitude is outside [−90, 90].
    """
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"Invalid latitude: {lat}. Must be in [−90, 90].")
    return lat


def validate_longitude(lon: float) -> float:
    """Validate a longitude value is within −180 to 180 degrees.

    Parameters
    ----------
    lon : float
        Longitude in decimal degrees.

    Returns
    -------
    float
        The validated longitude.

    Raises
    ------
    ValueError
        If longitude is outside [−180, 180].
    """
    if not -180.0 <= lon <= 180.0:
        raise ValueError(f"Invalid longitude: {lon}. Must be in [−180, 180].")
    return lon


def is_in_arctic_domain(lat: float, lon: float, bbox: BoundingBox = ARCTIC_DOMAIN) -> bool:
    """Check whether a point falls within the Arctic study domain.

    Parameters
    ----------
    lat : float
        Latitude in decimal degrees (WGS84).
    lon : float
        Longitude in decimal degrees (WGS84).
    bbox : BoundingBox, optional
        Study domain bounding box. Defaults to :data:`ARCTIC_DOMAIN`.

    Returns
    -------
    bool
        ``True`` if the point is inside the bounding box.
    """
    return (
        bbox.lat_min <= lat <= bbox.lat_max
        and bbox.lon_min <= lon <= bbox.lon_max
    )


# ── Grid Utilities ────────────────────────────────────────────────────────────

def make_arctic_grid(
    resolution_deg: float = 0.25,
    bbox: BoundingBox = ARCTIC_DOMAIN,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a regular lon/lat grid over the Arctic domain.

    Parameters
    ----------
    resolution_deg : float, optional
        Grid spacing in decimal degrees. Defaults to 0.25°
        (matching NOAA OISST resolution).
    bbox : BoundingBox, optional
        Study domain. Defaults to :data:`ARCTIC_DOMAIN`.

    Returns
    -------
    lons : np.ndarray
        1-D array of longitude values.
    lats : np.ndarray
        1-D array of latitude values.
    """
    lons = np.arange(bbox.lon_min, bbox.lon_max + resolution_deg, resolution_deg)
    lats = np.arange(bbox.lat_min, bbox.lat_max + resolution_deg, resolution_deg)
    logger.debug(
        f"Arctic grid created: {len(lons)} lons × {len(lats)} lats "
        f"at {resolution_deg}° resolution"
    )
    return lons, lats


def haversine_distance(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Calculate the great-circle distance between two points (km).

    Uses the haversine formula — accurate for short to medium distances.

    Parameters
    ----------
    lat1, lon1 : float
        Coordinates of the first point in decimal degrees.
    lat2, lon2 : float
        Coordinates of the second point in decimal degrees.

    Returns
    -------
    float
        Distance in kilometres.
    """
    R = 6371.0  # Earth radius in km
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c
