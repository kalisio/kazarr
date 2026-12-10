"""Polygon selection for extractions: the grid points inside a GeoJSON
Polygon or MultiPolygon (with holes, if any)."""

import numpy as np
import shapely
from shapely.geometry import shape
from shapely.validation import explain_validity

from src import exceptions

POLYGON_TYPES = ("Polygon", "MultiPolygon")


def parse_polygon(geometry: dict):
    """Build a (prepared) shapely geometry from a GeoJSON Polygon or
    MultiPolygon geometry, rejecting invalid ones (self-intersections, ...)
    instead of silently fixing them."""
    geometry_type = geometry.get("type") if isinstance(geometry, dict) else None
    if geometry_type not in POLYGON_TYPES:
        raise exceptions.InvalidPolygon(
            f"Geometry type must be one of {', '.join(POLYGON_TYPES)}, got '{geometry_type}'."
        )
    try:
        polygon = shape(geometry)
    except Exception as e:  # malformed coordinates
        raise exceptions.InvalidPolygon(f"Malformed coordinates: {e}") from e
    if polygon.is_empty:
        raise exceptions.InvalidPolygon("The polygon is empty.")
    if not polygon.is_valid:
        raise exceptions.InvalidPolygon(explain_validity(polygon))
    shapely.prepare(polygon)
    return polygon


def polygon_bbox(polygon) -> tuple[float, float, float, float]:
    """(lon_min, lat_min, lon_max, lat_max) of the polygon."""
    lon_min, lat_min, lon_max, lat_max = polygon.bounds
    return float(lon_min), float(lat_min), float(lon_max), float(lat_max)


def polygon_mask(polygon, lons, lats) -> np.ndarray:
    """Whether each point (lons, lats, arrays of the same shape) is inside the
    polygon or on its boundary.

    The longitudes of the points are first wrapped into the 360° window
    starting at the west bound of the polygon, so that a dataset in [0, 360]
    can be selected with a polygon in [-180, 180] (and conversely), and so that
    a polygon written with continuous longitudes across the antimeridian
    (e.g. from 170 to 190) selects the points on both sides of it.
    """
    lons = np.asarray(lons, dtype=float)
    lats = np.asarray(lats, dtype=float)
    lon_min = polygon.bounds[0]
    wrapped_lons = lon_min + np.mod(lons - lon_min, 360.0)
    mask = shapely.intersects_xy(polygon, wrapped_lons, lats)
    return np.asarray(mask, dtype=bool) & np.isfinite(lons) & np.isfinite(lats)
