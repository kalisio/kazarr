"""Polygon selection for extractions: the grid points inside a GeoJSON
Polygon or MultiPolygon (with holes, if any), or inside any of the features of
a FeatureCollection."""

import numpy as np
import shapely
from shapely.geometry import mapping, shape
from shapely.validation import explain_validity

from src import exceptions

POLYGON_TYPES = ("Polygon", "MultiPolygon")


def parse_polygon(geojson: dict) -> np.ndarray:
    """Build the shapely polygons of a GeoJSON Polygon or MultiPolygon geometry
    (array of one polygon), or of a FeatureCollection of them (one polygon per
    feature), rejecting invalid ones (self-intersections, ...) instead of
    silently fixing them.

    Unlike the parts of a MultiPolygon, the features of a collection may share
    borders or overlap (e.g. neighbouring municipalities). They are not merged:
    it takes seconds on large collections, and selecting points does not need it.
    """
    if not (isinstance(geojson, dict) and geojson.get("type") == "FeatureCollection"):
        return np.array([_parse_geometry(geojson)], dtype=object)
    polygons = []
    for index, feature in enumerate(geojson["features"]):
        try:
            polygons.append(_parse_geometry(feature["geometry"]))
        except exceptions.InvalidPolygon as e:
            raise exceptions.InvalidPolygon(e.reason, feature_index=index) from e
    return np.array(polygons, dtype=object)


def _rings_as_arrays(geometry_type: str, coordinates):
    """Coordinates with each ring as a numpy array: shapely then builds the
    polygon several times faster than from nested lists."""
    if geometry_type == "MultiPolygon":
        return [_rings_as_arrays("Polygon", part) for part in coordinates]
    return [np.asarray(ring, dtype=float) for ring in coordinates]


def _parse_geometry(geometry: dict):
    geometry_type = geometry.get("type") if isinstance(geometry, dict) else None
    if geometry_type not in POLYGON_TYPES:
        raise exceptions.InvalidPolygon(
            f"Geometry type must be one of {', '.join(POLYGON_TYPES)}, got '{geometry_type}'."
        )
    try:
        coordinates = _rings_as_arrays(geometry_type, geometry["coordinates"])
        polygon = shape({"type": geometry_type, "coordinates": coordinates})
    except Exception as e:  # malformed coordinates
        raise exceptions.InvalidPolygon(f"Malformed coordinates: {e}") from e
    if polygon.is_empty:
        raise exceptions.InvalidPolygon("The polygon is empty.")
    if not polygon.is_valid:
        raise exceptions.InvalidPolygon(explain_validity(polygon))
    return polygon


def merged_geojson(polygons: np.ndarray) -> dict:
    """GeoJSON geometry (Polygon or MultiPolygon) of the union of the polygons."""
    if len(polygons) == 1:
        return mapping(polygons[0])
    # Much faster than the general union, but only correct without overlaps
    # nor mismatched borders
    if shapely.coverage_is_valid(polygons):
        return mapping(shapely.coverage_union_all(polygons))
    return mapping(shapely.union_all(polygons))


def polygon_bbox(polygons: np.ndarray) -> tuple[float, float, float, float]:
    """(lon_min, lat_min, lon_max, lat_max) of all the polygons."""
    lon_min, lat_min, lon_max, lat_max = shapely.total_bounds(polygons)
    return float(lon_min), float(lat_min), float(lon_max), float(lat_max)


def polygon_mask(polygons: np.ndarray, lons, lats) -> np.ndarray:
    """Whether each point (lons, lats, arrays of the same shape) is inside at
    least one of the polygons or on its boundary.

    The longitudes of the points are first wrapped into the 360° window
    starting at the west bound of the polygons, so that a dataset in [0, 360]
    can be selected with a polygon in [-180, 180] (and conversely), and so that
    a polygon written with continuous longitudes across the antimeridian
    (e.g. from 170 to 190) selects the points on both sides of it.
    """
    lons = np.asarray(lons, dtype=float)
    lats = np.asarray(lats, dtype=float)
    lon_min = polygon_bbox(polygons)[0]
    wrapped_lons = lon_min + np.mod(lons - lon_min, 360.0)
    if len(polygons) == 1:
        shapely.prepare(polygons[0])
        mask = shapely.intersects_xy(polygons[0], wrapped_lons, lats)
    else:
        mask = _any_polygon_mask(polygons, wrapped_lons.ravel(), lats.ravel())
        mask = mask.reshape(lons.shape)
    return np.asarray(mask, dtype=bool) & np.isfinite(lons) & np.isfinite(lats)


def _any_polygon_mask(polygons, lons, lats) -> np.ndarray:
    """Whether each point (1D lons, lats) is inside at least one of many
    polygons: each polygon is only tested on the points of its bounding box,
    found among the points sorted by latitude."""
    order = np.argsort(lats, kind="stable")  # NaN last: never in a band
    lons, lats = lons[order], lats[order]
    inside = np.zeros(lats.shape, dtype=bool)
    bounds = shapely.bounds(polygons)
    starts = np.searchsorted(lats, bounds[:, 1], side="left")
    ends = np.searchsorted(lats, bounds[:, 3], side="right")
    for polygon, (west, _, east, _), start, end in zip(
        polygons, bounds, starts, ends, strict=True
    ):
        band = lons[start:end]
        candidates = start + np.flatnonzero((band >= west) & (band <= east))
        if candidates.size:
            shapely.prepare(polygon)
            inside[candidates] |= shapely.intersects_xy(
                polygon, lons[candidates], lats[candidates]
            )
    mask = np.empty_like(inside)
    mask[order] = inside
    return mask
