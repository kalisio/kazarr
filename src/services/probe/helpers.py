"""Helpers of the probe steps: time samples, grid extent and neighbors."""

import numpy as np

from src import exceptions
from src.processing.contexts import MultiTimeRange
from src.services.common import time_out_of_bounds_error
from src.utils.data import get_times_in_range

# Strict mode (`interp_spatial=false`) on point lists: default tolerance, in
# degrees, between a probe and a point of the list for them to match (~1 m).
# Large enough for coordinates stored as float32 (resolution ~1.5e-5 deg near
# 180 deg of longitude), small enough to never match a neighbouring point.
DEFAULT_STRICT_MATCH_TOLERANCE = 1e-5


def is_uniform_time_grid(flat_times: list, group_sizes: list[int]) -> bool:
    """True when every point was asked for the exact same list of times (same
    values, same order). In that case, a batch of per-point/time samples is
    really a regular (time, point) grid rather than independent per-point
    series, and can be reshaped back into that grid for the response.
    """
    if not group_sizes or len(set(group_sizes)) != 1:
        return False
    size = group_sizes[0]
    if size == 0:
        return False
    reference = flat_times[:size]
    offset = 0
    for group_size in group_sizes:
        if flat_times[offset : offset + group_size] != reference:
            return False
        offset += group_size
    return True


def expand_time_range_strings(dataset, time_var, times):
    """Expand any 'start/end' range string in `times` into the concrete
    dataset timestamps it covers, de-duplicating and sorting the whole list
    exactly as a single combined time-range query would (matching the
    historical, pre-flatten behaviour of `get_times_in_range`). A list with
    no range string is returned unchanged, so this is a no-op for the common
    case of exact timestamps (trajectories and per-point `times` already
    forbid ranges at the schema level).
    """
    if not times or not any(isinstance(t, str) and "/" in t for t in times):
        return times
    if time_var is None or time_var not in dataset:
        return times
    expanded = get_times_in_range(dataset, time_var, MultiTimeRange.from_strings(times))
    return expanded if expanded else times


def idw_weights(dists: np.ndarray, power: float) -> np.ndarray:
    """Inverse-distance-weighting weights for one point's neighbors, from
    their already-computed distances. An exact (zero-distance) match gets
    weight 1.0 instead of dividing by zero. Shared by both IDW
    neighbor-selection strategies ("radius" and "k") of the probes, since
    weighting only depends on the resulting distances, not on how the
    neighbors were found.
    """
    dists = np.asarray(dists)
    zero_dist = dists < 1e-12
    if np.any(zero_dist):
        weights = np.zeros(len(dists))
        weights[np.argmax(zero_dist)] = 1.0
    else:
        weights = (1.0 / (dists**power)) / np.sum(1.0 / (dists**power))
    return weights


def within_regular_grid_axis_extent(
    coord_values: np.ndarray,
    targets: np.ndarray,
    data_on_cells: bool = False,
    period: float | None = None,
) -> np.ndarray:
    """Tell, for each target, whether it lies within the extent of one 1D
    coordinate axis of a regular grid.

    With data on vertices, the extent goes from the first to the last node.
    With data on cells, each value covers its whole cell, so the extent goes
    half a cell beyond the first and last nodes.
    `period` (e.g. 360 for longitudes): an axis wrapping around a full period
    has no edge, so every target is inside. Targets are expected to already use the
    same convention as the axis (e.g. [0, 360] vs [-180, 180] longitudes).
    """
    targets = np.asarray(targets, dtype=float)
    coords = np.asarray(coord_values, dtype=float).ravel()
    coords = np.sort(coords[np.isfinite(coords)])
    if coords.size == 0:
        return np.zeros(targets.shape, dtype=bool)

    lo, hi = coords[0], coords[-1]
    if period is not None and coords.size > 1:
        # The axis wraps around (e.g. global longitudes 0..359 by 1 degree):
        # the last node is connected to the first one, so there is no edge.
        step = float(np.median(np.diff(coords)))
        if (hi - lo) + step >= period * (1 - 1e-9):
            return np.ones(targets.shape, dtype=bool)
    if data_on_cells and coords.size > 1:
        lo -= (coords[1] - coords[0]) / 2
        hi += (coords[-1] - coords[-2]) / 2

    # Tolerance for floating point round-trips on probes exactly on an edge
    tol = 1e-9 * max(1.0, abs(lo), abs(hi))
    return (targets >= lo - tol) & (targets <= hi + tol)


def grid_bounds(lon_values: np.ndarray, lat_values: np.ndarray) -> dict | None:
    """Bounding box of the grid nodes, reported with LOCATION_OUT_OF_BOUNDS."""
    lons = np.asarray(lon_values, dtype=float)
    lats = np.asarray(lat_values, dtype=float)
    if not np.isfinite(lons).any() or not np.isfinite(lats).any():
        return None
    return {
        "lon_min": float(np.nanmin(lons)),
        "lon_max": float(np.nanmax(lons)),
        "lat_min": float(np.nanmin(lats)),
        "lat_max": float(np.nanmax(lats)),
    }


def get_strict_match_tolerance(interp_spatial_params: dict) -> float:
    tolerance = interp_spatial_params.get("tolerance", DEFAULT_STRICT_MATCH_TOLERANCE)
    try:
        tolerance = float(tolerance)
    except (TypeError, ValueError):
        tolerance = None
    if tolerance is None or not np.isfinite(tolerance) or tolerance < 0:
        raise exceptions.BadSelection(
            "interp_spatial_params.tolerance must be a non-negative number (degrees)."
        )
    return tolerance


def matches_nearest_point(
    lon_values: np.ndarray,
    lat_values: np.ndarray,
    nearest_idx: np.ndarray,
    query_lons: list[float],
    query_lats: list[float],
    tolerance: float,
) -> np.ndarray:
    """Strict mode on point lists: tell, for each probe, whether its nearest
    point of the list (the one its value is taken from, `nearest_idx` being
    flat indices from the cKDTree) lies within `tolerance` degrees of it on
    both the longitude and the latitude axes. Longitudes are compared modulo
    360, so the [0, 360] and [-180, 180] conventions both match.
    """
    nearest_lons = np.ravel(lon_values)[nearest_idx].astype(float)
    nearest_lats = np.ravel(lat_values)[nearest_idx].astype(float)
    dlon = np.abs((nearest_lons - np.asarray(query_lons, dtype=float) + 180.0) % 360.0 - 180.0)
    dlat = np.abs(nearest_lats - np.asarray(query_lats, dtype=float))
    return (dlon <= tolerance) & (dlat <= tolerance)


def raise_if_single_probe_out_of_bounds(
    point,
    location_out_of_bounds: bool,
    time_info: dict | None,
    lon_values: np.ndarray,
    lat_values: np.ndarray,
    nearest_point: dict | None = None,
) -> None:
    """Raise the out-of-bounds error of a single probe, if it has one.

    `time_info`: result of `is_time_out_of_bounds_data` when every requested
    time is out of bounds, None otherwise.
    `nearest_point`: optional {"lon", "lat"} hint reported with the location
    errors (e.g. the closest point of a point list in strict mode).
    """
    if location_out_of_bounds:
        bounds = grid_bounds(lon_values, lat_values)
        if time_info is not None:
            raise exceptions.TimeAndLocationOutOfBounds(
                lon=point.lon,
                lat=point.lat,
                time_str=time_info["time"],
                min_time=time_info["min_time"],
                max_time=time_info["max_time"],
                grid_bounds=bounds,
                nearest_point=nearest_point,
            )
        raise exceptions.LocationOutOfBounds(
            lon=point.lon,
            lat=point.lat,
            grid_bounds=bounds,
            nearest_point=nearest_point,
        )
    if time_info is not None:
        raise time_out_of_bounds_error(time_info)
