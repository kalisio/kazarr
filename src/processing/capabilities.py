"""Spatial interpolation methods available on a dataset, per operation.

This is the single source of truth for the methods a dataset supports: the
dataset metadata lists them, and the probe and extract endpoints reject any
other method. A method is only listed where it is really used: nothing falls
back silently to another method.

The methods depend on:
- the type of horizontal grid (see `classify_grid`);
- whether it is a polar grid usable by `polar_bilinear`;
- the type of levels: none, regular (1D level coordinate) or irregular (levels
  defined on the grid nodes);
- the request: a probe at a level, or an extraction of a whole volume.

The vertical interpolation (between levels) is linear for every method but
nearest (and cubic for extractions on regular levels).
"""

from dataclasses import dataclass

import xarray as xr

from src import exceptions
from src.processing.polar import POLAR_BILINEAR_METHOD, POLAR_GRID_KEY

NEAREST_METHOD = "nearest"
LINEAR_METHOD = "linear"
BARYCENTRIC_METHOD = "barycentric"
CUBIC_METHOD = "cubic"
IDW_METHOD = "idw"
RBF_METHOD = "rbf"

PROBE = "probe"
EXTRACT = "extract"

# Grid types
REGULAR_GRID = "regular"  # 1D lon and lat coordinates on 2 different dims
STRUCTURED_GRID = "structured"  # 2D+ lon/lat arrays sharing their dims
POINT_LIST = "point_list"  # 1D lon and lat arrays sharing their dim
UNSTRUCTURED_GRID = "unstructured"  # Any other layout

# Level types
NO_LEVELS = "none"
REGULAR_LEVELS = "regular"
IRREGULAR_LEVELS = "irregular"


@dataclass(frozen=True)
class GridInfo:
    type: str
    # Polar grid with the metadata needed by `polar_bilinear`
    polar: bool = False
    levels: str = NO_LEVELS
    # Cubic interpolation needs at least 4 points along every 1D axis it uses
    # (lon / lat of regular grids, regular levels)
    cubic: bool = True

    def to_dict(self) -> dict:
        return {"type": self.type, "polar": self.polar, "levels": self.levels}


def classify_grid(
    lons: xr.DataArray,
    lats: xr.DataArray,
    levels: xr.DataArray | None = None,
    dataset_config: dict | None = None,
) -> GridInfo:
    """Describe the grid of a dataset from its coordinates (no data is read)."""
    same_dims = lons.dims == lats.dims
    if lons.ndim == 1 and lats.ndim == 1 and not same_dims:
        grid_type = REGULAR_GRID
    elif lons.ndim <= 1 and lats.ndim <= 1 and same_dims:
        grid_type = POINT_LIST
    elif lons.ndim >= 2 and same_dims:
        grid_type = STRUCTURED_GRID
    else:
        grid_type = UNSTRUCTURED_GRID

    if levels is None:
        level_type = NO_LEVELS
    elif levels.ndim > 1:
        level_type = IRREGULAR_LEVELS
    else:
        level_type = REGULAR_LEVELS

    axes = [lons, lats] if grid_type == REGULAR_GRID else []
    if level_type == REGULAR_LEVELS:
        axes.append(levels)
    cubic = all(axis.size >= 4 for axis in axes)

    polar = False
    polar_grid = (dataset_config or {}).get(POLAR_GRID_KEY)
    if grid_type == STRUCTURED_GRID and polar_grid:
        # Several horizontal grids (e.g. several elevations) are not supported
        polar = all(size == 1 for size in polar_grid.get("leading_dims", {}).values())
    return GridInfo(type=grid_type, polar=polar, levels=level_type, cubic=cubic)


def spatial_methods(
    grid: GridInfo, operation: str, at_level: bool = False, volume: bool = False
) -> list[str]:
    """Spatial interpolation methods available for an operation on a grid.

    `at_level`: probes at a given level. `volume`: extraction of all the levels
    (3D extraction without a level).
    """
    irregular_levels = grid.levels == IRREGULAR_LEVELS
    if operation == PROBE:
        if grid.type == REGULAR_GRID:
            return [NEAREST_METHOD, LINEAR_METHOD, BARYCENTRIC_METHOD]
        if grid.type == STRUCTURED_GRID and not (at_level and irregular_levels):
            # Cells are only defined in the horizontal grid: levels defined on
            # the grid nodes can only be interpolated with IDW.
            methods = [NEAREST_METHOD, LINEAR_METHOD, BARYCENTRIC_METHOD, IDW_METHOD]
            if grid.polar:
                methods.append(POLAR_BILINEAR_METHOD)
            return methods
        return [NEAREST_METHOD, IDW_METHOD]
    if operation == EXTRACT:
        if grid.type == REGULAR_GRID:
            methods = [NEAREST_METHOD, LINEAR_METHOD, CUBIC_METHOD]
        else:
            methods = [
                NEAREST_METHOD,
                LINEAR_METHOD,
                CUBIC_METHOD,
                IDW_METHOD,
                RBF_METHOD,
            ]
        # Scattered 3D interpolation has no cubic method
        if not grid.cubic or (volume and irregular_levels):
            methods.remove(CUBIC_METHOD)
        return methods
    raise ValueError(f"Unknown operation: {operation}")


def default_interpolation_method(methods: list[str]) -> str:
    """Method used with `interp_spatial=true` and no explicit method."""
    return LINEAR_METHOD if LINEAR_METHOD in methods else IDW_METHOD


def resolve_spatial_method(
    grid: GridInfo,
    operation: str,
    method: str,
    explicit: bool,
    at_level: bool = False,
    volume: bool = False,
) -> str:
    """Return the spatial method to use, or raise BadSelection if unavailable.

    `explicit` is False when the method was not given but derived from
    `interp_spatial=true`: the default interpolation method of the grid is
    then used.
    """
    methods = spatial_methods(grid, operation, at_level=at_level, volume=volume)
    if not explicit and method == LINEAR_METHOD:
        return default_interpolation_method(methods)
    if method in methods:
        return method
    context = f"{grid.type} grid"
    if grid.levels != NO_LEVELS:
        context += f", {grid.levels} levels"
    if at_level:
        context += ", probe at a level"
    if volume:
        context += ", volume extraction"
    message = (
        f"Spatial interpolation '{method}' is not available for the {operation} of "
        f"this dataset ({context}). Available methods: {', '.join(methods)}."
    )
    if (
        method == POLAR_BILINEAR_METHOD
        and grid.type == STRUCTURED_GRID
        and not grid.polar
    ):
        message += (
            " 'polar_bilinear' needs polar grid metadata with a single horizontal "
            "grid: either this is not a polar grid, or it was converted before polar "
            "grid detection was added to the conversion tool and must be converted again."
        )
    raise exceptions.BadSelection(message)


def interpolation_capabilities(grid: GridInfo) -> dict:
    """Spatial interpolation methods of a dataset, for its metadata."""

    def entry(operation, **context):
        methods = spatial_methods(grid, operation, **context)
        return {
            "methods": methods,
            "default": NEAREST_METHOD,
            "interp_spatial_default": default_interpolation_method(methods),
        }

    spatial = {PROBE: entry(PROBE)}
    if grid.levels != NO_LEVELS:
        spatial["probe_at_level"] = entry(PROBE, at_level=True)
    spatial[EXTRACT] = entry(EXTRACT)
    if grid.levels != NO_LEVELS:
        spatial["extract_volume"] = entry(EXTRACT, volume=True)
    return spatial
