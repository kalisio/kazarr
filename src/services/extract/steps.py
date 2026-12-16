"""Steps of an extraction (see pipeline.py for their order).

Each step completes the context; its docstring says what it reads and writes
when it is not obvious from its name."""

import dask.array as dask_array
import numpy as np

from src import exceptions
from src.processing import bbox, capabilities, interpolation, output, polygon, reduction
from src.processing.contexts import BBoxContext, TimeRange
from src.services.extract.context import ExtractContext, Selection
from src.services.extract.grids import grid_access
from src.services.pipeline import step
from src.utils import serialization
from src.utils.data import (
    dget,
    dgets,
    get_bounded_time,
    get_level_var,
    get_required_dims_and_coords,
    get_times_in_range,
    is_time_out_of_bounds_data,
    sel,
)
from src.utils.file import load_dataset as load_dataset_from_store
from src.utils.requests import get_from_query

FIXED_DIMENSIONS_KEY = "dimensions.fixed"
FIXED_VARIABLES_KEY = "variables.fixed"
LAT_VARIABLE_KEY = "variables.lat"
LON_VARIABLE_KEY = "variables.lon"


# --------------------------------------------------------------------------
# Request and dataset
# --------------------------------------------------------------------------


@step("Validate request")
def validate_request(ctx: ExtractContext):
    """Check the options against each other, and resolve the selection."""
    config, format = ctx.config, ctx.params.format
    spatial_reduce = config.spatial_reduce
    if spatial_reduce is not None:
        if spatial_reduce == "delta":
            raise exceptions.InvalidSpatialReduce(
                spatial_reduce,
                "'delta' is only available for time_reduce. Use 'sum', 'mean', 'min' or 'max'.",
            )
        if format == "mesh":
            raise exceptions.InvalidSpatialReduce(
                spatial_reduce, "not available with format='mesh'."
            )
        # Every selected point is reduced: no decimation
        config.resolution_limit = None
    # Same output for every type of grid: the points inside the selection.
    # A mesh needs the whole grid.
    inside_only = config.inside_only if config.inside_only is not None else format != "mesh"
    if inside_only and format == "mesh":
        raise exceptions.BadSelection(
            "'inside_only' is not available with format='mesh': a mesh needs the whole grid."
        )

    bounding_box = BBoxContext.from_tuple(config.bbox)
    # Polygon selection: its bounds act as the longitude / latitude bounding
    # box (so that only that part of the grid is read), the points outside
    # the polygon itself are masked once the coordinates are cropped.
    selection_polygon = None
    if config.polygon is not None:
        selection_polygon = polygon.parse_polygon(config.polygon)
        bounding_box = BBoxContext.from_tuple(
            (
                *polygon.polygon_bbox(selection_polygon),
                bounding_box.level_min,
                bounding_box.level_max,
            )
        )
    ctx.selection = Selection(bounding_box, selection_polygon, inside_only)


@step("Load dataset and config")
def load_dataset(ctx: ExtractContext):
    """Load the dataset, check the variables, resolve the coordinate variables
    and the requested time."""
    params, config, bounding_box = ctx.params, ctx.config, ctx.selection.bounding_box
    variable = params.variable
    ctx.dataset, ctx.dataset_config = load_dataset_from_store(params.dataset_id)
    dataset, dataset_config = ctx.dataset, ctx.dataset_config
    query, names = ctx.query, ctx.vars

    query.fixed_coords, query.fixed_dims = dgets(
        dataset_config, [FIXED_VARIABLES_KEY, FIXED_DIMENSIONS_KEY], {}
    )
    query.interp_vars = config.interpolation.vars.items

    not_found = [var for var in params.variables if var not in dataset]
    if not_found:
        raise exceptions.VariableNotFound(not_found)

    names.lon, names.lat = dgets(dataset_config, [LON_VARIABLE_KEY, LAT_VARIABLE_KEY])
    names.level = get_level_var(dataset, dataset_config, variable)
    for other_var in params.variables[1:]:
        # Same grid required: the coordinates and the selection are shared
        if dataset[other_var].dims != dataset[variable].dims or (
            get_level_var(dataset, dataset_config, other_var) != names.level
        ):
            raise exceptions.IncompatibleVariables(variable, other_var)
    missing_vars = []
    if bounding_box.has_bb_lon and names.lon is None:
        raise exceptions.MissingConfigurationElement(LON_VARIABLE_KEY)
    if names.lon not in dataset:
        missing_vars.append(f"lon ({names.lon})")
    if bounding_box.has_bb_lat and names.lat is None:
        raise exceptions.MissingConfigurationElement(LAT_VARIABLE_KEY)
    if names.lat not in dataset:
        missing_vars.append(f"lat ({names.lat})")

    names.time = dget(dataset_config, "variables.time")
    if config.time_reduce is not None:
        # Time interpolation is disabled with a time reduction: the reduction
        # is computed on the dataset time steps of the range only.
        config.interpolation.vars.time = False
        query.interp_vars = [v for v in query.interp_vars if v != names.time]
    missing_vars += _resolve_time_range(ctx)

    if len(missing_vars) > 0:
        raise exceptions.BadConfigurationVariable(missing_vars)

    # Normalize longitudes if the dataset is in [0, 360] and the bbox uses negative values
    ctx.dataset, _ = bbox.normalize_dataset_longitudes(
        ctx.dataset, names.lon, names.lat, bbox=bounding_box
    )


def _resolve_time_range(ctx: ExtractContext) -> list[str]:
    """Requested time range, bounded to the dataset. Returns the time variable
    when missing from the dataset."""
    dataset, time_var, query = ctx.dataset, ctx.vars.time, ctx.query
    time_range = get_from_query(time_var, ctx.params.time, ctx.params.request)
    time_range = ctx.time.time_range = TimeRange.from_string(time_range)
    if not time_range.has_time() or time_var is None:
        return []
    if time_var not in dataset:
        return [f"time ({time_var})"]
    time_info = is_time_out_of_bounds_data(dataset, time_var, time_range)
    if time_info["out_of_bounds"]:
        raise exceptions.TimeOutOfBounds(
            time_str=time_info["time"],
            min_time=time_info["min_time"],
            max_time=time_info["max_time"],
        )
    ctx.time.bounded = get_bounded_time(dataset, time_var, time_range)
    time_range_indexer = ctx.time.bounded.get_indexer()
    if time_range_indexer is not None:
        query.fixed_coords[time_var] = time_range_indexer
        if ctx.config.interpolation.vars.time and time_var not in query.interp_vars:
            query.interp_vars.append(time_var)
        # Remove "time" from request parameters to avoid confusion in later steps (case where time is a variable in the dataset)
        ctx.params.request.query_params._dict.pop("time", None)
    return []


@step("Resolve time steps")
def resolve_time_steps(ctx: ExtractContext):
    """Time steps of the range (several: a time dimension in the output), and
    those of the time reduction."""
    dataset, time_var, time = ctx.dataset, ctx.vars.time, ctx.time
    # Detect multi-timestep mode: when time is not specified but time_var is defined,
    # we will return data for all timesteps.
    time.values = get_times_in_range(dataset, time_var, time.time_range)
    time.is_multi_time = len(time.values) > 1

    time_reduce = ctx.config.time_reduce
    if time_reduce is not None:
        time.reduce_times = reduction.prepare_time_reduce(
            dataset,
            time_var,
            time.bounded,
            time_reduce,
            time_values=time.values,
        )
        if time_reduce == "delta":
            # Only the two bounds are needed: select them explicitly instead of
            # loading every time step of the range.
            ctx.query.fixed_coords[time_var] = np.array(
                time.reduce_times, dtype=dataset[time_var].dtype
            )


@step("Classify grid")
def classify_grid(ctx: ExtractContext):
    """Levels of the grid, requested level, spatial interpolation method."""
    dataset, config, grid, query = ctx.dataset, ctx.config, ctx.grid, ctx.query
    lon_var, lat_var, level_var = ctx.vars.lon, ctx.vars.lat, ctx.vars.level
    selection = ctx.selection

    # Irregular grids store levels as a 3D variable (DimK, DimJ, DimI), which
    # cannot be used as an Xarray coordinate for interpolation. Detect this case
    # upfront so we can route to the custom vertical interpolation path.
    grid.has_levels = level_var is not None and level_var in dataset
    grid.has_irregular_level = grid.has_levels and dataset[level_var].ndim > 1
    grid.has_regular_level = grid.has_levels and dataset[level_var].ndim == 1
    grid.is_3d = config.is_3d
    # For irregular grids the level variable is 3D and cannot be set as a
    # fixed coordinate — the custom vertical interpolation step handles it later.
    query_level = get_from_query(level_var, ctx.params.level, ctx.params.request)
    query.level = float(query_level) if query_level is not None else None
    if query.level is not None and level_var is not None and grid.has_regular_level:
        query.fixed_coords[level_var] = query.level
        grid.is_3d = False
        query.spatial_interp_vars = (
            [level_var] if level_var not in query.interp_vars else []
        )

    grid_info = capabilities.classify_grid(
        dataset[lon_var],
        dataset[lat_var],
        dataset[level_var] if grid.has_levels else None,
        ctx.dataset_config,
    )
    grid.spatial_method = capabilities.resolve_spatial_method(
        grid_info,
        capabilities.EXTRACT,
        config.interpolation.spatial.method,
        config.interpolation.spatial.explicit_method,
        volume=grid.is_3d and query.level is None,
    )
    grid.spatial_params = config.interpolation.spatial.params or {}
    grid.index_padding = grid.spatial_params.pop("index_padding", 2)
    grid.spatial_padding = grid.spatial_params.pop("padding", 1.0)

    needs_padding = (
        selection.bounding_box.has_bb
        and config.spatial_reduce is None
        and (
            selection.polygon is None
            or ctx.params.format == "mesh"
            or config.mesh.tile_shape is not None
        )
    )
    if not needs_padding:
        # The padding only gives the mesh interpolation data around the selection:
        # without a bounding box, or when the points outside are masked anyway
        # (polygon, spatial reduction), reading them would be wasted.
        grid.index_padding, grid.spatial_padding = 0, 0.0

    # Also treat as 3D when a specific level is requested on an irregular grid:
    # we need to load all levels so the custom interpolation can do its work.
    grid.is_3d_grid = grid.is_3d or grid.has_irregular_level

    query.interp_methods = {}
    for var in query.spatial_interp_vars or []:
        query.interp_methods[var] = grid.spatial_method
    for var in query.interp_vars:
        query.interp_methods[var] = config.interpolation.vars.method
    query.interp_params = config.interpolation.vars.params or {}


@step("Select coordinates")
def select_coordinates(ctx: ExtractContext):
    """Fixed coordinates of the request, coordinates of the grid, and type of
    grid (point list, regular grid...)."""
    dataset, grid, query, data = ctx.dataset, ctx.grid, ctx.query, ctx.data
    lon_var, lat_var, level_var, time_var = (
        ctx.vars.lon,
        ctx.vars.lat,
        ctx.vars.level,
        ctx.vars.time,
    )
    is_multi_time = ctx.time.is_multi_time

    if grid.is_3d_grid:
        # In 3D mode, the vertical dimension is not required to be fixed — we want all levels
        optional_coords = [lon_var, lat_var, level_var]
        coords_keep_dims = [lon_var, lat_var, level_var]
    else:
        # In 2D mode, level_var is NOT optional: the user must provide a vertical coordinate
        optional_coords = [lon_var, lat_var]
        coords_keep_dims = [lon_var, lat_var]

    if is_multi_time and time_var is not None and time_var not in optional_coords:
        optional_coords.append(time_var)

    query.fixed_coords, query.fixed_dims = get_required_dims_and_coords(
        dataset,
        ctx.params.variable,
        query.fixed_coords,
        query.fixed_dims,
        ctx.params.request,
        interp_vars=query.interp_vars,
        optional_coords=optional_coords,
        coords_keep_dims=coords_keep_dims,
        as_dims=ctx.config.as_dims or [],
    )

    lons = sel(dataset, lon_var, query.fixed_coords, query.fixed_dims)
    lats = sel(dataset, lat_var, query.fixed_coords, query.fixed_dims)
    data.levels_in = (
        sel(dataset, level_var, query.fixed_coords, query.fixed_dims)
        if grid.has_levels
        else None
    )

    if not grid.is_3d_grid and (
        (is_multi_time and lons.ndim > 3 and lons.shape[-3] != 1)
        or (not is_multi_time and lons.ndim > 2 and lons.shape[-3] != 1)
    ):
        raise exceptions.TooManyDimensions(lons.ndim)

    grid.is_regular_grid = lons.ndim == 1 and lats.ndim == 1 and lons.dims != lats.dims
    grid.is_point_list = (
        lons.ndim == 1 and lats.ndim == 1 and lons.dims == lats.dims
    ) or (lons.ndim == 0 and lats.ndim == 0)
    grid.access = grid_access(ctx)

    data.lons_in = np.atleast_1d(lons.values)
    data.lats_in = np.atleast_1d(lats.values)


# --------------------------------------------------------------------------
# Window of the grid and values
# --------------------------------------------------------------------------


@step("Select levels", when=lambda ctx: ctx.grid.is_3d_grid and ctx.grid.has_regular_level)
def select_levels(ctx: ExtractContext):
    """Levels of a volume (1D level coordinate), inside the level bounds."""
    window, bounding_box = ctx.window, ctx.selection.bounding_box
    levels_1d = ctx.data.levels_in.values
    if bounding_box.has_bb_level:
        window.level_min, window.level_max, levels_1d = (
            bbox.apply_level_bounding_box_regular_grid(levels_1d, bounding_box)
        )
    else:
        window.level_min, window.level_max = 0, len(levels_1d) - 1
        levels_1d = levels_1d[window.levels]
    ctx.data.levels_1d = levels_1d


@step(lambda ctx: ctx.grid.access.crop_label(ctx))
def crop_to_selection(ctx: ExtractContext):
    """Window of the grid inside the bounding box, decimated to the resolution limit."""
    ctx.grid.access.crop(ctx)

    window, indices = ctx.window, ctx.window.indices
    resolution_limit = ctx.config.resolution_limit
    is_point_list = ctx.grid.is_point_list
    window.step_row, window.step_col = bbox.apply_resolution_limit(
        indices.height_raw,
        indices.width_raw,
        resolution_limit,
        is_point_list,
        indices.n_points if is_point_list else 0,
    )
    if (
        is_point_list
        and resolution_limit is not None
        and indices.n_points > resolution_limit
    ):
        indices.point_indices = indices.point_indices[:: window.step_row]


@step(label=None)
def load_values(ctx: ExtractContext):
    """Values of each variable in the window (lazy for a spatial reduction),
    reduced along time."""
    dataset, query, data = ctx.dataset, ctx.query, ctx.data
    time_reduce = ctx.config.time_reduce
    squeezed = False
    data.values = []
    for var in ctx.params.variables:
        ctx.log.step_start(f"Load variable values ({var})")
        vals_da = sel(
            dataset,
            var,
            query.fixed_coords,
            query.fixed_dims,
            interp_vars=query.interp_vars + (query.spatial_interp_vars or []),
            interp_methods=query.interp_methods,
            interp_config=query.interp_params,
        )
        if time_reduce is not None:
            ctx.log.step_start(f"Reduce time dimension ({time_reduce}) of {var}")
            vals_da = reduction.reduce_time(vals_da, dataset, ctx.vars.time, time_reduce)
        vals, squeezed = ctx.grid.access.read(ctx, vals_da)
        data.values.append(vals.astype(float))

    if time_reduce is not None:
        # The extraction is now based on a regular single-time.
        ctx.time.is_multi_time = False
    if squeezed:
        # A size-1 level axis was squeezed out of the values: same for the coordinates
        for name in ("lons_in", "lats_in", "lons_bbox", "lats_bbox", "levels_in"):
            coords = getattr(data, name)
            if coords is not None:
                setattr(data, name, coords.squeeze(axis=-3))


@step("Crop latitude and longitude")
def crop_coordinates(ctx: ExtractContext):
    ctx.grid.access.coords(ctx)


def _has_irregular_level_bounds(ctx: ExtractContext) -> bool:
    grid = ctx.grid
    return (
        grid.is_3d_grid
        and not grid.is_regular_grid
        and ctx.selection.bounding_box.has_bb_level
        and ctx.data.levels is not None
        and grid.has_irregular_level
    )


@step("Mask points outside the selection")
def mask_selection(ctx: ExtractContext):
    """Mask of the points inside the selection (polygon, or bounding box);
    the values outside are null (except for a mesh, or a lazy reduction:
    masked when reducing)."""
    data, selection = ctx.data, ctx.selection
    bounding_box = selection.bounding_box
    lons, lats = data.lons, data.lats

    if bounding_box.has_bb:  # Only lat/lon
        mask = np.ones(lons.shape, dtype=bool)
        if selection.polygon is not None:
            # The polygon is within its bounding box, and its mask handles the
            # longitude conventions and the antimeridian (see polygon_mask)
            mask &= polygon.polygon_mask(selection.polygon, lons, lats)
        elif bounding_box.has_bb_lon:
            lon_min = bounding_box.lon_min if bounding_box.lon_min is not None else -np.inf
            lon_max = bounding_box.lon_max if bounding_box.lon_max is not None else np.inf
            mask &= (lons >= lon_min) & (lons <= lon_max)
        if bounding_box.has_bb_lat and selection.polygon is None:
            lat_min = bounding_box.lat_min if bounding_box.lat_min is not None else -np.inf
            lat_max = bounding_box.lat_max if bounding_box.lat_max is not None else np.inf
            mask &= (lats >= lat_min) & (lats <= lat_max)
        # Apply level bounding box if provided
        if _has_irregular_level_bounds(ctx):
            mask &= bbox.apply_level_bounding_box_irregular_grid(
                data.levels, bounding_box
            )
        apply = ctx.params.format != "mesh" and not ctx.lazy_reduce
    elif _has_irregular_level_bounds(ctx):
        # No spatial bbox but a Z bbox is present
        mask = bbox.apply_level_bounding_box_irregular_grid(data.levels, bounding_box)
        apply = not ctx.lazy_reduce
    else:
        mask, apply = None, False

    if apply:
        for vals in data.values:
            if ctx.time.is_multi_time:
                vals[:, ~mask] = np.nan
            else:
                vals[~mask] = np.nan
    data.mask = mask


def _irregular_level_method(ctx: ExtractContext) -> str:
    method = ctx.grid.spatial_method
    return "linear" if method is not None and method != "nearest" else "nearest"


@step(
    lambda ctx: f"Irregular 3D grid: vertical level {_irregular_level_method(ctx)} selection",
    when=lambda ctx: ctx.grid.has_irregular_level and ctx.query.level is not None,
)
def interpolate_irregular_level(ctx: ExtractContext):
    """Level of the request on a grid whose levels are a 3D variable: Xarray
    cannot interpolate along it."""
    data = ctx.data
    method = _irregular_level_method(ctx)
    data.values = [
        interpolation.interpolate_level_irregular_grid(
            vals, data.levels, ctx.query.level, method=method
        )
        for vals in data.values
    ]
    data.lons = data.lons[0]
    data.lats = data.lats[0]
    data.levels = None
    # A point is kept when at least one of the variables has a value
    data.mask = interpolation.any_finite(data.values)
    if ctx.selection.polygon is not None:
        data.mask &= polygon.polygon_mask(ctx.selection.polygon, data.lons, data.lats)
    ctx.grid.is_3d_grid = False


@step("Prepare global properties")
def prepare_global_props(ctx: ExtractContext):
    time = ctx.time
    props = {"resolution_factor": {"row": ctx.window.step_row, "col": ctx.window.step_col}}
    if time.is_multi_time:
        props["times"] = time.values
    time_reduce = ctx.config.time_reduce
    if time_reduce is not None:
        props["time_reduce"] = {
            "method": time_reduce,
            "start": str(time.reduce_times[0]),
            "end": str(time.reduce_times[-1]),
            "count": len(time.reduce_times),
        }
    ctx.global_props = props


# --------------------------------------------------------------------------
# Spatial reduction
# --------------------------------------------------------------------------


@step(lambda ctx: f"Reduce spatial dimensions ({ctx.config.spatial_reduce})")
def reduce_space(ctx: ExtractContext):
    """Reduced on the native values (before any cell to point conversion), the
    points outside the selection being null at this stage."""
    data, method, variables = ctx.data, ctx.config.spatial_reduce, ctx.params.variables
    mask = data.mask
    reduced_list, counts_list = [], []
    for vals in data.values:
        if mask is not None and not np.all(mask):
            # E.g. the level bounds without a spatial bounding box
            xp = dask_array if isinstance(vals, dask_array.Array) else np
            vals = xp.where(mask, vals, np.nan)
        reduced, counts = reduction.reduce_space(vals, method, ctx.time.is_multi_time)
        reduced_list.append(reduced)
        counts_list.append(counts)
    if not any(np.any(counts) for counts in counts_list):
        raise exceptions.NoDataInSelection()
    ctx.global_props["spatial_reduce"] = {
        "method": method,
        # Number of values reduced (per time step), per variable when
        # several variables are extracted
        "count": counts_list[0].tolist()
        if len(variables) == 1
        else {
            var: counts.tolist() for var, counts in zip(variables, counts_list, strict=True)
        },
    }
    ctx.out = output.prepare_spatial_reduce_output(
        variables,
        reduced_list,
        ctx.global_props,
        var_props={var: ctx.dataset[var].attrs for var in variables},
        format=ctx.params.format,
        geometry=selection_geometry(ctx),
    )


def selection_geometry(ctx: ExtractContext):
    """GeoJSON geometry of the selection of a spatially reduced extraction:
    the polygon, or the bounding box when its 4 bounds are given, or None (the
    whole grid)."""
    if ctx.config.polygon is not None:
        return ctx.config.polygon
    bounding_box = ctx.selection.bounding_box
    bounds = (
        bounding_box.lon_min,
        bounding_box.lat_min,
        bounding_box.lon_max,
        bounding_box.lat_max,
    )
    if any(b is None for b in bounds):
        return None
    lon_min, lat_min, lon_max, lat_max = (float(b) for b in bounds)
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [lon_min, lat_min],
                [lon_max, lat_min],
                [lon_max, lat_max],
                [lon_min, lat_max],
                [lon_min, lat_min],
            ]
        ],
    }


# --------------------------------------------------------------------------
# Grid output
# --------------------------------------------------------------------------


def _has_cell_data(ctx: ExtractContext) -> bool:
    data_mapping = ctx.config.mesh.data_mapping
    return data_mapping != "vertices" and (
        data_mapping == "cells" or dget(ctx.dataset_config, "mesh_data_on_cells", False)
    )


@step(
    "Cell to point data conversion",
    when=lambda ctx: _has_cell_data(ctx) and not ctx.grid.is_point_list,
)
def cell_to_point(ctx: ExtractContext):
    data = ctx.data
    (
        data.lons,
        data.lats,
        data.levels,
        data.values,
        data.lons_1d,
        data.lats_1d,
        data.levels_1d,
    ) = interpolation.cell_to_point_conversion(
        data.lons,
        data.lats,
        data.levels,
        data.values,
        dget(ctx.dataset_config, "mesh_type", "auto"),
        ctx.grid.is_regular_grid,
        is_3d=ctx.grid.is_3d,
    )


@step("Generate meshgrid", when=lambda ctx: ctx.config.mesh.tile_shape is not None)
def generate_meshgrid(ctx: ExtractContext):
    """Values interpolated on a regular grid of the requested tile shape."""
    data, grid = ctx.data, ctx.grid
    target_h, target_w = ctx.config.mesh.tile_shape
    if grid.is_3d_grid and grid.is_regular_grid and data.levels_1d is not None:
        target_d = data.levels_1d.shape[0]
    elif grid.is_3d_grid and not grid.is_regular_grid and data.levels is not None:
        target_d = data.levels.shape[0]
    else:
        target_d = 1
    data.lons, data.lats, data.levels, data.values, data.mask = (
        interpolation.generate_meshgrid_and_interpolate(
            data.lons,
            data.lats,
            data.levels,
            data.values,
            data.lons_1d,
            data.lats_1d,
            data.levels_1d,
            ctx.selection.bounding_box,
            target_w,
            target_h,
            target_d,
            grid.is_regular_grid,
            grid.is_point_list,
            grid.spatial_method,
            grid.spatial_params,
            is_3d=grid.is_3d,
        )
    )
    if ctx.selection.polygon is not None:
        # The mesh is interpolated on a new grid covering the bounding box
        data.mask = data.mask & np.broadcast_to(
            polygon.polygon_mask(ctx.selection.polygon, data.lons, data.lats),
            data.mask.shape,
        )


@step(
    "Broadcast levels",
    when=lambda ctx: not ctx.grid.is_regular_grid
    and ctx.grid.has_regular_level
    and ctx.data.levels is not None,
)
def broadcast_levels(ctx: ExtractContext):
    """Irregular grid with a regular vertical coordinate: the 2D longitudes /
    latitudes and the 1D levels are broadcast to 3D arrays, so they can be
    used together in the output."""
    data = ctx.data
    nk = len(data.levels)
    nj, ni = data.lons.shape
    data.lons = np.broadcast_to(data.lons[np.newaxis, :, :], (nk, nj, ni))
    data.lats = np.broadcast_to(data.lats[np.newaxis, :, :], (nk, nj, ni))
    data.levels = np.broadcast_to(data.levels[:, np.newaxis, np.newaxis], (nk, nj, ni))
    if data.mask is not None:
        data.mask = np.broadcast_to(data.mask[np.newaxis, :, :], (nk, nj, ni))


def lonlat_selection_mask(lons, lats, selection_polygon, bounding_box: BBoxContext):
    """Whether each point is inside the polygon, or else inside the longitude /
    latitude bounds of the bounding box (a missing bound does not restrict)."""
    if selection_polygon is not None:
        return polygon.polygon_mask(selection_polygon, lons, lats)
    mask = np.ones(np.shape(lons), dtype=bool)
    for coords, low, high in (
        (lons, bounding_box.lon_min, bounding_box.lon_max),
        (lats, bounding_box.lat_min, bounding_box.lat_max),
    ):
        if low is not None:
            mask &= coords >= low
        if high is not None:
            mask &= coords <= high
    return mask


@step(
    "Squeeze irregular grid",
    when=lambda ctx: not ctx.grid.is_regular_grid and ctx.data.mask is not None,
)
def squeeze_irregular_grid(ctx: ExtractContext):
    """As the values can have been squeezed to 2D if "level" was only a single
    level, we need to do the same with the coordinates and the mask."""
    data = ctx.data
    data.lons = data.lons.squeeze()
    data.lats = data.lats.squeeze()
    data.values = [vals.squeeze() for vals in data.values]
    data.levels = data.levels.squeeze() if data.levels is not None else None
    data.mask = data.mask.squeeze()


@step(
    "Keep points inside the selection",
    when=lambda ctx: ctx.params.format != "mesh",
)
def keep_inside_selection(ctx: ExtractContext):
    """Only the points inside the selection: irregular grids, to avoid
    returning huge arrays with mostly NaNs when a tight bbox is applied on a
    sparse grid (e.g. Z-bounding box on an irregular grid with few vertical
    levels), and regular grids with inside_only (a list of points instead of a
    grid). The mesh output uses the whole grid and the mask instead."""
    data, grid, selection = ctx.data, ctx.grid, ctx.selection
    if (
        selection.inside_only
        and grid.is_regular_grid
        and data.mask is not None
        and data.mask.shape != data.lons.shape
    ):
        # The grid changed after masking (data on cells converted to points):
        # select its new points with the longitude / latitude selection
        data.mask = lonlat_selection_mask(
            data.lons, data.lats, selection.polygon, selection.bounding_box
        )

    if (not grid.is_regular_grid or selection.inside_only) and data.mask is not None:
        mask = data.mask
        data.lons = data.lons[mask]
        data.lats = data.lats[mask]
        data.levels = data.levels[mask] if data.levels is not None else None
        data.values = [
            vals[:, mask] if ctx.time.is_multi_time and vals.ndim > 1 else vals[mask]
            for vals in data.values
        ]

    if data.levels is None and ctx.query.level is not None:
        data.levels = ctx.query.level


_FORMAT_LABELS = {"mesh": "mesh", "raw": "raw", "geojson": "GeoJSON"}


@step(lambda ctx: f"Prepare output ({_FORMAT_LABELS.get(ctx.params.format, ctx.params.format)})")
def prepare_output(ctx: ExtractContext):
    data, format, variables = ctx.data, ctx.params.format, ctx.params.variables
    var_props = {var: ctx.dataset[var].attrs for var in variables}
    if format == "mesh":
        ctx.out = output.prepare_mesh_output(
            data.lons,
            data.lats,
            data.levels,
            data.values,
            variables,
            data.mask,
            ctx.window.step_row,
            ctx.window.step_col,
        )
    elif format == "raw":
        ctx.out = output.prepare_raw_output(
            variables,
            data.values,
            data.lons,
            data.lats,
            levels=data.levels,
            global_props=ctx.global_props,
            var_props=var_props,
            has_time_dimension=ctx.time.is_multi_time,
            as_numpy=True,
        )
    elif format == "geojson":
        ctx.out = output.prepare_geojson_output(
            variables,
            data.values,
            data.lons,
            data.lats,
            levels=data.levels,
            collection_props=ctx.global_props,
            var_props=var_props,
            has_time_dimension=ctx.time.is_multi_time,
        )
    else:
        raise exceptions.BadConfigurationVariable(f"Unsupported format: {format}")


@step("Serialize output")
def serialize(ctx: ExtractContext):
    # Serialized here (in the worker thread) with orjson, which handles numpy
    # arrays natively, rather than by FastAPI in the event loop
    ctx.content = serialization.dumps(ctx.out)
