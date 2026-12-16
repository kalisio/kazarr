"""Steps of a probe (see __init__.py for their order).

Each step completes the context; its docstring says what it reads and writes
when it is not obvious from its name."""

import numpy as np
import xarray as xr
from loguru import logger as log

from src import exceptions
from src.processing import capabilities, output
from src.processing.contexts import MultiTimeRange
from src.processing.polar import (
    POLAR_BILINEAR_METHOD,
    get_polar_grid,
    polar_bilinear_stencil,
)
from src.services.common import (
    LAT_VARIABLE_KEY,
    LON_VARIABLE_KEY,
    TIME_VARIABLE_KEY,
    check_variables_exist,
    missing_lonlat,
    time_out_of_bounds_error,
)
from src.services.pipeline import step
from src.services.probe.context import ProbeContext
from src.services.probe.helpers import (
    expand_time_range_strings,
    get_strict_match_tolerance,
    idw_weights,
    is_uniform_time_grid,
    matches_nearest_point,
    raise_if_single_probe_out_of_bounds,
    within_regular_grid_axis_extent,
)
from src.utils.data import (
    dget,
    dgets,
    get_bounded_time,
    get_dataset_level_vars,
    get_required_dims_and_coords,
    is_time_out_of_bounds_data,
    sel,
)
from src.utils.requests import get_from_query
from src.utils.spatial import (
    chord_to_deg_distance,
    deg_to_chord_distance,
    get_cached_ckdtree,
    get_cached_structured_grid_geometry,
    lonlat_to_sphere_points,
    lonlat_to_xyz,
)

# --------------------------------------------------------------------------
# Variables and times
# --------------------------------------------------------------------------


@step(label=None)
def resolve_variables(ctx: ProbeContext):
    """Coordinate variables, time samples (one per (point, time) pair) and
    level variable shared by the variables, checked against the dataset."""
    dataset, dataset_config, params = ctx.dataset, ctx.dataset_config, ctx.params
    query, names = ctx.query, ctx.vars
    query.interp_vars = ctx.config.interpolation.vars.items
    query.spatial_interp_vars = []
    names.lon, names.lat, names.time = dgets(
        dataset_config, [LON_VARIABLE_KEY, LAT_VARIABLE_KEY, TIME_VARIABLE_KEY]
    )
    ctx.times.time_dim = dget(dataset_config, "dimensions.time")
    if names.time is not None:
        ctx.request.query_params._dict.pop("time", None)

    _resolve_sample_times(ctx)

    level_vars = get_dataset_level_vars(dataset, dataset_config)
    if level_vars is None or isinstance(level_vars, str):
        names.level = level_vars
    else:
        names.level = next(
            (
                lv
                for lv in level_vars
                if all(var in level_vars[lv] for var in params.variables)
            ),
            None,
        )
        if names.level is None:
            raise exceptions.DifferentTypesOfLevel()

    check_variables_exist(ctx, params.variables)

    with_level = any(point.level is not None for point in params.points)
    missing_vars = missing_lonlat(ctx)
    if with_level and (names.level is None or names.level not in dataset):
        missing_vars.append(f"level ({names.level})")
    if ctx.times.time_range.has_time() and (names.time is None or names.time not in dataset):
        missing_vars.append(f"time ({names.time})")
    if len(missing_vars) > 0:
        raise exceptions.BadConfigurationVariable(missing_vars)


def _resolve_sample_times(ctx: ProbeContext):
    """Flatten (points, times) into the canonical engine input: one sample per
    (point, time) pair, all sharing a single "point" dimension.

    `point_times`, when given, wins per point; any entry left unset (or the
    whole thing, for the legacy ad hoc "points" + shared "times" request)
    falls back to `time_range`, and finally — if there is no time information
    at all for that point — to every timestep the dataset has, matching the
    historical "no time filter" probe behaviour."""
    dataset, time_var, params = ctx.dataset, ctx.vars.time, ctx.params
    time_range = params.time_range
    fallback_times = (
        time_range if isinstance(time_range, list) else ([time_range] if time_range else None)
    )
    point_times = params.point_times
    if point_times is None:
        point_times = [None] * len(params.points)

    resolved_point_times = []
    for pt_times in point_times:
        if pt_times:
            resolved_point_times.append(
                expand_time_range_strings(dataset, time_var, list(pt_times))
            )
        elif fallback_times:
            resolved_point_times.append(
                expand_time_range_strings(dataset, time_var, list(fallback_times))
            )
        elif time_var is not None and time_var in dataset:
            time_vals = dataset[time_var].values
            if np.issubdtype(time_vals.dtype, np.datetime64):
                resolved_point_times.append(
                    [str(np.datetime_as_string(t)) for t in time_vals]
                )
            else:
                resolved_point_times.append(time_vals.tolist())
        else:
            resolved_point_times.append([None])

    times = ctx.times
    times.group_sizes = [len(t) for t in resolved_point_times]
    flat_times = [t for times_for_point in resolved_point_times for t in times_for_point]
    times.is_uniform_grid = is_uniform_time_grid(flat_times, times.group_sizes)
    times.time_range = MultiTimeRange.from_strings(flat_times)


@step(label=None, when=lambda ctx: ctx.times.time_range.has_time() and ctx.vars.time is not None)
def select_times(ctx: ProbeContext):
    """Time samples bounded to the dataset time extent. When every requested
    time is out of bounds: an error, deferred for a single probe so that a
    probe both outside the grid and out of the time extent gets
    TIME_AND_LOCATION_OUT_OF_BOUNDS instead of TIME_OUT_OF_BOUNDS."""
    dataset, time_var, times = ctx.dataset, ctx.vars.time, ctx.times
    time_info = is_time_out_of_bounds_data(dataset, time_var, times.time_range)
    if time_info["out_of_bounds"]:
        if not ctx.params.is_single_probe:
            raise time_out_of_bounds_error(time_info)
        times.deferred_out_of_bounds = time_info
    # Bounded time ranges are also used for paths
    times.time_range = get_bounded_time(dataset, time_var, times.time_range)
    if ctx.config.interpolation.vars.time and time_var not in ctx.query.interp_vars:
        ctx.query.interp_vars.append(time_var)


# --------------------------------------------------------------------------
# Grid and probes
# --------------------------------------------------------------------------


@step(label=None)
def classify_grid(ctx: ProbeContext):
    """Type of grid, requested levels, spatial interpolation method (rejected
    when not available on this grid, see capabilities.py) and its parameters."""
    dataset, config, grid, query = ctx.dataset, ctx.config, ctx.grid, ctx.query
    lon_var, lat_var, level_var = ctx.vars.lon, ctx.vars.lat, ctx.vars.level
    grid.spatial_params = config.interpolation.spatial.params or {}
    query.interp_params = config.interpolation.vars.params or {}

    grid.longitudes, grid.latitudes = dataset[lon_var], dataset[lat_var]
    longitudes, latitudes = grid.longitudes, grid.latitudes
    # Read the coordinate values once
    grid.lon_values, grid.lat_values = longitudes.values, latitudes.values
    grid.is_regular_grid = (
        longitudes.ndim == 1 and latitudes.ndim == 1 and longitudes.dims != latitudes.dims
    )
    grid.has_regular_level = level_var is not None and dataset[level_var].ndim == 1

    # Pre-parse levels to determine global with_level correctly
    grid.levels = []
    for point in ctx.params.points:
        query_level = get_from_query(level_var, point.level, ctx.request)
        grid.levels.append(float(query_level) if query_level is not None else None)
    grid.with_level = any(lvl is not None for lvl in grid.levels)

    grid_info = capabilities.classify_grid(
        longitudes,
        latitudes,
        dataset[level_var] if level_var is not None and level_var in dataset else None,
        ctx.dataset_config,
    )
    grid.spatial_method = capabilities.resolve_spatial_method(
        grid_info,
        capabilities.PROBE,
        config.interpolation.spatial.method,
        config.interpolation.spatial.explicit_method,
        at_level=grid.with_level,
    )

    # Bilinear interpolation in polar coordinates: the structure of the polar
    # grid is read from the dataset metadata (set by the conversion tool).
    grid.use_polar = grid.spatial_method == POLAR_BILINEAR_METHOD
    grid.polar_grid = (
        get_polar_grid(ctx.dataset_id, ctx.dataset_config, longitudes.dims)
        if grid.use_polar
        else None
    )

    if grid.with_level and grid.has_regular_level and grid.spatial_method != "nearest":
        query.spatial_interp_vars.append(level_var)
    if grid.is_regular_grid and grid.spatial_method != "nearest":
        query.spatial_interp_vars.extend([lon_var, lat_var])

    _resolve_idw_params(ctx)

    # Structured irregular grids: lon/lat arrays of 2+ dimensions sharing the
    # same dims, e.g. curvilinear or radial grids. Point lists: 1D lon/lat.
    grid.is_structured_irregular_grid = (
        not grid.is_regular_grid
        and not grid.use_polar
        and longitudes.ndim >= 2
        and longitudes.dims == latitudes.dims
    )
    grid.is_point_list = (
        not grid.is_regular_grid
        and longitudes.ndim == 1
        and longitudes.dims == latitudes.dims
    )
    # Linear and barycentric interpolation on structured irregular grids,
    # between the grid nodes: bilinear in the cells of the grid for linear
    # (as on regular grids), in its triangles (each cell split in 2, as in the
    # meshes) for barycentric. Levels defined on the grid nodes (irregular
    # levels) have no such cells: both methods are rejected there (see
    # capabilities.py), `interp_spatial=true` uses IDW.
    grid.use_cells = (
        grid.spatial_method in ("linear", capabilities.BARYCENTRIC_METHOD)
        and grid.is_structured_irregular_grid
    )
    # Strict mode (`interp_spatial=false`, nearest) on point lists, see match_strict_points
    grid.is_strict_point_list = config.interpolation.spatial.strict and grid.is_point_list


def _resolve_idw_params(ctx: ProbeContext):
    spatial_params, idw = ctx.grid.spatial_params, ctx.idw
    knn_k = spatial_params.get("k")
    idw.use_knn = knn_k is not None or "radius" not in spatial_params
    if idw.use_knn:
        knn_k = knn_k if knn_k is not None else 4
        try:
            knn_k = int(knn_k)
        except (TypeError, ValueError):
            knn_k = None
        if not knn_k or knn_k <= 0:
            raise exceptions.BadSelection("interp_spatial_params.k must be a positive integer.")
        idw.knn_k = knn_k
    else:
        idw.max_radius = spatial_params.get("radius", 0.05)
    idw.power = spatial_params.get("power", 2.0)
    # Scale the vertical axis to match horizontal degrees for 3D IDW.
    # Combining horizontal degrees (~111 km/deg) with raw vertical units
    # (meters, hPa) directly is physically meaningless and causes one axis
    # to dwarf the other.
    # `level_scale` defines how many vertical units equal 1 horizontal degree,
    # converting the vertical coordinate into degree-equivalents. It is baked
    # directly into the tree's own coordinates (see build_tree), so that
    # neighbor *selection* -- for both "radius" and "k" -- already respects
    # it, not only the final weighting.
    # Caveat: Assumes a roughly linear relationship to physical distance (e.g., meters).
    # For nonlinear coordinates like pressure levels (logarithmic with altitude),
    # this is only a local approximation; consider pre-transforming the data.
    idw.level_scale = spatial_params.get("level_scale", 1.0)
    if not isinstance(idw.level_scale, (int, float)) or idw.level_scale <= 0:
        raise exceptions.BadSelection(
            "interp_spatial_params.level_scale must be a positive number."
        )


@step(label=None, when=lambda ctx: not ctx.grid.is_regular_grid and not ctx.grid.use_polar)
def build_tree(ctx: ProbeContext):
    """k-d tree of the grid nodes (irregular grids).

    (lon, lat) are projected to 3D Cartesian (x, y, z) on the unit sphere. Raw
    degrees are geometrically invalid: they distort distances outside the
    equator, compress near the poles, and break across the antimeridian. In
    3D, Euclidean chord distance is monotonic with true great-circle distance.
    Applied systematically to all irregular grids to avoid these distortions."""
    grid, probes, names = ctx.grid, ctx.probes, ctx.vars
    probes.sphere_points = lonlat_to_sphere_points(
        grid.lon_values.ravel(), grid.lat_values.ravel()
    )
    level_scale = ctx.idw.level_scale
    if grid.has_irregular_level_axis:
        # Fold `level_scale` in here, converting the raw level axis into
        # degree-equivalents and then into radians -- the same "small
        # angle" scale the (x, y, z) chord coordinates above are
        # naturally in. Without this second radians conversion, the
        # level axis (degree-scale) would still dwarf the chord axis
        # (radian-scale, ~57x smaller for an equal angular size), which
        # would silently bias the tree's own distance ordering again,
        # just along a different axis.
        levels_arr = ctx.dataset[names.level].values
        level_col = np.radians(levels_arr.ravel() / level_scale)
        probes.grid_points = np.column_stack((probes.sphere_points, level_col))
        coord_vars = (names.lon, names.lat, names.level, f"level_scale={level_scale}")
    else:
        probes.grid_points = probes.sphere_points
        coord_vars = (
            (names.lon, names.lat, names.level) if grid.with_level else (names.lon, names.lat)
        )
    probes.tree = get_cached_ckdtree(
        probes.grid_points, dataset_id=ctx.dataset_id, coord_vars=coord_vars
    )


@step(label=None)
def locate_probes(ctx: ProbeContext):
    """Probes in the convention of the dataset longitudes, with their fixed
    coordinates (regular grids) or their point in the k-d tree space."""
    grid, probes, names = ctx.grid, ctx.probes, ctx.vars
    lon_values = grid.lon_values
    # Calculate dataset longitude convention once to avoid calling .min() in a loop, as bbox.normalize_dataset_longitudes would do
    lon_min_val = float(np.nanmin(lon_values)) if lon_values.size else 0
    is_0_360 = lon_min_val >= 0

    for point, level in zip(ctx.params.points, grid.levels, strict=True):
        # Normalize longitudes inline
        lon = point.lon
        if names.lon and names.lon in ctx.dataset:
            if is_0_360:
                if lon < 0:
                    lon = lon + 360
                elif lon > 360:
                    lon = lon - 360
            else:
                if lon > 180:
                    lon = lon - 360
                elif lon < -180:
                    lon = lon + 360

        p_data = {
            "lon": lon,
            "lat": point.lat,
            "level": level,
            "fixed_coords": {},
            "fixed_dims": {},
            "spatial_indexers": None,
            "weights_da": None,
        }

        if grid.with_level and grid.has_regular_level:
            p_data["fixed_coords"][names.level] = level
        if grid.is_regular_grid:
            p_data["fixed_coords"][names.lon] = lon
            p_data["fixed_coords"][names.lat] = point.lat
        else:
            px, py, pz = lonlat_to_xyz(lon, point.lat)
            if grid.has_irregular_level_axis:
                # Same level_scale + radians pre-scaling as the tree points
                # (see build_tree), so the target point lands in the tree's
                # own coordinate space.
                probes.target_pts.append(
                    [px, py, pz, np.radians(level / ctx.idw.level_scale)]
                )
            else:
                probes.target_pts.append([px, py, pz])

        probes.points_data.append(p_data)
    probes.outside_mask = np.zeros(len(ctx.params.points), dtype=bool)


# --------------------------------------------------------------------------
# Probes outside the grid
#
# Nearest / IDW would otherwise silently return the value of the closest
# node, however far it is: the values of the probes outside the grid are set
# to NaN (see read_values), as a regular grid does when interpolating outside
# its extent.
# --------------------------------------------------------------------------


@step(
    label=None,
    when=lambda ctx: (ctx.grid.is_structured_irregular_grid or ctx.grid.is_strict_point_list)
    and ctx.probes.target_pts,
)
def find_nearest_nodes(ctx: ProbeContext):
    """Nearest horizontal grid node of every probe, queried once and shared by
    the grid extent check, the strict mode and the nearest selection. When the
    tree also holds an (irregular) level axis, the horizontal nearest node
    needs a separate, horizontal-only tree."""
    probes, names = ctx.probes, ctx.vars
    if probes.grid_points.shape[1] == 3:
        horizontal_tree = probes.tree
    else:
        horizontal_tree = get_cached_ckdtree(
            probes.sphere_points, dataset_id=ctx.dataset_id, coord_vars=(names.lon, names.lat)
        )
    nearest_dist, nearest_idx = horizontal_tree.query(
        np.array(probes.target_pts)[:, :3], k=1
    )
    probes.nearest_dist = np.atleast_1d(nearest_dist)
    probes.nearest_idx = np.atleast_1d(nearest_idx)


@step(
    "Locate probes in the grid cells",
    when=lambda ctx: ctx.grid.use_cells and ctx.probes.target_pts,
)
def locate_in_cells(ctx: ProbeContext):
    """The cells join the nodes holding the data: with data on cells, the half
    cell margin around the cell centers is outside (as for interpolation on
    regular grids)."""
    grid, probes = ctx.grid, ctx.probes
    geometry = get_cached_structured_grid_geometry(
        grid.lon_values,
        grid.lat_values,
        dataset_id=ctx.dataset_id,
        coord_vars=(ctx.vars.lon, ctx.vars.lat),
    )
    locate = (
        geometry.locate_triangles
        if grid.spatial_method == capabilities.BARYCENTRIC_METHOD
        else geometry.locate_bilinear
    )
    probes.cell_stencil = locate(
        np.array(probes.target_pts)[:, :3], probes.nearest_idx, probes.nearest_dist
    )
    probes.outside_mask = probes.cell_stencil.outside.copy()


@step(
    "Check probes against grid extent",
    when=lambda ctx: ctx.grid.is_structured_irregular_grid
    and not ctx.grid.use_cells
    and ctx.probes.target_pts,
)
def check_structured_grid_extent(ctx: ProbeContext):
    """Structured irregular grids: the probes outside the grid. Point lists
    have no cell topology and are not checked."""
    grid, probes = ctx.grid, ctx.probes
    geometry = get_cached_structured_grid_geometry(
        grid.lon_values,
        grid.lat_values,
        dataset_id=ctx.dataset_id,
        coord_vars=(ctx.vars.lon, ctx.vars.lat),
        data_on_cells=bool(dget(ctx.dataset_config, "mesh_data_on_cells", False)),
    )
    probes.outside_mask = ~geometry.contains(
        np.array(probes.target_pts)[:, :3], probes.nearest_idx, probes.nearest_dist
    )


@step(
    "Check probes against grid extent",
    when=lambda ctx: ctx.grid.is_regular_grid and ctx.probes.points_data,
)
def check_regular_grid_extent(ctx: ProbeContext):
    """Regular grids: without spatial interpolation, `sel(method="nearest")`
    would silently return the value of the edge node for a probe outside the
    grid. Flag those probes the same way, using the lon/lat extent of the
    grid. With spatial interpolation, `interp` already yields NaN outside the
    grid, but flagging them too lets the output report why
    (LOCATION_OUT_OF_BOUNDS) instead of an unexplained null. Interpolation only
    works between nodes, so the half-cell margin of data on cells only applies
    to nearest."""
    grid, points_data = ctx.grid, ctx.probes.points_data
    data_on_cells = grid.spatial_method == "nearest" and bool(
        dget(ctx.dataset_config, "mesh_data_on_cells", False)
    )
    inside = within_regular_grid_axis_extent(
        grid.lon_values,
        [p["lon"] for p in points_data],
        data_on_cells=data_on_cells,
        period=360.0,
    ) & within_regular_grid_axis_extent(
        grid.lat_values,
        [p["lat"] for p in points_data],
        data_on_cells=data_on_cells,
    )
    ctx.probes.outside_mask = ~inside


@step(
    "Strict mode: match probes with the point list",
    when=lambda ctx: ctx.grid.is_strict_point_list and ctx.probes.target_pts,
)
def match_strict_points(ctx: ProbeContext):
    """Strict mode (`interp_spatial=false`, nearest) on point lists: the point
    of the list a probe takes its value from (its nearest point) must match
    the probe (within `tolerance` degrees per axis), instead of being used
    however far it is. Unmatched probes are handled like probes outside a grid."""
    grid, probes = ctx.grid, ctx.probes
    matched = matches_nearest_point(
        grid.lon_values,
        grid.lat_values,
        probes.nearest_idx,
        [p["lon"] for p in probes.points_data],
        [p["lat"] for p in probes.points_data],
        get_strict_match_tolerance(grid.spatial_params),
    )
    probes.outside_mask = probes.outside_mask | ~matched
    if ctx.params.is_single_probe and not matched[0]:
        # Hint for the client: the closest point of the list
        probes.strict_nearest_point = {
            "lon": float(np.ravel(grid.lon_values)[probes.nearest_idx[0]]),
            "lat": float(np.ravel(grid.lat_values)[probes.nearest_idx[0]]),
        }


@step(
    "Compute polar cells of the probes",
    when=lambda ctx: ctx.grid.use_polar and ctx.probes.points_data,
)
def compute_polar_cells(ctx: ProbeContext):
    """Polar bilinear interpolation: the polar cell (4 nodes) and weights of
    every probe. Probes beyond the last gate or outside the sector of the grid
    are outside; probes closer to the center than the first gate are inside
    (interpolated between the beams, at the first gate)."""
    probes = ctx.probes
    probes.polar_stencil = polar_bilinear_stencil(
        ctx.grid.polar_grid,
        [p["lon"] for p in probes.points_data],
        [p["lat"] for p in probes.points_data],
    )
    probes.outside_mask = probes.polar_stencil.outside.copy()


@step(label=None)
def report_outside_probes(ctx: ProbeContext):
    """Log the probes outside the grid. A single probe that can only return
    null values fails with the reason why, rather than a generic
    NO_DATA_IN_SELECTION. Its location is shared by all its samples (one per
    requested time), so:
    - outside the grid, every time out of bounds -> TIME_AND_LOCATION_OUT_OF_BOUNDS
    - outside the grid, some time within bounds  -> LOCATION_OUT_OF_BOUNDS
    - inside the grid, every time out of bounds  -> TIME_OUT_OF_BOUNDS
    Inside the grid with some time within bounds, the request goes on:
    out-of-bounds times get null values and an "errors" entry."""
    outside_mask = ctx.probes.outside_mask
    if outside_mask.any():
        log.info(
            "[KAZARR] {n}/{total} probe(s) outside the grid of dataset {dataset_id}",
            n=int(outside_mask.sum()),
            total=len(ctx.params.points),
            dataset_id=ctx.dataset_id,
        )
    if ctx.params.is_single_probe:
        raise_if_single_probe_out_of_bounds(
            ctx.params.points[0],
            location_out_of_bounds=bool(outside_mask.any()),
            time_info=ctx.times.deferred_out_of_bounds,
            lon_values=ctx.grid.lon_values,
            lat_values=ctx.grid.lat_values,
            nearest_point=ctx.probes.strict_nearest_point,
        )


# --------------------------------------------------------------------------
# Neighbors of the probes
# --------------------------------------------------------------------------


@step(label=None)
def compute_neighbors(ctx: ProbeContext):
    """Grid nodes used for the value of each probe, with their weights (spatial
    indexers / weights), or the nearest node (fixed dims). Regular grids are
    interpolated by `sel` itself."""
    grid, probes = ctx.grid, ctx.probes
    if probes.polar_stencil is not None:
        _polar_cell_neighbors(ctx)
    elif probes.cell_stencil is not None:
        _cell_neighbors(ctx)
    elif not grid.is_regular_grid and probes.target_pts:
        if grid.spatial_method != "nearest":
            _idw_neighbors(ctx)
        else:
            _nearest_nodes(ctx)


def _polar_cell_neighbors(ctx: ProbeContext):
    """The 4 nodes of the polar cell act as the neighbors of IDW, with the
    bilinear weights. Leading dimensions of the grid all have size 1."""
    polar_stencil, polar_grid = ctx.probes.polar_stencil, ctx.grid.polar_grid
    n_neighbors = polar_stencil.weights.shape[1]
    for i, p_data in enumerate(ctx.probes.points_data):
        indexers = {}
        for dim in ctx.grid.longitudes.dims:
            if dim == polar_grid["azimuth_dim"]:
                vals = polar_stencil.azimuth_indices[i]
            elif dim == polar_grid["range_dim"]:
                vals = polar_stencil.range_indices[i]
            else:
                vals = np.zeros(n_neighbors, dtype=int)
            indexers[dim] = xr.DataArray(vals, dims=["neighbor"])
        p_data["spatial_indexers"] = indexers
        p_data["weights_da"] = xr.DataArray(polar_stencil.weights[i], dims=["neighbor"])


def _cell_neighbors(ctx: ProbeContext):
    """The corners of the cell (linear) or of the triangle (barycentric) act as
    the neighbors of IDW, with their interpolation weights."""
    cell_stencil = ctx.probes.cell_stencil
    for i, p_data in enumerate(ctx.probes.points_data):
        p_data["spatial_indexers"] = {
            dim: xr.DataArray(dim_indices[i], dims=["neighbor"])
            for dim, dim_indices in zip(
                ctx.grid.longitudes.dims, cell_stencil.indices, strict=True
            )
        }
        p_data["weights_da"] = xr.DataArray(cell_stencil.weights[i], dims=["neighbor"])


def _idw_neighbors(ctx: ProbeContext):
    """IDW interpolation on unstructured grid: the neighbors of all the probes
    are queried at once instead of in a Python loop for massive speedups."""
    grid, probes, idw = ctx.grid, ctx.probes, ctx.idw
    tree, grid_points = probes.tree, probes.grid_points
    with_irregular_level = grid.has_irregular_level_axis
    target_pts_arr = np.array(probes.target_pts)
    if idw.use_knn:
        knn_k_eff = min(idw.knn_k, len(grid_points))
        query_dists, query_indices = tree.query(target_pts_arr, k=knn_k_eff)
        if knn_k_eff == 1:
            # scipy collapses the neighbor axis when k=1; restore it
            # so every downstream index/loop can assume 2D arrays.
            query_dists = query_dists[:, np.newaxis]
            query_indices = query_indices[:, np.newaxis]
        max_neighbors = knn_k_eff
    else:
        if with_irregular_level:
            # We want to match points inside an anisotropic ellipsoid:
            #     sqrt(spatial_deg**2 + (level_diff / level_scale)**2) <= max_radius
            # The tree's own 4D coordinates already combine a chord
            # distance (spatial) with a radians(level_diff / level_scale)
            # value (level) -- both on the same small-angle scale. Since
            # chord(x) <= radians(x) for any x >= 0, every point that
            # truly satisfies the ellipsoid bound above also satisfies
            # the tree's own native
            #     sqrt(chord**2 + radians(level_diff/level_scale)**2) <= radians(max_radius)
            # so querying with radians(max_radius) is a safe,
            # conservative superset -- tight, not just "over-inclusive":
            # it differs from the exact ellipsoid only by the same
            # negligible chord-vs-radians gap already accepted for the
            # pure spatial case below. We still filter exactly below to
            # correct that tiny gap.
            query_radius = np.radians(idw.max_radius)
        else:
            # Pure spatial case: convert the radius from degrees of true
            # angular distance to the equivalent unit-sphere chord
            # distance, so the query threshold matches the tree's space.
            query_radius = deg_to_chord_distance(idw.max_radius)
        indices_list = tree.query_ball_point(target_pts_arr, r=query_radius)
        max_neighbors = max(len(idx) for idx in indices_list) if len(indices_list) > 0 else 0
        # Probes outside the grid may have no neighbor at all: they get
        # a single placeholder neighbor (their value is discarded).
        max_neighbors = max(max_neighbors, 1)

    shape, dims = grid.longitudes.shape, grid.longitudes.dims
    for i in range(len(target_pts_arr)):
        if idw.use_knn:
            indices = query_indices[i]
        else:
            indices = indices_list[i]
            if not indices:
                if not probes.outside_mask[i]:
                    raise exceptions.NoDataInSelection(
                        f"Try increasing interpolation radius (point {i + 1})"
                    )
                # Outside the grid: placeholder neighbor, value
                # replaced by NaN after extraction.
                indices = [0]

        target_pt = target_pts_arr[i]
        if with_irregular_level:
            # Keep the spatial (chord) and level components separate:
            # convert the spatial part back to true angular degrees,
            # and convert the (already level_scale-scaled) level
            # component back out of radians into the same
            # degree-equivalent unit, so `power` applies to a single
            # physically-consistent anisotropic distance instead of
            # mixing degrees with a different scale.
            neighbors_coords = grid_points[indices]
            spatial_chord = np.linalg.norm(neighbors_coords[:, :3] - target_pt[:3], axis=1)
            spatial_deg = chord_to_deg_distance(spatial_chord)
            # neighbors_coords[:, 3] is already level_diff pre-scaled
            # by level_scale and converted to radians (see build_tree)
            # -- undo the radians conversion to get back to the same
            # degree-equivalent unit as spatial_deg. No division by
            # level_scale here: that was already applied when the tree
            # was built.
            level_diff_deg = np.degrees(neighbors_coords[:, 3] - target_pt[3])
            dists = np.sqrt(spatial_deg**2 + level_diff_deg**2)

            if not idw.use_knn:
                # The query above is a tight, conservative bound (see
                # comment there) -- filter down to the exact requested
                # ellipsoid before weighting.
                within_radius = dists <= idw.max_radius
                if not np.any(within_radius):
                    if not probes.outside_mask[i]:
                        raise exceptions.NoDataInSelection(
                            f"Try increasing interpolation radius (point {i + 1})"
                        )
                    within_radius = np.ones_like(within_radius)
                indices = [idx for idx, keep in zip(indices, within_radius) if keep]
                dists = dists[within_radius]
            # In "k" mode there is no radius to filter against: these
            # are simply the `knn_k` closest neighbors under the
            # tree's own native metric. Since that metric is now the
            # pre-scaled ellipsoid distance itself (not the raw,
            # unscaled one), neighbor *selection* here is consistent
            # with `level_scale`, just like "radius" mode -- both are
            # limited only by the same negligible chord-vs-radians
            # approximation, not by an anisotropy bias.
        elif idw.use_knn:
            # tree.query already returns the exact chord distance —
            # no need to look the neighbor coordinates back up.
            dists = chord_to_deg_distance(query_dists[i])
        else:
            neighbors_coords = grid_points[indices]
            spatial_chord = np.linalg.norm(neighbors_coords - target_pt, axis=1)
            dists = chord_to_deg_distance(spatial_chord)

        weights = idw_weights(dists, idw.power)

        # As each point may have a different number of neighbors
        # ("radius" mode only — "k" mode always has exactly
        # `max_neighbors`), we need to pad the indices and weights
        # arrays to the same length for batch processing later.
        pad_width = max_neighbors - len(indices)
        if pad_width > 0:
            indices = list(indices) + [indices[0]] * pad_width
            weights = np.pad(weights, (0, pad_width), mode="constant", constant_values=0.0)

        dim_indices = {dim: [] for dim in dims}
        for idx in indices:
            for dim_name, indice in zip(dims, np.unravel_index(idx, shape)):
                dim_indices[dim_name].append(indice)

        probes.points_data[i]["spatial_indexers"] = {
            dim: xr.DataArray(vals, dims=["neighbor"]) for dim, vals in dim_indices.items()
        }
        probes.points_data[i]["weights_da"] = xr.DataArray(weights, dims=["neighbor"])


def _nearest_nodes(ctx: ProbeContext):
    """Nearest neighbor on unstructured grid: reuse the horizontal nearest
    query of find_nearest_nodes when it ran on this same tree."""
    probes, longitudes = ctx.probes, ctx.grid.longitudes
    if probes.nearest_idx is not None and probes.grid_points.shape[1] == 3:
        flat_indices = probes.nearest_idx
    else:
        _, flat_indices = probes.tree.query(np.array(probes.target_pts), k=1)
        flat_indices = np.atleast_1d(flat_indices)
    for i, flat_index in enumerate(flat_indices):
        indices = np.unravel_index(flat_index, longitudes.shape)
        for dim_name, indice in zip(longitudes.dims, indices):
            probes.points_data[i]["fixed_dims"][dim_name] = indice


# --------------------------------------------------------------------------
# Samples and values
# --------------------------------------------------------------------------


@step(label=None)
def expand_samples(ctx: ProbeContext):
    """Broadcast the deduplicated per-point spatial resolution (one entry per
    requested point) back onto the full flattened (point, time) batch: every
    sample sharing a point gets an identical copy of that point's
    already-resolved spatial data, so the temporal extraction still sees one
    row per (point, time) sample. Then resolve the other dimensions."""
    probes, samples, query = ctx.probes, ctx.samples, ctx.query
    repeat_idx = np.repeat(np.arange(len(ctx.params.points)), ctx.times.group_sizes)
    samples.points_data = [probes.points_data[j] for j in repeat_idx]
    samples.outside_mask = probes.outside_mask[repeat_idx]

    time_var, time_dim = ctx.vars.time, ctx.times.time_dim
    optional_coords = [time_var] if time_var is not None else []
    optional_dims = [time_dim] if time_dim is not None else []
    if samples.points_data:
        p0 = samples.points_data[0]
        for key in ["fixed_coords", "fixed_dims", "spatial_indexers"]:
            if p0.get(key):
                if key == "fixed_coords":
                    optional_coords.extend(p0[key].keys())
                else:
                    optional_dims.extend(p0[key].keys())

    query.fixed_coords, query.fixed_dims = get_required_dims_and_coords(
        ctx.dataset,
        ctx.params.variables,
        query.fixed_coords,
        query.fixed_dims,
        ctx.request,
        optional_coords=optional_coords,
        optional_dims=optional_dims,
        as_dims=ctx.config.as_dims or [],
    )


@step("Extract variable values at probe locations")
def prepare_batch(ctx: ProbeContext):
    """Coordinates of the samples, mapped along a `point` dimension for the
    batch selection, with the neighbors and weights of IDW on unstructured grids."""
    samples = ctx.samples
    points_data = samples.points_data
    samples.lats = [p["lat"] for p in points_data]
    samples.lons = [p["lon"] for p in points_data]
    samples.levels = [p["level"] for p in points_data]

    samples.fixed_coords = {**ctx.query.fixed_coords}
    samples.fixed_dims = {**ctx.query.fixed_dims}
    # Aggregate spatial coords/dims mapped along the new `point` dimension
    if points_data:
        if points_data[0]["fixed_coords"]:
            for k in points_data[0]["fixed_coords"]:
                samples.fixed_coords[k] = xr.DataArray(
                    [p["fixed_coords"][k] for p in points_data], dims=["point"]
                )
        if points_data[0]["fixed_dims"]:
            for k in points_data[0]["fixed_dims"]:
                samples.fixed_dims[k] = xr.DataArray(
                    [p["fixed_dims"][k] for p in points_data], dims=["point"]
                )

    # Aggregate spatial indexers and weights for IDW interpolation on unstructured grids
    if points_data and points_data[0]["spatial_indexers"]:
        samples.spatial_indexers = {}
        for k in points_data[0]["spatial_indexers"]:
            vals_k = np.stack([p["spatial_indexers"][k].values for p in points_data])
            samples.spatial_indexers[k] = xr.DataArray(vals_k, dims=["point", "neighbor"])
        weights_vals = np.stack([p["weights_da"].values for p in points_data])
        samples.weights = xr.DataArray(weights_vals, dims=["point", "neighbor"])


@step(label=None)
def resolve_sample_times(ctx: ProbeContext):
    """One requested timestamp per sample (None: dataset without time).

    Samples whose requested time is outside the dataset time extent are
    ignored: like probes outside the grid, they still go through the batch
    selection with a valid placeholder time (their start was already clipped
    to the nearest bound by get_bounded_time), then get NaN values and a None
    time in the output. Appending None here instead would break the
    vectorized selection (None -> NaT in a datetime64 array)."""
    dataset, time_var, samples = ctx.dataset, ctx.vars.time, ctx.samples
    time_range = ctx.times.time_range
    query = ctx.query
    samples.time_out_of_bounds = np.array(
        [tr.is_out_of_bounds for tr in time_range.ranges], dtype=bool
    )
    req_times = []
    for tr in time_range.ranges:
        if tr.start is not None:
            req_times.append(tr.start)
        elif time_var is not None and time_var in dataset:
            req_times.append(dataset[time_var].values[0])
        else:
            req_times.append(None)

    # The time is interpolated only if it is one of the interpolated variables
    # (`interp_time` or `interp_vars=<time>`) with a method other than nearest.
    # Otherwise the requested times are snapped to the closest dataset time
    # steps, which must then be reported instead of the requested ones (e.g.
    # when interpolating another variable but not the time).
    interp_vars_method = ctx.config.interpolation.vars.method
    is_time_interpolated = (
        time_var is not None
        and time_var in query.interp_vars
        and interp_vars_method != "nearest"
    )
    times = None
    if time_var is not None:
        if time_range.has_time() and is_time_interpolated:
            times = []
            for t in req_times:
                try:
                    t_parsed = np.datetime64(t)
                    times.append(str(np.datetime_as_string(t_parsed)))
                except ValueError:
                    times.append(str(t))
        elif time_var in dataset:
            req_times_arr = np.array(req_times, dtype=dataset[time_var].dtype)
            temp_fixed_coords = {
                **samples.fixed_coords,
                time_var: xr.DataArray(req_times_arr, dims=["point"]),
            }
            time_da = sel(
                dataset,
                time_var,
                temp_fixed_coords,
                samples.fixed_dims,
                interp_method=interp_vars_method,
                interp_config=query.interp_params,
            )
            time_vals = time_da.values
            if time_vals.ndim > 1:
                time_vals = time_vals.squeeze()
            if np.issubdtype(time_vals.dtype, np.datetime64):
                times = [str(np.datetime_as_string(t)) for t in time_vals]
            else:
                times = time_vals.tolist()
        else:
            times = req_times

    if times and time_var:
        time_arr = np.array(times, dtype=dataset[time_var].dtype)
        samples.fixed_coords[time_var] = xr.DataArray(time_arr, dims=["point"])

    # Out-of-bounds times are reported as None in the output (only after the
    # batch coords above were built with the valid placeholder times).
    if times and samples.time_out_of_bounds.any():
        times = [None if oob else t for t, oob in zip(times, samples.time_out_of_bounds)]
    samples.times = times


@step(label=None)
def flag_samples(ctx: ProbeContext):
    """Samples to blank out (probe outside the grid, or time out of bounds),
    and one error code (or None) per sample, i.e. per (point, time), reported
    in the output "errors" field aligned with the times. A sample that is both
    outside the grid and out of the time bounds gets the combined code."""
    samples = ctx.samples
    n_samples = len(samples.points_data)
    time_oob = samples.time_out_of_bounds
    samples.ignored_mask = samples.outside_mask.copy()
    if time_oob.size == samples.ignored_mask.size:
        samples.ignored_mask |= time_oob

    location_oob = np.asarray(samples.outside_mask, dtype=bool)
    if time_oob.size != n_samples:
        time_oob = np.zeros(n_samples, dtype=bool)
    samples.errors = [None] * n_samples
    for i in np.flatnonzero(location_oob | time_oob):
        if location_oob[i] and time_oob[i]:
            samples.errors[i] = exceptions.TIME_AND_LOCATION_OUT_OF_BOUNDS
        elif location_oob[i]:
            samples.errors[i] = exceptions.LOCATION_OUT_OF_BOUNDS
        else:
            samples.errors[i] = exceptions.TIME_OUT_OF_BOUNDS


@step(label=None)
def read_values(ctx: ProbeContext):
    """Values of each variable at every sample: weighted sum of the neighbors
    (IDW, cells, polar cells), or pointwise selection (regular grids, nearest)."""
    dataset, query, samples, grid = ctx.dataset, ctx.query, ctx.samples, ctx.grid
    interp_vars_method = ctx.config.interpolation.vars.method
    interp_methods = None
    if query.spatial_interp_vars:
        interp_vars_pt = list(dict.fromkeys(query.spatial_interp_vars + query.interp_vars))
        interp_methods = dict.fromkeys(query.spatial_interp_vars, "linear")
    else:
        interp_vars_pt = query.interp_vars

    ctx.values = []
    for var in ctx.params.variables:
        if not grid.is_regular_grid and grid.spatial_method != "nearest":
            # For IDW on unstructured grid: filter base dimensions then multiply by spatial indexers
            base_fixed_dims = {
                k: v for k, v in samples.fixed_dims.items() if k not in grid.longitudes.dims
            }
            # The neighbor nodes of every probe are selected first, so that
            # the other coordinates (e.g. the level or the time) are only
            # interpolated at these nodes, not over the whole grid for every
            # probe. Only the variables used by the selection are kept.
            used_vars = [var] + [
                k
                for k in (*samples.fixed_coords, *interp_vars_pt)
                if k in dataset.data_vars and k != var
            ]
            neighbor_data = sel(
                dataset[list(dict.fromkeys(used_vars))].isel(**samples.spatial_indexers),
                var,
                samples.fixed_coords,
                base_fixed_dims,
                interp_vars=interp_vars_pt,
                interp_method=interp_vars_method,
                interp_methods=interp_methods,
                interp_config=query.interp_params,
            )
            all_nan_mask = neighbor_data.isnull().all(dim="neighbor")
            interpolated_values = (neighbor_data * samples.weights).sum(dim="neighbor")
            # Missing (NaN) neighbors are skipped by the sum: the weights of
            # the valid ones are renormalized so that they still sum to 1
            # (otherwise the result would be biased toward 0 near masked
            # nodes). This applies to IDW neighbors and polar cell nodes.
            valid_weights = samples.weights.where(neighbor_data.notnull(), 0.0).sum(
                dim="neighbor"
            )
            interpolated_values = interpolated_values / valid_weights.where(valid_weights > 0)
            da_result = interpolated_values.where(~all_nan_mask)
        else:
            # Native pointwise selection for regular grids or nearest neighbors
            da_result = sel(
                dataset,
                var,
                samples.fixed_coords,
                samples.fixed_dims,
                interp_vars=interp_vars_pt,
                interp_method=interp_vars_method,
                interp_methods=interp_methods,
                interp_config=query.interp_params,
            )

        # Force 'point' dimension as the last dimension so that .values is returned
        # as [time, points] instead of [points, time].
        dims = list(da_result.dims)
        if "point" in dims:
            dims.remove("point")
            dims.append("point")
            da_result = da_result.transpose(*dims)

        var_data = da_result.values
        if var_data.ndim == 1:
            var_data = var_data[np.newaxis, :]
        if samples.ignored_mask.any():
            # Probes outside the grid or with an out-of-bounds time: no value
            # (null in the output, and a NO_DATA_IN_SELECTION error if no
            # probe at all is inside).
            if not np.issubdtype(var_data.dtype, np.floating):
                var_data = var_data.astype(float)
            else:
                var_data = var_data.copy()
            var_data[..., samples.ignored_mask] = np.nan

        ctx.values.append(var_data)
        ctx.var_props[var] = dataset[var].attrs


# --------------------------------------------------------------------------
# Output: one series per point, a (time, point) grid or a path. The
# computation above is always identical (the flat, vectorized batch): only
# the shape of the output differs.
# --------------------------------------------------------------------------


@step("Prepare output (per-point series)", when=lambda ctx: ctx.output_mode == "series")
def prepare_series_output(ctx: ProbeContext):
    samples, group_sizes = ctx.samples, ctx.times.group_sizes
    n_groups = len(group_sizes)
    cum = np.concatenate(([0], np.cumsum(group_sizes)))
    times = samples.times
    ctx.out = output.prepare_series_output(
        ctx.params.variables,
        {
            var: [ctx.values[vi][0, cum[i] : cum[i + 1]].tolist() for i in range(n_groups)]
            for vi, var in enumerate(ctx.params.variables)
        },
        [samples.lons[cum[i]] for i in range(n_groups)],
        [samples.lats[cum[i]] for i in range(n_groups)],
        levels=[samples.levels[cum[i]] for i in range(n_groups)]
        if ctx.grid.with_level
        else None,
        times=[list(times[cum[i] : cum[i + 1]]) for i in range(n_groups)]
        if times is not None
        else None,
        var_props=ctx.var_props,
        format=ctx.params.format,
        # One error list per point, aligned with that point's times
        errors=[samples.errors[cum[i] : cum[i + 1]] for i in range(n_groups)],
    )


@step(label=None, when=lambda ctx: ctx.output_mode == "grid")
def fold_grid(ctx: ProbeContext):
    """The engine always computes a flat, per-sample batch. When every point
    shares the exact same requested times, fold it back into the (time, point)
    grid the "raw"/"geojson" grid output expects, instead of ever building it
    via a slower orthogonal broadcast. The errors become one list per point,
    aligned with the times."""
    samples, group_sizes = ctx.samples, ctx.times.group_sizes
    n_groups = len(group_sizes)
    n_times = group_sizes[0]
    cum = np.concatenate(([0], np.cumsum(group_sizes)))
    samples.errors = [samples.errors[cum[i] : cum[i + 1]] for i in range(n_groups)]
    samples.lons = [samples.lons[cum[i]] for i in range(n_groups)]
    samples.lats = [samples.lats[cum[i]] for i in range(n_groups)]
    if ctx.grid.with_level:
        samples.levels = [samples.levels[cum[i]] for i in range(n_groups)]
    if samples.times is not None:
        samples.times = list(samples.times[:n_times])
    ctx.values = [d.reshape(n_groups, n_times).T for d in ctx.values]


_FORMAT_LABELS = {"raw": "raw", "geojson": "GeoJSON"}


@step(
    lambda ctx: f"Prepare output ({_FORMAT_LABELS.get(ctx.params.format, ctx.params.format)})",
    when=lambda ctx: ctx.output_mode != "series",
)
def prepare_output(ctx: ProbeContext):
    """Grid or path (one error code per vertex, aligned with the path times)."""
    samples, params, times = ctx.samples, ctx.params, ctx.samples.times
    lons, lats = np.array(samples.lons), np.array(samples.lats)
    levels = np.array(samples.levels) if ctx.grid.with_level else None
    has_time_dimension = (times is not None) if not params.is_single_probe else False
    if params.format == "raw":
        ctx.out = output.prepare_raw_output(
            params.variables,
            ctx.values,
            lons,
            lats,
            levels=levels,
            global_props={"times": times} if times is not None else None,
            var_props=ctx.var_props,
            has_time_dimension=has_time_dimension,
            is_path=params.is_path,
            errors=samples.errors,
        )
    elif params.format == "geojson":
        ctx.out = output.prepare_geojson_output(
            params.variables,
            ctx.values,
            lons,
            lats,
            levels=levels,
            collection_props={"times": times} if times is not None else {},
            var_props=ctx.var_props,
            has_time_dimension=has_time_dimension,
            is_path=params.is_path,
            line_string_props={"times": times}
            if (params.is_path and times is not None)
            else None,
            errors=samples.errors,
        )
    else:
        raise exceptions.BadConfigurationVariable(f"Unsupported format: {params.format}")
