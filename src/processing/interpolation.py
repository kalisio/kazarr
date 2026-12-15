import numpy as np
from loguru import logger as log
from scipy.interpolate import (
    RBFInterpolator,
    RegularGridInterpolator,
    griddata,
)

from src import exceptions
from src.processing.contexts import BBoxContext
from src.utils.spatial import get_cached_ckdtree


def cell_to_point_conversion(
    lons, lats, levels, vals_list, mesh_type, is_regular_grid, is_3d=False
):
    """Converts the values of each variable of `vals_list` (data on the cells of
    the grid) to values on the points of the grid, returned as a list too."""
    # Imported on demand: pyvista loads VTK, ~95 MB of memory per process
    import pyvista as pv

    lons_points, lats_points, levels_points = extrapolate_edges_from_cell_data(
        lons, lats, levels, "radial" if mesh_type == "radial" else "rectilinear"
    )
    temp_grid = pv.StructuredGrid(lons_points, lats_points, levels_points)
    # Generic array names: the names of the variables may collide with pyvista's
    names = [f"values_{i}" for i in range(len(vals_list))]
    for name, vals in zip(names, vals_list, strict=True):
        temp_grid.cell_data[name] = vals.ravel(order="F")
    temp_point_grid = temp_grid.cell_data_to_point_data()
    new_shape = lons_points.shape
    vals_list = [
        temp_point_grid.point_data[name].reshape(new_shape, order="F")
        for name in names
    ]
    lons, lats, levels = lons_points, lats_points, levels_points
    lons_1d, lats_1d, levels_1d = None, None, None
    if is_regular_grid:
        if is_3d and lons.ndim == 3:
            lons_1d = lons[0, 0, :]
            lats_1d = lats[0, :, 0]
            levels_1d = levels[:, 0, 0]
        else:
            lons_1d = lons[0, :]
            lats_1d = lats[:, 0]
    return lons, lats, levels, vals_list, lons_1d, lats_1d, levels_1d


def _interpolate_scattered(interpolate, source_values_list, **kwargs):
    """Scattered interpolation of several variables sharing the source points.

    The variables whose null values are at the same points (e.g. the u and v
    components of the wind) are interpolated together, in one call of
    `interpolate`: the triangulation / neighbours of the points are computed
    once. Returns the interpolated values of each variable."""
    results = [None] * len(source_values_list)
    groups = {}
    for i, vals in enumerate(source_values_list):
        key = np.packbits(np.isfinite(np.ravel(vals))).tobytes()
        groups.setdefault(key, []).append(i)
    for indices in groups.values():
        if len(indices) == 1:
            stacked = source_values_list[indices[0]]
        else:
            # Variables on the last axis
            stacked = np.stack([source_values_list[i] for i in indices], axis=-1)
        interpolated = interpolate(source_values=stacked, **kwargs)
        for k, i in enumerate(indices):
            results[i] = interpolated if len(indices) == 1 else interpolated[..., k]
    return results


def any_finite(vals_list):
    """Whether at least one of the variables has a value at each point."""
    mask = np.isfinite(vals_list[0])
    for vals in vals_list[1:]:
        mask |= np.isfinite(vals)
    return mask


def _split_values(source_values, n_points):
    """Source values as a (n_points, n_variables) array, n_variables > 1 when
    several variables are stacked on the last axis of `source_values`."""
    n_vars = np.size(source_values) // n_points
    return np.reshape(source_values, (n_points, n_vars)), n_vars


def _weighted_mean(weights, values):
    """Weighted mean of the rows of `values` ((n,) or (n, n_variables))."""
    if values.ndim > 1:
        weights = weights[:, np.newaxis]
    return np.sum(weights * values, axis=0) / np.sum(weights)


def generate_meshgrid_and_interpolate(
    lons,
    lats,
    levels,
    vals_list,
    lons_1d,
    lats_1d,
    levels_1d,
    bbox: BBoxContext,
    target_w,
    target_h,
    target_d,
    is_regular_grid,
    is_point_list,
    interp_spatial_method,
    interp_spatial_params,
    is_3d=False,
):
    t_lon_min = (
        bbox.lon_min if (bbox.has_bb and bbox.lon_min is not None) else lons.min()
    )
    t_lon_max = (
        bbox.lon_max if (bbox.has_bb and bbox.lon_max is not None) else lons.max()
    )
    t_lat_min = (
        bbox.lat_min if (bbox.has_bb and bbox.lat_min is not None) else lats.min()
    )
    t_lat_max = (
        bbox.lat_max if (bbox.has_bb and bbox.lat_max is not None) else lats.max()
    )

    xi = np.linspace(t_lon_min, t_lon_max, target_w)
    yi = np.linspace(t_lat_min, t_lat_max, target_h)

    if is_3d and levels is not None:
        # Determine Z target bounds.
        # For regular 3D: use the 1-D levels vector.
        # For irregular 3D (levels_1d is None): use the level array.
        if levels_1d is not None:
            t_level_min = (
                bbox.level_min
                if bbox.has_bb_level and bbox.level_min is not None
                else levels_1d.min()
            )
            t_level_max = (
                bbox.level_max
                if bbox.has_bb_level and bbox.level_max is not None
                else levels_1d.max()
            )
        else:
            t_level_min = (
                bbox.level_min
                if bbox.has_bb_level and bbox.level_min is not None
                else float(levels.min())
            )
            t_level_max = (
                bbox.level_max
                if bbox.has_bb_level and bbox.level_max is not None
                else float(levels.max())
            )
        zi = np.linspace(t_level_min, t_level_max, max(target_d, 1))
        xi_mesh, yi_mesh, zi_mesh = np.meshgrid(xi, yi, zi, indexing="ij")

        if is_regular_grid and not is_point_list and levels_1d is not None:
            # Fully regular 3D grid: use RegularGridInterpolator.
            if interp_spatial_method not in [
                "linear",
                "nearest",
                "slinear",
                "cubic",
                "quintic",
                "pchip",
            ]:
                interp_spatial_method = "linear"
            try:
                # The variables are interpolated together, on the last axis
                rgi = RegularGridInterpolator(
                    (lons_1d, lats_1d, levels_1d),
                    np.stack(vals_list, axis=-1),
                    bounds_error=False,
                    method=interp_spatial_method,
                    fill_value=np.nan,
                )
                pts = np.stack(
                    [xi_mesh.ravel(), yi_mesh.ravel(), zi_mesh.ravel()], axis=-1
                )
                interpolated = rgi(pts).reshape((*xi_mesh.shape, len(vals_list)))
                interpolated_list = [
                    interpolated[..., k] for k in range(len(vals_list))
                ]
            except Exception as e:
                raise exceptions.GenericInternalError(
                    f"3D Interpolation failed: {e!s}"
                )
        elif levels_1d is None:
            # Irregular 3D grid: lat/lon/levels are all 3D arrays.
            # Use true 3D scattered interpolation on (lon, lat, level) triplets.
            try:
                interpolated_list = _interpolate_scattered(
                    apply_spatial_interpolation_irregular_grid_3d,
                    vals_list,
                    source_lons=lons.ravel(),
                    source_lats=lats.ravel(),
                    source_levels=levels.ravel(),
                    target_lon_mesh=xi_mesh,
                    target_lat_mesh=yi_mesh,
                    target_levels_mesh=zi_mesh,
                    method=interp_spatial_method,
                    **interp_spatial_params,
                )
            except Exception as e:
                raise exceptions.GenericInternalError(
                    f"3D Interpolation failed: {e!s}"
                )
        else:
            # Spatially irregular but Z-regular: 2D spatial interpolation per level.
            try:
                interpolated_list = _interpolate_scattered(
                    apply_spatial_interpolation_irregular_grid,
                    vals_list,
                    source_lons=lons.ravel(),
                    source_lats=lats.ravel(),
                    target_lon_mesh=xi_mesh,
                    target_lat_mesh=yi_mesh,
                    method=interp_spatial_method,
                    **interp_spatial_params,
                )
            except Exception as e:
                raise exceptions.GenericInternalError(
                    f"3D Interpolation failed: {e!s}"
                )

        mask_cropped = any_finite(interpolated_list)
        return xi_mesh, yi_mesh, zi_mesh, interpolated_list, mask_cropped
    else:
        xi_mesh, yi_mesh = np.meshgrid(xi, yi, indexing="ij")

        if is_regular_grid and lons_1d is not None and not is_point_list:
            if interp_spatial_method not in [
                "linear",
                "nearest",
                "slinear",
                "cubic",
                "quintic",
                "pchip",
            ]:
                interp_spatial_method = "linear"
            try:
                # The variables are interpolated together, on the last axis
                rgi = RegularGridInterpolator(
                    (lats_1d, lons_1d),
                    np.stack(vals_list, axis=-1),
                    bounds_error=False,
                    method=interp_spatial_method,
                    fill_value=np.nan,
                )
                pts = np.stack([yi_mesh.ravel(), xi_mesh.ravel()], axis=-1)
                interpolated = rgi(pts).reshape((*xi_mesh.shape, len(vals_list)))
                interpolated_list = [
                    interpolated[..., k] for k in range(len(vals_list))
                ]
            except Exception as e:
                raise exceptions.GenericInternalError(f"Interpolation failed: {e!s}")
        else:
            try:
                interpolated_list = _interpolate_scattered(
                    apply_spatial_interpolation_irregular_grid,
                    vals_list,
                    source_lons=lons,
                    source_lats=lats,
                    target_lon_mesh=xi_mesh,
                    target_lat_mesh=yi_mesh,
                    method=interp_spatial_method,
                    **interp_spatial_params,
                )
            except Exception as e:
                raise exceptions.GenericInternalError(f"Interpolation failed: {e!s}")

        mask_cropped = any_finite(interpolated_list)
        return xi_mesh, yi_mesh, None, interpolated_list, mask_cropped


def extrapolate_edges_from_cell_data(
    lons, lats, levels=None, mesh_type="rectilinear", periodic_axes=None
):  # mesh_type="regular"|"rectilinear"|"radial"
    if periodic_axes is None:
        periodic_axes = []

    if mesh_type == "radial" and len(periodic_axes) == 0:
        periodic_axes = [1]

    def expand_axis(arr, axis):
        ndim = arr.ndim
        dim_size = arr.shape[axis]
        if dim_size == 1:
            return arr

        slice_left = [slice(None)] * ndim
        slice_left[axis] = slice(0, -1)
        slice_right = [slice(None)] * ndim
        slice_right[axis] = slice(1, None)

        midpoints = 0.5 * (arr[tuple(slice_left)] + arr[tuple(slice_right)])

        slice_first = [slice(None)] * ndim
        slice_first[axis] = slice(0, 1)

        slice_last = [slice(None)] * ndim
        slice_last[axis] = slice(-1, None)

        slice_mid_first = list(slice_first)
        slice_mid_last = list(slice_last)

        first_edge = arr[tuple(slice_first)] - (
            midpoints[tuple(slice_mid_first)] - arr[tuple(slice_first)]
        )
        last_edge = arr[tuple(slice_last)] + (
            arr[tuple(slice_last)] - midpoints[tuple(slice_mid_last)]
        )

        if axis in periodic_axes:
            return np.concatenate([first_edge, midpoints, first_edge], axis=axis)
        else:
            return np.concatenate([first_edge, midpoints, last_edge], axis=axis)

    x_cells = lons
    y_cells = lats
    z_cells = levels

    x_bounds = expand_axis(x_cells, 0)
    y_bounds = expand_axis(y_cells, 0)
    if levels is not None:
        z_bounds = expand_axis(z_cells, 0)
    else:
        z_bounds = np.zeros_like(x_bounds)

    if mesh_type != "regular":
        if levels is not None:
            x_bounds = expand_axis(x_bounds, 2)
            y_bounds = expand_axis(y_bounds, 2)
            z_bounds = expand_axis(z_bounds, 2)

        x_bounds = expand_axis(x_bounds, 1)
        y_bounds = expand_axis(y_bounds, 1)
        z_bounds = expand_axis(z_bounds, 1)

    return x_bounds, y_bounds, z_bounds


def interpolate_level_irregular_grid(
    vals,
    levels,
    target_level,
    method="linear",
):
    nk, nj, ni = vals.shape

    valid = np.isfinite(levels) & np.isfinite(vals)
    j_idx, i_idx = np.indices((nj, ni), dtype=int)

    if method == "nearest":
        dist = np.where(valid, np.abs(levels - target_level), np.inf)
        k_nearest = np.argmin(dist, axis=0)
        result = vals[k_nearest, j_idx, i_idx]
        has_valid = valid.any(axis=0)
        return np.where(has_valid, result, np.nan)

    # Sample the centre column to detect the dominant direction.
    j_mid, i_mid = nj // 2, ni // 2
    center_col = levels[:, j_mid, i_mid]
    valid_center = center_col[np.isfinite(center_col)]
    if len(valid_center) >= 2 and valid_center[0] > valid_center[-1]:
        # Levels are descending (e.g. pressure): flip k axis.
        # np.flip creates a view — no memory copy.
        levels = np.flip(levels, axis=0)
        vals = np.flip(vals, axis=0)
        valid = np.flip(valid, axis=0)

    below_mask = (levels <= target_level) & valid
    above_mask = (levels >= target_level) & valid

    has_below = below_mask.any(axis=0)
    has_above = above_mask.any(axis=0)
    can_interp = has_below & has_above

    # k0 — index of the *last* level ≤ target_level:
    #   cumsum of below_mask along k increases by 1 at each True entry.
    #   argmax on the cumsum returns the first index where the cumsum reaches
    #   its maximum, i.e. the position of the last True.
    k0 = np.argmax(below_mask.cumsum(axis=0), axis=0)
    # k1 — index of the *first* level ≥ target_level:
    #   argmax on a boolean array returns the first True index.
    k1 = np.argmax(above_mask, axis=0)

    # Clamp to valid range for positions where can_interp is False
    # (result will be masked out, but we must avoid index errors).
    k0_safe = np.clip(k0, 0, nk - 1)
    k1_safe = np.clip(k1, 0, nk - 1)

    lev0 = levels[k0_safe, j_idx, i_idx]
    lev1 = levels[k1_safe, j_idx, i_idx]
    val0 = vals[k0_safe, j_idx, i_idx]
    val1 = vals[k1_safe, j_idx, i_idx]

    denom = lev1 - lev0

    t = np.zeros_like(denom)
    valid_mask = np.abs(denom) > 1e-12
    np.divide(target_level - lev0, denom, out=t, where=valid_mask)
    result = val0 + t * (val1 - val0)

    return np.where(can_interp, result, np.nan)


def apply_spatial_interpolation_irregular_grid_3d(
    source_lons,
    source_lats,
    source_levels,
    source_values,
    target_lon_mesh,
    target_lat_mesh,
    target_levels_mesh,
    method="linear",
    **kwargs,
):
    """
    Scattered 3D interpolation for irregular grids where lat, lon, and levels
    are all 3D arrays. Source points are (lon, lat, levels) triplets.

    Supports 'nearest' and 'linear' via scipy griddata, 'idw', and 'rbf'.
    Note: scipy griddata does not support 'cubic' in 3D — falls back to 'linear'.
    """
    points = np.column_stack(
        (
            source_lons.ravel(),
            source_lats.ravel(),
            source_levels.ravel(),
        )
    )
    # Several variables may be stacked on the last axis of source_values
    values, n_vars = _split_values(source_values, points.shape[0])

    valid_mask = np.isfinite(values).all(axis=1)
    points = points[valid_mask]
    values = values[valid_mask]
    if n_vars == 1:
        values = values[:, 0]

    if points.shape[0] < 4:
        raise exceptions.TooFewPoints()

    pts_target = np.column_stack(
        (
            target_lon_mesh.ravel(),
            target_lat_mesh.ravel(),
            target_levels_mesh.ravel(),
        )
    )

    if method == "cubic":
        log.warning(
            "[Kazarr] 'cubic' is not supported for 3D interpolation. Falling back to 'linear'."
        )
        method = "linear"
    if method not in ["nearest", "linear", "idw", "rbf"]:
        log.warning(
            "[Kazarr] Unsupported 3D interpolation method: {method}. Falling back to 'linear'.",
            method=method,
        )
        method = "linear"

    if method in ["nearest", "linear"]:
        interpolated_flat = griddata(
            points, values, pts_target, method=method, fill_value=np.nan
        )
    elif method == "idw":
        max_radius = kwargs.get("radius", 0.5)
        power = kwargs.get("power", 2.0)

        tree = get_cached_ckdtree(points)
        indices_list = tree.query_ball_point(pts_target, r=max_radius)
        interpolated_flat = np.full((pts_target.shape[0], *values.shape[1:]), np.nan)

        for i, indices in enumerate(indices_list):
            if not indices:
                continue
            neighbors_coords = points[indices]
            dists = np.linalg.norm(neighbors_coords - pts_target[i], axis=1)
            zero_dist = dists < 1e-12
            if np.any(zero_dist):
                interpolated_flat[i] = values[np.array(indices)[zero_dist][0]]
            else:
                weights = 1.0 / (dists**power)
                interpolated_flat[i] = _weighted_mean(weights, values[indices])
    elif method == "rbf":
        points_uniques, indices_uniques = np.unique(points, axis=0, return_index=True)
        points = points_uniques
        values = values[indices_uniques]
        kernel = kwargs.get("kernel", "thin_plate_spline")
        smoothing = kwargs.get("smoothing", 0.0)
        rbf = RBFInterpolator(points, values, kernel=kernel, smoothing=smoothing)
        interpolated_flat = rbf(pts_target)

    return interpolated_flat.reshape(
        target_lon_mesh.shape if n_vars == 1 else (*target_lon_mesh.shape, n_vars)
    )


def apply_spatial_interpolation_irregular_grid(
    source_lons,
    source_lats,
    source_values,
    target_lon_mesh,
    target_lat_mesh,
    method="linear",
    **kwargs,
):
    points = np.column_stack((source_lons.ravel(), source_lats.ravel()))
    # Several variables may be stacked on the last axis of source_values
    values, n_vars = _split_values(source_values, points.shape[0])

    valid_mask = np.isfinite(values).all(axis=1)
    points = points[valid_mask]
    values = values[valid_mask]
    if n_vars == 1:
        values = values[:, 0]

    if points.shape[0] < 4:
        raise exceptions.TooFewPoints()

    pts_target = np.column_stack((target_lon_mesh.ravel(), target_lat_mesh.ravel()))

    if method not in ["nearest", "linear", "cubic", "idw", "rbf"]:
        log.warning(
            "[Kazarr] Unsupported interpolation method: {method}. Falling back to linear.",
            method=method,
        )
        method = "linear"

    if method in ["nearest", "linear", "cubic"]:
        interpolated_flat = griddata(
            points, values, pts_target, method=method, fill_value=np.nan
        )

    elif method == "idw":
        max_radius = kwargs.get("radius", 0.02)
        power = kwargs.get("power", 2.0)

        tree = get_cached_ckdtree(points)
        indices_list = tree.query_ball_point(pts_target, r=max_radius)

        interpolated_flat = np.full((pts_target.shape[0], *values.shape[1:]), np.nan)

        for i, indices in enumerate(indices_list):
            if not indices:
                continue

            neighbors_coords = points[indices]
            dists = np.linalg.norm(neighbors_coords - pts_target[i], axis=1)

            zero_dist = dists < 1e-12
            if np.any(
                zero_dist
            ):  # Case where target point is exactly on a source point
                interpolated_flat[i] = values[np.array(indices)[zero_dist][0]]
            else:
                weights = 1.0 / (dists**power)
                interpolated_flat[i] = _weighted_mean(weights, values[indices])
    elif method == "rbf":
        # Remove duplicate points which can cause issues for interpolation (especially for RBFInterpolator)
        # Mainly for radial meshes for seam where first and last columns are the same
        points_uniques, indices_uniques = np.unique(points, axis=0, return_index=True)
        points = points_uniques
        values = values[indices_uniques]

        kernel = kwargs.get("kernel", "thin_plate_spline")
        smoothing = kwargs.get("smoothing", 0.0)

        rbf = RBFInterpolator(points, values, kernel=kernel, smoothing=smoothing)
        interpolated_flat = rbf(pts_target)

    else:
        raise exceptions.GenericInternalError(
            f"Unsupported interpolation method: {method}"
        )

    return interpolated_flat.reshape(
        target_lon_mesh.shape if n_vars == 1 else (*target_lon_mesh.shape, n_vars)
    )
