import struct

import numpy as np

from src import exceptions
from src.utils.serialization import json_array


def _bounds(values):
    valid_numbers = values[np.isfinite(values)]
    if valid_numbers.size == 0:
        return {"min": None, "max": None}
    return {"min": float(valid_numbers.min()), "max": float(valid_numbers.max())}


def prepare_mesh_output(
    lons, lats, levels, vals_list, variables, mask_cropped, step_row, step_col
):
    """Triangulated mesh of the grid with the values of each variable of
    `variables` (`vals_list`, in the same order) on its vertices.

    With a single variable, `bounds` and `values` are those of the variable.
    With several variables, `values` maps each variable to its values and
    `variables` each variable to its bounds (as in the raw output). A vertex is
    kept when at least one of the variables has a value."""
    # Imported on demand: pyvista loads VTK, ~95 MB of memory per process
    import pyvista as pv

    if levels is None:
        levels = np.zeros_like(lons)

    lons_flat = np.ravel(lons, order="F")
    lats_flat = np.ravel(lats, order="F")
    levels_flat = np.ravel(levels, order="F")

    grid = pv.StructuredGrid()
    grid.points = np.column_stack((lons_flat, lats_flat, levels_flat))

    if lons.ndim == 2:
        grid.dimensions = [lons.shape[0], lons.shape[1], 1]
    elif lons.ndim == 3:
        grid.dimensions = [lons.shape[0], lons.shape[1], lons.shape[2]]
    else:
        grid.dimensions = [lons.shape[0], 1, 1]

    # Generic array names: the names of the variables may collide with pyvista's
    names = [f"values_{i}" for i in range(len(vals_list))]
    valid_mask = np.zeros(lons.size, dtype=bool)
    for name, vals in zip(names, vals_list, strict=True):
        vals_flat = np.ravel(vals, order="F")
        grid.point_data[name] = vals_flat
        valid_mask |= ~np.isnan(vals_flat)
    if mask_cropped is not None:
        valid_mask &= np.ravel(mask_cropped, order="F")

    grid.point_data["valid_mask"] = valid_mask.astype(np.uint8)

    try:
        thresholded = grid.threshold(0.5, scalars="valid_mask")
    except Exception as e:
        raise exceptions.GenericInternalError(str(e))

    if thresholded.n_points == 0 or thresholded.n_cells == 0:
        raise exceptions.NoDataInSelection()

    tri_grid = thresholded.triangulate()
    tri_grid = tri_grid.clean()

    vertices = tri_grid.points.flatten()
    cells = tri_grid.cells

    if tri_grid.n_cells > 0:
        cell_size = cells[0]
        indices = cells.reshape((-1, cell_size + 1))[:, 1:].flatten()
    else:
        indices = np.array([], dtype=int)

    values = {
        variable: tri_grid.point_data[name]
        for variable, name in zip(variables, names, strict=True)
    }

    out = {
        "resolution_factor": {"row": step_row, "col": step_col},
        # Kept as numpy arrays: serialized with src.utils.serialization.dumps
        # (NaN values are written as null)
        "vertices": json_array(vertices),
        "indices": json_array(indices),
    }
    if len(variables) == 1:
        single = values[variables[0]]
        out = {"bounds": _bounds(single), **out, "values": json_array(single)}
    else:
        out["variables"] = {
            variable: {"bounds": _bounds(vals)} for variable, vals in values.items()
        }
        out["values"] = {
            variable: json_array(vals) for variable, vals in values.items()
        }
    return out


def prepare_mesh_binary_output(mesh_data):
    vertices_array = np.array(mesh_data.get("vertices", []), dtype=np.float32)
    indices_array = np.array(mesh_data.get("indices", []), dtype=np.uint32)

    values_list = mesh_data.get("values", [])
    # np.array converts None to NaN for float types
    values_array = np.array(values_list, dtype=np.float32)

    vertices_buffer = vertices_array.tobytes()
    indices_buffer = indices_array.tobytes()
    values_buffer = values_array.tobytes()

    header = struct.pack(
        "3I", len(vertices_buffer), len(indices_buffer), len(values_buffer)
    )

    final_binary_payload = header + vertices_buffer + indices_buffer + values_buffer

    return final_binary_payload


def prepare_output(
    var_names,
    vals,
    lons,
    lats,
    levels=None,
    global_props=None,
    var_props=None,
    has_time_dimension=False,
    is_path=False,
    as_numpy=False,
):
    """Prepare coordinates and values of an output.

    With as_numpy=True, coordinates and numeric values are kept as numpy arrays
    (NaN included) instead of Python lists: the output must then be serialized
    with src.utils.serialization.dumps (NaN are written as null).
    """
    if global_props is None:
        global_props = {}
    if var_props is None:
        var_props = {}

    if isinstance(var_names, str):
        var_names = [var_names]
    if len(var_names) != len(vals):
        raise exceptions.GenericInternalError(
            "Length of var_names must match length of vals"
        )

    def flat(array):
        return json_array(array) if as_numpy else array.flatten().tolist()

    flat_lons = flat(lons)
    flat_lats = flat(lats)
    if levels is not None and isinstance(levels, (int, float)):
        levels = np.full_like(lons, levels)
    flat_levels = flat(levels) if levels is not None else None
    vals_dict = {}
    has_one_point = lons.size == 1 and lats.size == 1

    no_data = True
    out_vars_props = {}
    for i, var_name in enumerate(var_names):
        var_vals = np.asarray(vals[i]).flatten()
        if np.issubdtype(var_vals.dtype, np.number):
            valid_vals = var_vals[~np.isnan(var_vals)]
            if valid_vals.size == 0:
                continue
            no_data = False
            if not as_numpy:
                var_vals = np.where(np.isnan(var_vals), None, var_vals)
            bounds = {"min": float(valid_vals.min()), "max": float(valid_vals.max())}
        else:
            if var_vals.size == 0:
                continue

            cleaned = [
                None if isinstance(v, float) and np.isnan(v) else v for v in var_vals
            ]
            var_vals = np.array(cleaned, dtype=object)
            if all(v is None for v in cleaned):
                continue

            no_data = False
            bounds = None
        var_vals = (
            var_vals.reshape(vals[0].shape[0], -1) if has_time_dimension else var_vals
        )

        if is_path and len(var_vals) == 1:
            var_vals = var_vals[0]  # Unwrap single value for path mode

        vals_dict[var_name] = (
            json_array(var_vals, flatten=False) if as_numpy else var_vals.tolist()
        )
        out_vars_props[var_name] = var_props.get(var_name, {}).copy()
        if bounds is not None:
            out_vars_props[var_name]["bounds"] = bounds
    if no_data:
        raise exceptions.NoDataInSelection()

    return (
        flat_lons,
        flat_lats,
        flat_levels,
        vals_dict,
        global_props,
        out_vars_props,
        has_one_point,
    )


def _has_errors(errors) -> bool:
    """True if `errors` (an error code, None, or a possibly nested list of
    them) contains at least one error code."""
    if errors is None:
        return False
    if isinstance(errors, (list, tuple)):
        return any(_has_errors(e) for e in errors)
    return True


def prepare_raw_output(
    var_names,
    vals,
    lons,
    lats,
    levels=None,
    global_props=None,
    var_props=None,
    has_time_dimension=False,
    is_path=False,
    errors=None,
    as_numpy=False,
):
    """`errors`: optional list aligned with lons/lats: for points, one list per
    point with one error code (or None) per time; for a path, one error code
    (or None) per vertex. Added as an "errors" column only when at least one
    result has an error."""
    flat_lons, flat_lats, flat_levels, vals_dict, collection_props, out_props, _ = (
        prepare_output(
            var_names,
            vals,
            lons,
            lats,
            levels=levels,
            global_props=global_props,
            var_props=var_props,
            has_time_dimension=has_time_dimension,
            is_path=is_path,
            as_numpy=as_numpy,
        )
    )

    data = {
        "longitudes": flat_lons,
        "latitudes": flat_lats,
        "values": {**vals_dict},
    }
    if flat_levels is not None:
        data["levels"] = flat_levels
    if _has_errors(errors):
        data["errors"] = errors

    return {
        "shape": vals[0].shape[1:] if is_path else vals[0].shape,
        **collection_props,
        "variables": out_props,
        **data,
    }


def prepare_geojson_output(
    var_names,
    vals,
    lons,
    lats,
    levels=None,
    collection_props=None,
    var_props=None,
    has_time_dimension=False,
    is_path=False,
    line_string_props=None,
    errors=None,
):
    """`errors`: optional list aligned with lons/lats (see prepare_raw_output).
    Point features get `properties.errors` (one error code or None per time)
    when they have at least one error; the path LineString gets
    `properties.errors` with one error code or None per vertex."""
    (
        flat_lons,
        flat_lats,
        flat_levels,
        vals_dict,
        collection_props,
        out_props,
        has_one_point,
    ) = prepare_output(
        var_names,
        vals,
        lons,
        lats,
        levels=levels,
        global_props=collection_props,
        var_props=var_props,
        has_time_dimension=has_time_dimension,
        is_path=is_path,
    )

    # 1. Fast coordinates assembly
    if flat_levels is not None:
        coords = [
            [lon, lat, lvl] if lvl is not None and not np.isnan(lvl) else [lon, lat]
            for lon, lat, lvl in zip(flat_lons, flat_lats, flat_levels)
        ]
    else:
        coords = [[lon, lat] for lon, lat in zip(flat_lons, flat_lats)]

    # 2. Fast point-wise values restructuring
    point_values = {}
    for var_name, var_vals in vals_dict.items():
        if has_one_point and len(var_vals) > 1:
            # Time series or multiple values for a single point
            point_values[var_name] = [var_vals]
        elif has_time_dimension and not is_path:
            # Time series for multiple points (transpose matrix in C/fast python)
            point_values[var_name] = list(zip(*var_vals))
        else:
            # Spatial data or single scalar
            point_values[var_name] = var_vals

    var_names_list = list(point_values.keys())
    var_values_list = list(point_values.values())

    features = []
    if is_path:
        path_values = {}
        for var_name, p_vals in point_values.items():
            path_values[var_name] = [
                v if not isinstance(v, list) else v[0] for v in p_vals
            ]

        line_string_props = line_string_props or {}
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": coords,
                },
                "properties": {"id": 0, **path_values, **line_string_props},
            }
        )
        if _has_errors(errors):
            features[0]["properties"]["errors"] = errors
    else:
        # Create all Point features efficiently
        features = [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": coord,
                },
                "properties": {"id": i, **dict(zip(var_names_list, point_vals))},
            }
            for i, (coord, point_vals) in enumerate(zip(coords, zip(*var_values_list)))
        ]
        if _has_errors(errors):
            for feature, point_errors in zip(features, errors):
                if _has_errors(point_errors):
                    feature["properties"]["errors"] = point_errors

    return {
        "type": "FeatureCollection",
        "properties": {**collection_props, "variables": out_props},
        "features": features,
    }


def prepare_spatial_reduce_output(
    variables,
    reduced_list,
    global_props,
    var_props=None,
    format="raw",
    geometry=None,
):
    """Output of a spatially reduced extraction: one value per time step (or a
    single value) per variable of `variables` (`reduced_list`, in the same
    order), null where no point had a value.

    - raw: `values` holds the value(s) of each variable, `shape` is [] or [n_times],
    - geojson: a single Feature whose geometry is the selection (polygon,
      bounding box, or null for the whole grid).
    """
    if isinstance(variables, str):
        variables, reduced_list = [variables], [reduced_list]
    out_props, out_values = {}, {}
    for variable, reduced in zip(variables, reduced_list, strict=True):
        reduced = np.asarray(reduced, dtype=float)
        out_values[variable] = np.where(np.isnan(reduced), None, reduced).tolist()
        valid = reduced[~np.isnan(reduced)]
        props = dict((var_props or {}).get(variable, {}))
        if valid.size:
            props["bounds"] = {"min": float(valid.min()), "max": float(valid.max())}
        out_props[variable] = props

    if format == "geojson":
        return {
            "type": "FeatureCollection",
            "properties": {**global_props, "variables": out_props},
            "features": [
                {
                    "type": "Feature",
                    "geometry": geometry,
                    "properties": {"id": 0, **out_values},
                }
            ],
        }
    return {
        "shape": list(np.shape(reduced_list[0])),
        **global_props,
        "variables": out_props,
        "values": out_values,
    }


def prepare_series_output(
    var_names,
    group_data,
    lons,
    lats,
    levels=None,
    times=None,
    var_props=None,
    format="raw",
    errors=None,
):
    """Build the response for the "series" probe mode: each requested point
    keeps its own (possibly different-length, differently-timed) list of
    times and values, instead of being folded into a shared (time, point)
    grid or a single connected trajectory.
    """
    if isinstance(var_names, str):
        var_names = [var_names]
    var_props = var_props or {}

    n_points = len(lons)
    out_vars_props = {}
    cleaned_group_data = {}
    no_data = True

    for var_name in var_names:
        series = group_data.get(var_name, [[] for _ in range(n_points)])
        cleaned_series = []
        all_valid = []
        for vals in series:
            cleaned = [
                None if isinstance(v, float) and np.isnan(v) else v for v in vals
            ]
            cleaned_series.append(cleaned)
            all_valid.extend(v for v in cleaned if v is not None)
        cleaned_group_data[var_name] = cleaned_series

        props = var_props.get(var_name, {}).copy()
        if all_valid:
            no_data = False
            props["bounds"] = {
                "min": float(min(all_valid)),
                "max": float(max(all_valid)),
            }
        out_vars_props[var_name] = props

    if no_data:
        raise exceptions.NoDataInSelection()

    def _level_coord(i):
        if levels is None:
            return None
        lvl = levels[i]
        if lvl is None or (isinstance(lvl, float) and np.isnan(lvl)):
            return None
        return lvl

    if format == "geojson":
        features = []
        for i in range(n_points):
            coords = [lons[i], lats[i]]
            lvl = _level_coord(i)
            if lvl is not None:
                coords.append(lvl)
            props = {"id": i}
            if times is not None:
                props["times"] = times[i]
            for var_name in var_names:
                props[var_name] = cleaned_group_data[var_name][i]
            if errors is not None and _has_errors(errors[i]):
                props["errors"] = errors[i]
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": coords},
                    "properties": props,
                }
            )
        return {
            "type": "FeatureCollection",
            "properties": {"variables": out_vars_props},
            "features": features,
        }

    points_out = []
    for i in range(n_points):
        entry = {"lon": lons[i], "lat": lats[i]}
        if levels is not None:
            entry["level"] = levels[i]
        if times is not None:
            entry["times"] = times[i]
        entry["values"] = {
            var_name: cleaned_group_data[var_name][i] for var_name in var_names
        }
        if errors is not None and _has_errors(errors[i]):
            entry["errors"] = errors[i]
        points_out.append(entry)

    return {"variables": out_vars_props, "points": points_out}
