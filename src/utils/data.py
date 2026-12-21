import numpy as np
import pandas as pd
import xarray as xr
from loguru import logger as log

from src import exceptions
from src.processing.contexts import MultiTimeRange, TimeRange

ATTRS_KEY = "ATTRS."
ATTRIBUTES_KEY = "ATTRIBUTES."


# Ensure xindex is set for a variable in the dataset
def set_xindex(dataset, var_name):
    if var_name not in dataset.xindexes:
        if dataset[var_name].ndim == 1:
            dataset = dataset.set_xindex(var_name)
        else:
            raise exceptions.BadConfigurationVariable(
                f"Variable '{var_name}' has more than 1 dimension, cannot set xindex."
            )
    return dataset


# Check if a variable is monotonic
def is_monotonic_var(dataset, var_name):
    try:
        # When indexes are created, monotonicity is already checked
        # and stored in the index object, so we can use it directly.
        if var_name in dataset.indexes:
            idx = dataset.indexes[var_name]

            if idx.is_monotonic_increasing:
                return True, "increasing"
            elif idx.is_monotonic_decreasing:
                return True, "decreasing"
            else:
                return False, None

        data = dataset[var_name]
        if len(data.dims) != 1:
            return False, None

        # Do not use .values to avoid loading the entire data into memory for large datasets
        diffs = np.diff(data.data)

        is_increasing = bool(np.all(diffs >= 0))
        is_decreasing = bool(np.all(diffs <= 0))

        if is_increasing:
            return True, "increasing"
        elif is_decreasing:
            return True, "decreasing"
        else:
            return False, None

    except KeyError:
        return False, None
    except Exception:
        return False, None


def is_monotonic_var_increasing(dataset, var_name):
    is_monotonic, direction = is_monotonic_var(dataset, var_name)
    return is_monotonic and direction == "increasing"


def is_monotonic_var_decreasing(dataset, var_name):
    is_monotonic, direction = is_monotonic_var(dataset, var_name)
    return is_monotonic and direction == "decreasing"


# Get dimensions and coordinates that must be provided for a selection, and not already defined
def get_required_dims_and_coords(
    dataset,
    variables,
    fixed_coords,
    fixed_dims,
    request,
    interp_vars=None,
    optional_coords=None,
    optional_dims=None,
    coords_keep_dims=None,
    as_dims=None,
    greedy=True,
):
    if interp_vars is None:
        interp_vars = []
    if optional_coords is None:
        optional_coords = []
    if optional_dims is None:
        optional_dims = []
    if coords_keep_dims is None:
        coords_keep_dims = []
    if as_dims is None:
        as_dims = []

    if greedy:
        for key, value in request.query_params.items():
            if key in dataset.coords and key not in as_dims and key not in fixed_coords:
                fixed_coords[key] = value
            elif key in dataset.dims and key not in fixed_dims:
                try:
                    fixed_dims[key] = int(value)
                except ValueError:
                    pass

    if optional_coords == "*" or optional_dims == "*":
        return fixed_coords, fixed_dims

    # Expand optional dimensions from optional coordinates
    optional_coords_list = (
        optional_coords if isinstance(optional_coords, list) else [optional_coords]
    )
    for coord in optional_coords_list:
        if coord in dataset:
            for dim in dataset[coord].dims:
                if dim not in optional_dims:
                    optional_dims.append(dim)
    # Identify missing dimensions
    missing_dims = {}
    variables_list = variables if isinstance(variables, list) else [variables]

    for variable in variables_list:
        if variable not in dataset:
            continue
        for dim in dataset[variable].dims:
            if dim in fixed_dims or dim in optional_dims:
                continue

            # Check if any coordinate for this dimension is provided
            assigned_coords = [
                coord
                for coord in dataset.coords
                if dim in dataset[coord].dims and coord not in as_dims
            ]

            is_satisfied = any(
                coord in fixed_coords
                or coord in optional_coords
                or coord in interp_vars
                for coord in assigned_coords
            )

            if not is_satisfied:
                missing_dims[dim] = assigned_coords
    if missing_dims:
        raise exceptions.MissingDimensionsOrCoordinates(missing_dims)

    # Convert coords_keep_dims coordinates to list if they are in fixed_coords, so that they are not squeezed during selection
    # This allows to keep the dimension of these coordinates even if only one value is selected
    # example: longitude or latitude value is fixed for an extract => we want to keep the longitude and latitude dimensions in the output, even if only one value is selected for each of them
    dims_to_keep = set()
    for coord in coords_keep_dims:
        dims_to_keep.update(dataset[coord].dims)
        if coord in fixed_coords:
            fixed_coords[coord] = [fixed_coords[coord]]
    for dim in dims_to_keep:
        if dim in fixed_dims:
            fixed_dims[dim] = [fixed_dims[dim]]

    return fixed_coords, fixed_dims


def get_bounded_time(
    dataset, time_var, time_range: TimeRange | MultiTimeRange
) -> TimeRange | MultiTimeRange:
    if time_var not in dataset or not is_monotonic_var(dataset, time_var)[0]:
        raise exceptions.GenericInternalError(
            f"Time variable '{time_var}' not found or not monotonic in dataset."
        )

    time_data = dataset[time_var].values
    min_time = time_data[0]
    max_time = time_data[-1]

    def bound_value(t_val: str | None) -> str | None:
        if t_val is None:
            return None

        try:
            t_arr = np.array(t_val, dtype=time_data.dtype)
            clipped = np.clip(t_arr, min_time, max_time)

            if np.issubdtype(time_data.dtype, np.datetime64):
                return pd.Timestamp(clipped).isoformat()
            else:
                return str(clipped)

        except Exception:
            raise exceptions.GenericInternalError(
                f"Unable to convert time value '{t_val}' to the correct type."
            )

    if isinstance(time_range, MultiTimeRange):
        bounded_ranges = []
        for tr in time_range.ranges:
            bounded_start = bound_value(tr.start)
            bounded_end = bound_value(tr.end)
            bounded_ranges.append(
                TimeRange(
                    start=bounded_start,
                    end=bounded_end,
                    has_time_range=tr.has_time_range,
                    is_out_of_bounds=tr.is_out_of_bounds,
                )
            )
        return MultiTimeRange(ranges=bounded_ranges)
    else:
        bounded_start = bound_value(time_range.start)
        bounded_end = bound_value(time_range.end)
        return TimeRange(
            start=bounded_start,
            end=bounded_end,
            has_time_range=time_range.has_time_range,
            is_out_of_bounds=time_range.is_out_of_bounds,
        )


def is_time_out_of_bounds_data(
    dataset, time_var, time_range: TimeRange | MultiTimeRange
) -> dict:
    """
    Check whether a requested time (or time range) falls entirely outside the
    time extent of the dataset.

    Side effect: sets `is_out_of_bounds` on the given TimeRange, or on each
    sub-range of a MultiTimeRange, so callers can then handle them separately
    (see MultiTimeRange.get_out_of_bounds_ranges / get_in_bounds_ranges).

    - Single time value: out of bounds if it is before the first or after the last time.
    - Time range: out of bounds if it does not overlap the dataset time extent
      (a None start/end is treated as unbounded on that side).
    - MultiTimeRange: returns True only if every sub-range is out of bounds.
    """
    if time_var not in dataset or not is_monotonic_var(dataset, time_var)[0]:
        raise exceptions.GenericInternalError(
            f"Time variable '{time_var}' not found or not monotonic in dataset."
        )

    time_data = dataset[time_var].values
    if time_data.size == 0:
        ranges = (
            time_range.ranges
            if isinstance(time_range, MultiTimeRange)
            else [time_range]
        )
        for tr in ranges:
            tr.is_out_of_bounds = True
        return True

    # Handle both increasing and decreasing time axes
    min_time, max_time = sorted((time_data[0], time_data[-1]))

    min_time_str = (
        pd.Timestamp(min_time).isoformat()
        if np.issubdtype(time_data.dtype, np.datetime64)
        else str(min_time)
    )
    max_time_str = (
        pd.Timestamp(max_time).isoformat()
        if np.issubdtype(time_data.dtype, np.datetime64)
        else str(max_time)
    )

    try:
        return {
            "out_of_bounds": time_range.validate(min_time, max_time, time_data.dtype),
            "min_time": min_time_str,
            "max_time": max_time_str,
            "time": time_range_to_string(time_range),
        }
    except Exception as e:
        raise exceptions.GenericInternalError(
            f"Unable to convert time value(s) of '{time_range}' to the correct type."
        ) from e


def is_time_out_of_bounds(
    dataset, time_var, time_range: TimeRange | MultiTimeRange
) -> bool:
    return is_time_out_of_bounds_data(dataset, time_var, time_range)["out_of_bounds"]


def time_range_to_string(time_range: TimeRange | MultiTimeRange) -> str:
    if isinstance(time_range, MultiTimeRange):
        return ",".join(
            [
                f"{tr.start}/{tr.end}" if tr.has_time_range else f"{tr.start}"
                for tr in time_range.ranges
            ]
        )
    else:
        return (
            f"{time_range.start}/{time_range.end}"
            if time_range.has_time_range
            else f"{time_range.start}"
        )


def get_times_in_range(dataset, time_var, time_range: TimeRange | MultiTimeRange):
    if time_var not in dataset:
        return []

    if isinstance(time_range, MultiTimeRange):
        all_times = []
        for tr in time_range.ranges:
            all_times.extend(get_times_in_range(dataset, time_var, tr))

        # Deduplicate and sort
        if not all_times:
            return []

        time_data = np.unique(np.array(all_times, dtype=dataset[time_var].dtype))
        if np.issubdtype(time_data.dtype, np.datetime64):
            return [str(np.datetime_as_string(t)) for t in time_data]
        else:
            return time_data.tolist()

    if time_range.start is None and not time_range.has_time_range:
        time_data = dataset[time_var].values
    elif not time_range.has_time_range:
        return [time_range.start]
    else:
        try:
            sliced_data = dataset[time_var].sel({time_var: time_range.get_indexer()})
            time_data = sliced_data.values
        except KeyError:
            return []

    time_data = np.atleast_1d(time_data)

    if np.issubdtype(time_data.dtype, np.datetime64):
        return [str(np.datetime_as_string(t)) for t in time_data]
    else:
        return time_data.tolist()


# Smart selection on a dataset variable with coordinates and dimensions
def _coord_as_float(values):
    """Values of a coordinate as float64 (datetimes as nanoseconds)."""
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.datetime64):
        values = values.astype("datetime64[ns]")
        floats = values.astype("int64").astype(np.float64)
        floats[np.isnat(values)] = np.nan
        return floats
    if np.issubdtype(values.dtype, np.timedelta64):
        values = values.astype("timedelta64[ns]")
        floats = values.astype("int64").astype(np.float64)
        floats[np.isnat(values)] = np.nan
        return floats
    if np.issubdtype(values.dtype, np.number):
        return values.astype(np.float64)
    return None


def _sel_pointwise_linear(
    dataset,
    variable,
    fixed_coords,
    fixed_dims,
    interp_vars,
    interp_method,
    interp_methods,
    interp_config,
):
    """Pointwise selection with linear interpolation, or None if it does not apply.

    When every coordinate value is an array along a new sample dimension (e.g.
    one (lon, lat, time) sample per probe and time step), the generic path of
    sel() selects first the nearest values (e.g. the time steps), which gives
    the whole interpolated dimensions (e.g. a whole map) for every sample,
    then interpolates them: with many samples, it processes far more data than
    needed. Here, the 2 neighbors of each sample along each interpolated
    dimension are selected at once with the nearest values (vectorized
    indexing reads only these values), then weighted. Values outside the
    coordinates are NaN, and a NaN neighbor gives NaN, as with interp().
    """
    if not interp_vars or interp_config or variable not in dataset:
        return None
    da_var = dataset[variable]

    sample_dim = None
    linear_vars, nearest_vars = [], []
    # Dimension indexed by each coordinate (e.g. the 'datetimes' coordinate of
    # the 'step' dimension), and the values of the coordinate along it
    coord_dims, coord_values = {}, {}
    for var, val in fixed_coords.items():
        if not isinstance(val, xr.DataArray) or val.ndim != 1:
            return None
        if sample_dim is None:
            sample_dim = val.dims[0]
        if val.dims[0] != sample_dim or sample_dim in dataset.dims:
            return None
        # Only 1D coordinates of a dimension of the variable, one per dimension
        if var not in dataset.coords or dataset[var].ndim != 1:
            return None
        dim = dataset[var].dims[0]
        if dim not in da_var.dims or dim in coord_dims.values():
            return None
        coord_dims[var] = dim
        coord_values[var] = pd.Index(dataset[var].values)
        method = interp_methods.get(var, interp_method) if var in interp_vars else "nearest"
        if method == "linear":
            linear_vars.append(var)
        elif method == "nearest":
            nearest_vars.append(var)
        else:
            return None
    if not linear_vars:
        return None
    for dim, val in fixed_dims.items():
        if dim in coord_dims.values() or dim not in da_var.dims:
            return None
        if isinstance(val, xr.DataArray) and val.dims != (sample_dim,):
            return None
        if not isinstance(val, (xr.DataArray, int, np.integer)):
            return None

    indexers = dict(fixed_dims)
    for var in nearest_vars:
        index = coord_values[var]
        if not (index.is_monotonic_increasing or index.is_monotonic_decreasing):
            return None
        try:
            positions = index.get_indexer(fixed_coords[var].values, method="nearest")
        except (TypeError, ValueError):
            return None
        if (positions < 0).any():
            return None
        indexers[coord_dims[var]] = xr.DataArray(positions, dims=[sample_dim])

    weights = []
    for var in linear_vars:
        index = coord_values[var]
        coord = _coord_as_float(index.values)
        target = _coord_as_float(fixed_coords[var].values)
        if coord is None or target is None or coord.size < 2 or np.isnan(coord).any():
            return None
        if index.is_monotonic_increasing:
            order = np.arange(coord.size)
        elif index.is_monotonic_decreasing:
            order = np.arange(coord.size)[::-1]
        else:
            return None
        sorted_coord = coord[order]
        lower = np.clip(np.searchsorted(sorted_coord, target, side="right") - 1, 0, coord.size - 2)
        x0, x1 = sorted_coord[lower], sorted_coord[lower + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            fraction = (target - x0) / (x1 - x0)
        # Outside the coordinates (or a NaN target): NaN, as with interp()
        outside = np.isnan(target) | (target < sorted_coord[0]) | (target > sorted_coord[-1])
        fraction[outside] = np.nan
        neighbor_dim = f"__neighbor_{var}"
        indexers[coord_dims[var]] = xr.DataArray(
            np.stack([order[lower], order[lower + 1]], axis=1),
            dims=[sample_dim, neighbor_dim],
        )
        weights.append(
            xr.DataArray(
                np.stack([1 - fraction, fraction], axis=1),
                dims=[sample_dim, neighbor_dim],
            )
        )

    try:
        data = da_var.isel(indexers)
    except (IndexError, ValueError) as e:
        raise exceptions.BadSelection(f"Data selection failed: {e}") from e

    original_dtype = data.dtype
    result = data.astype(np.float64) if np.issubdtype(original_dtype, np.number) else data
    for weight in weights:
        neighbor_dim = weight.dims[1]
        # skipna=False: a NaN neighbor gives NaN, even with a zero weight
        result = (result * weight).sum(dim=neighbor_dim, skipna=False)
    if np.issubdtype(original_dtype, np.floating):
        result = result.astype(original_dtype)

    # Coordinates of the samples, as returned by interp()
    result = result.drop_vars(
        [c for c in result.coords if c in fixed_coords], errors="ignore"
    )
    return result.assign_coords({var: fixed_coords[var] for var in fixed_coords})


def _narrow_scalar_linear(
    dataset,
    variable,
    fixed_coords,
    interp_vars,
    interp_method,
    interp_methods,
    interp_config,
):
    """Keep only the grid nodes needed by the linear interpolation of scalars.

    Before interpolating, xarray keeps a window of 4 nodes around the target
    (from 2 before to 1 after its nearest node, see xarray's _localize), and
    reads them all even when the target is exactly on a node. When each node
    is its own chunk (e.g. one level per chunk), that is 4 chunks to read and
    decompress where 1 or 2 are enough. For each scalar target of a linear
    interpolation along a dimension of the variable:
      - exactly on a node: that node is selected and the interpolation along
        this dimension is skipped (the interpolated value is the node value);
      - between two nodes: only these two nodes are kept for the interpolation.
    Targets outside the coordinates are left to the interpolation (NaN).
    Returns the dataset, fixed coordinates and interpolated variables to use.
    """
    if interp_config or variable not in dataset:
        return dataset, fixed_coords, interp_vars
    variable_dims = dataset[variable].dims
    fixed_coords = dict(fixed_coords)
    remaining_interp_vars = list(interp_vars)
    for var in interp_vars:
        value = fixed_coords.get(var)
        if (
            value is None
            or isinstance(value, (slice, xr.DataArray))
            or np.ndim(value) != 0
            or interp_methods.get(var, interp_method) != "linear"
            # The interpolated variables that are 1-D coordinates were swapped
            # to dimensions by sel()
            or var not in dataset.dims
            or var not in variable_dims
        ):
            continue
        coord = _coord_as_float(dataset[var].values)
        target = _coord_as_float(np.atleast_1d(value))
        if coord is None or target is None or coord.size < 2 or np.isnan(coord).any():
            continue
        target = target[0]
        # Exact match in the coordinate's own type (sel() converted the target
        # to it): as float64 nanoseconds, datetimes less than 256 ns apart
        # would be equal. No tolerance: when the target is not exactly a node,
        # interpolating between its two neighbors gives the expected value.
        exact = np.flatnonzero(dataset[var].values == np.asarray(value))
        if exact.size == 1:
            dataset = dataset.isel({var: int(exact[0])})
            del fixed_coords[var]
            remaining_interp_vars.remove(var)
            continue
        if np.all(np.diff(coord) > 0):
            lower = np.searchsorted(coord, target, side="right") - 1
            nodes = (lower, lower + 1)
        elif np.all(np.diff(coord) < 0):
            reversed_coord = coord[::-1]
            lower = np.searchsorted(reversed_coord, target, side="right") - 1
            nodes = (coord.size - 2 - lower, coord.size - 1 - lower)
        else:
            continue
        if np.isnan(target) or not (0 <= lower < coord.size - 1):
            continue  # Outside the coordinates
        dataset = dataset.isel({var: slice(nodes[0], nodes[1] + 1)})
    return dataset, fixed_coords, remaining_interp_vars


def sel(
    dataset,
    variable,
    fixed_coords,
    fixed_dims,
    interp_vars=None,
    interp_method="nearest",
    interp_methods=None,  # Use when different interpolation methods are needed for different variables
    interp_config=None,
):
    interp_vars = interp_vars or []
    interp_config = interp_config or {}
    interp_methods = interp_methods or {}

    fixed_coords = fixed_coords.copy()

    for var in interp_vars:
        if (
            var in dataset.coords
            and var not in dataset.dims
            and len(dataset[var].dims) == 1
        ):
            current_dim = dataset[var].dims[0]
            dataset = dataset.swap_dims({current_dim: var})

    # Ensure xindexes are set for all fixed coords
    for coord in fixed_coords:
        try:
            dataset = set_xindex(dataset, coord)
        except exceptions.BadConfigurationVariable as e:
            raise exceptions.VariableCannotBeUsedForSelection(coord) from e

    # Convert coords values to target dtype
    for var, val in fixed_coords.items():
        # Avoid to convert slice, xr.DataArray, or ndarray with the same dtype as the dataset variable
        if (
            not isinstance(val, slice)
            and not isinstance(val, xr.DataArray)
            and not (isinstance(val, np.ndarray) and val.dtype == dataset[var].dtype)
        ):
            fixed_coords[var] = np.array(val, dtype=dataset[var].dtype)

    # Pointwise linear interpolation (e.g. probes): only the neighbors of each
    # sample are read, instead of the whole interpolated dimensions
    fast_result = _sel_pointwise_linear(
        dataset,
        variable,
        fixed_coords,
        fixed_dims,
        interp_vars,
        interp_method,
        interp_methods,
        interp_config,
    )
    if fast_result is not None:
        return fast_result

    # Scalar linear interpolation (e.g. a level of an extract): only the grid
    # nodes it needs are kept, instead of the window read by xarray
    dataset, fixed_coords, interp_vars = _narrow_scalar_linear(
        dataset,
        variable,
        fixed_coords,
        interp_vars,
        interp_method,
        interp_methods,
        interp_config,
    )

    # Only monotonic variables can be used with sel(method='nearest')
    # so we need to separate variables
    monotonic_fixed_vars = {}
    non_monotonic_fixed_vars = {}

    for var, val in fixed_coords.items():
        is_monotonic, _ = is_monotonic_var(dataset, var)
        is_slice = isinstance(val, slice)

        if var in interp_vars:
            method = interp_methods.get(var, interp_method)
            if method == "nearest":
                if is_monotonic and not is_slice:
                    monotonic_fixed_vars[var] = val
                else:
                    non_monotonic_fixed_vars[var] = val
        else:
            if is_monotonic and not is_slice:
                monotonic_fixed_vars[var] = val
            else:
                non_monotonic_fixed_vars[var] = val

    try:
        data = (
            dataset.sel(monotonic_fixed_vars, method="nearest")
            .sel(non_monotonic_fixed_vars)
            .isel(fixed_dims)[variable]
        )
    except ValueError as e:
        raise exceptions.BadSelection(
            f"Data selection failed (ValueError). Check query params: {e}"
        ) from e
    except IndexError as e:
        raise exceptions.BadSelection(f"Data selection failed (IndexError): {e}") from e
    except pd.errors.InvalidIndexError as e:
        raise exceptions.BadSelection(
            f"Data selection failed (InvalidIndexError). This error may occur when a dataset is still being uploaded. Check query params: {e}"
        ) from e
    except Exception as e:
        raise exceptions.GenericInternalError(f"Data selection failed: {e}") from e

    # Interpolate if needed
    if interp_vars:
        interpolated_vars = {
            var: fixed_coords[var] for var in interp_vars if var in fixed_coords
        }

        if interpolated_vars:
            method_groups = {}
            for var, value in interpolated_vars.items():
                method = interp_methods.get(var, interp_method)
                method_groups.setdefault(method, {})[var] = value

            valid_methods = {
                "linear",
                "zero",
                "slinear",
                "quadratic",
                "cubic",
                "quintic",
                "polynomial",
                "pchip",
                "barycentric",
                "krogh",
                "akima",
                "makima",
            }

            # Before interpolation, record positions that are entirely NaN along
            # each interpolated dimension. These correspond to points that did not
            # exist in the dataset before a given time (e.g. added via
            # combine_at_time). After interpolation the NaN mask must be restored
            # for those positions so they are not coerced to 0 by scipy.
            nan_masks = {}
            for dim in interpolated_vars:
                if dim in data.dims:
                    nan_masks[dim] = data.isnull().all(dim=dim)

            for method, vars_to_interp in method_groups.items():
                if method == "nearest":
                    continue

                if method not in valid_methods:
                    log.warning(
                        f"[Kazarr] Unsupported interpolation method: {method}. Falling back to linear."
                    )
                    method = "linear"

                # Interpolate in float64: with dask, xarray computes linear
                # interpolation in the source dtype (float32), which can be
                # off by one ULP even exactly on a grid node.
                original_dtype = None
                if np.issubdtype(data.dtype, np.floating) and data.dtype.itemsize < 8:
                    # Save original dtype to re-apply after interpolation
                    original_dtype = data.dtype
                    data = data.astype(np.float64)

                all_increasing = all(
                    is_monotonic_var_increasing(data, var)
                    for var in vars_to_interp
                    if var in data.coords and data[var].size > 1
                )

                try:
                    data = data.interp(
                        vars_to_interp,
                        method=method,
                        assume_sorted=all_increasing,
                        **interp_config,
                    )
                except ValueError as e:
                    raise exceptions.BadSelection("Data interpolation failed.") from e

                # Re-apply original dtype if it was float32
                if original_dtype is not None:
                    data = data.astype(original_dtype)

            # Re-apply NaN for positions that were fully null before interpolation.
            # This ensures that a point added after a certain date keeps NaN
            # (not 0) for all timesteps before its creation.
            for dim, mask in nan_masks.items():
                if dim in data.dims and mask.any():
                    data = data.where(~mask)

    return data


# Deep get from nested dict (mimic lodash get)
def dget(d, key, default=None):
    keys = key.split(".")
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return default.copy() if isinstance(default, dict) else default
    if d is None:
        return default.copy() if isinstance(default, dict) else default
    return d


# Deep get multiple keys from nested dict
def dgets(d, keys, default=None):
    values = []
    for key in keys if isinstance(keys, list) else [keys]:
        values.append(dget(d, key, default=default))
    return tuple(values)


def get_dataset_level_vars(dataset, config):
    level_var = dget(config, "variables.level")
    if level_var is not None and (
        level_var.startswith((ATTRS_KEY, ATTRIBUTES_KEY))
    ):
        level_var_name = level_var.replace(ATTRS_KEY, "").replace(ATTRIBUTES_KEY, "")
        level_vars = {}
        for var in dataset.data_vars:
            if level_var_name in dataset[var].attrs:
                target_level_var = dataset[var].attrs[level_var_name]
                if target_level_var not in level_vars:
                    level_vars[target_level_var] = [var]
                else:
                    level_vars[target_level_var].append(var)
        if len(level_vars) == 0:
            return None
        elif len(level_vars) == 1:
            return next(iter(level_vars.keys())) # Get first key
        return level_vars
    return level_var


def get_level_var(dataset, config, variable):
    level_var = dget(config, "variables.level")
    if level_var is not None and (level_var.startswith((ATTRS_KEY, ATTRIBUTES_KEY))):
        level_var = dataset[variable].attrs.get(
            level_var.replace(ATTRS_KEY, "").replace(ATTRIBUTES_KEY, ""), None
        )
    return level_var


def parse_query_dict(query_string):
    # Check if string match key:value pairs separated by commas
    if not all(":" in part for part in query_string.split(",")):
        raise exceptions.GenericInternalError(
            "Invalid interpolation query format. Expected format: 'key1:value1,key2:value2,...'"
        )

    def cast_value(value):
        for cast in (int, float):
            try:
                return cast(value)
            except ValueError:
                continue
        return value

    params = {}
    for part in query_string.split(","):
        if ":" in part:
            key, value = part.split(":", 1)
            key = key.strip()
            value = value.strip()
            if not key or not value:
                raise exceptions.GenericInternalError(
                    "Invalid interpolation query format. Expected format: 'key1:value1,key2:value2,...'"
                )
            params[key] = cast_value(value)
    return params


def get_aliased_variable(dataset, variable, config):
    if variable not in dataset:
        # Check if variable can be aliased to lat/lon/level/time variables
        aliased_var = None
        if variable in dget(config, "variables", {}):
            aliased_var = dget(config, f"variables.{variable}")
        elif variable == 'latitude':
            aliased_var = dget(config, "variables.lat")
        elif variable == 'longitude':
            aliased_var = dget(config, "variables.lon")
        if aliased_var is not None and aliased_var in dataset:
            return aliased_var

    return variable
