"""Reductions of the extracted values along time or space."""

import warnings

import dask
import dask.array as dask_array
import numpy as np
import xarray as xr

from src import exceptions
from src.processing.contexts import TimeRange
from src.utils.data import get_times_in_range


def prepare_time_reduce(
    dataset,
    time_var,
    time_range: TimeRange | None,
    method: str,
    time_values: list | None = None,
) -> list:
    """Validate a time reduction request and return the time values it uses.

    - 'delta': the first and last dataset time steps inside the range.
    - other methods: every dataset time step inside the range.
    """
    if (
        time_range is None
        or not time_range.has_time_range
        or time_var is None
        or time_var not in dataset
    ):
        raise exceptions.TimeReduceRequiresTimeRange(method)

    if time_values is None:
        time_values = get_times_in_range(dataset, time_var, time_range)

    if method != "delta":
        if len(time_values) == 0:
            raise exceptions.TimeReduceNotEnoughSteps(method, time_values)
        return list(time_values)

    bounds = [time_values[0], time_values[-1]] if time_values else []

    if len(bounds) < 2 or any(b is None for b in bounds):
        raise exceptions.TimeReduceNotEnoughSteps(method, bounds)
    bounds_arr = np.array(bounds, dtype=dataset[time_var].dtype)
    if bounds_arr[0] == bounds_arr[1]:
        raise exceptions.TimeReduceNotEnoughSteps(method, [str(bounds[0])])
    return bounds


def get_time_dim(da: xr.DataArray, dataset, time_var) -> str | None:
    """Return the name of the dimension carrying `time_var` in `da`, if any.
    The time variable may be a dimension itself, or a coordinate defined on
    another dimension (e.g. 'valid_time' on 'step' for GRIB datasets)."""
    if time_var in da.dims:
        return time_var
    if time_var in da.coords and da[time_var].ndim == 1:
        return da[time_var].dims[0]
    if time_var in dataset and dataset[time_var].ndim == 1:
        dim = dataset[time_var].dims[0]
        if dim in da.dims:
            return dim
    return None


def reduce_time(da: xr.DataArray, dataset, time_var, method: str) -> xr.DataArray:
    """Collapse the time dimension of `da` with the given method."""
    time_dim = get_time_dim(da, dataset, time_var)
    if time_dim is None:
        # Time was already collapsed by the selection (single step).
        if method == "delta":
            raise exceptions.TimeReduceNotEnoughSteps(method, [])
        return da

    if method == "delta":
        if da.sizes[time_dim] < 2:
            raise exceptions.TimeReduceNotEnoughSteps(method, [])
        start = da.isel({time_dim: 0})
        end = da.isel({time_dim: -1})
        # Null values are ignored: when only one of the two bounds is null,
        # the other one is returned as is (NaN only when both are null).
        reduced = xr.where(
            start.isnull(),
            end,
            xr.where(end.isnull(), start, end - start),
            keep_attrs=True,
        )
    elif method == "sum":
        # min_count=1 keeps NaN where every step is NaN (instead of 0)
        reduced = da.sum(dim=time_dim, skipna=True, min_count=1)
    else:
        reduced = getattr(da, method)(dim=time_dim, skipna=True)

    # Drop the now scalar time coordinates so they don't leak into later steps
    scalar_time_coords = [
        c
        for c in reduced.coords
        if c not in reduced.dims and c in da.coords and time_dim in da[c].dims
    ]
    return reduced.drop_vars(scalar_time_coords, errors="ignore")


def reduce_space(
    vals: np.ndarray, method: str, has_time_dimension: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse the spatial (and level) axes of `vals` with the given method,
    ignoring null values. Returns the reduced values (one per time step with a
    time dimension, a scalar otherwise) and the number of values used.

    `vals` may be a dask array: the reduction is then computed chunk by chunk,
    the values never being all in memory at once."""
    axes = tuple(range(1 if has_time_dimension else 0, vals.ndim))
    xp = dask_array if isinstance(vals, dask_array.Array) else np
    counts = xp.isfinite(vals).sum(axis=axes)
    with warnings.catch_warnings():
        # All-null time steps: NaN, without the "All-NaN slice" warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        reduced = getattr(xp, f"nan{method}")(vals, axis=axes)
        if xp is dask_array:
            reduced, counts = dask.compute(reduced, counts)
    reduced = np.where(counts > 0, reduced, np.nan)
    return np.asarray(reduced), np.asarray(counts)

