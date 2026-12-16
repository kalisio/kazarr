"""Isolines of a variable, as a pipeline of steps sharing a context (see
pipeline.py and common.py)."""

import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr
from fastapi import Request

from src import exceptions
from src.processing import bbox
from src.processing.contexts import BBoxContext, TimeRange
from src.processing.isoline import (
    ThresholdRange,
    format_isoline_geojson,
    format_isoline_raw,
    generate_isolines,
    resolve_thresholds,
)
from src.schemas.config import ExtractionConfig
from src.services import common
from src.services.common import (
    LAT_VARIABLE_KEY,
    LON_VARIABLE_KEY,
    TIME_VARIABLE_KEY,
    ServiceContext,
    check_variables_exist,
    missing_lonlat,
    select_time,
)
from src.services.pipeline import run_pipeline, step
from src.utils.data import (
    dget,
    dgets,
    get_level_var,
    get_required_dims_and_coords,
    sel,
)
from src.utils.logging import StepLoggerAndAborter
from src.utils.requests import get_from_query

# Number of grid cells added around the bounding box, so that isolines reach its edges
BBOX_INDEX_PADDING = 1


@dataclass
class IsolineParams:
    """The isoline parameters, as received."""

    variable: str
    thresholds: list[float] | ThresholdRange
    time: str | None
    level: float | None
    format: str


@dataclass
class IsolineGrid:
    """Coordinates of the grid, then of its part covering the bounding box."""

    lon_da: xr.DataArray | None = None
    lat_da: xr.DataArray | None = None
    is_regular_grid: bool = False
    lon: np.ndarray | None = None
    lat: np.ndarray | None = None
    row_dim: str | None = None
    col_dim: str | None = None
    rows: slice = field(default_factory=lambda: slice(None))
    cols: slice = field(default_factory=lambda: slice(None))


@dataclass(kw_only=True)
class IsolineContext(ServiceContext):
    params: IsolineParams
    grid: IsolineGrid = field(default_factory=IsolineGrid)
    # Values on the grid (rows, cols), the thresholds resolved from them
    values: np.ndarray | None = None
    thresholds: list[float] = field(default_factory=list)
    isolines: Any = None


@step(label=None)
def resolve_variables(ctx: IsolineContext):
    """Check the variable and the coordinate variables, and select the
    requested time (a single time)."""
    dataset, query, names = ctx.dataset, ctx.query, ctx.vars
    query.interp_vars = []
    check_variables_exist(ctx, [ctx.params.variable])

    names.lon, names.lat = dgets(ctx.dataset_config, [LON_VARIABLE_KEY, LAT_VARIABLE_KEY])
    missing_vars = missing_lonlat(ctx)
    # The time is received as a string: it must be parsed into a TimeRange (as
    # in extract) before being checked and used for the selection
    names.time = dget(ctx.dataset_config, TIME_VARIABLE_KEY)
    time_range = TimeRange.from_string(get_from_query(names.time, ctx.params.time, ctx.request))
    if time_range.has_time_range:
        raise exceptions.InvalidTimeRange(
            "Isolines require a single time value, not a time range."
        )
    if time_range.has_time():
        if names.time is None or names.time not in dataset:
            missing_vars.append(f"time ({names.time})")
        else:
            select_time(ctx, time_range)
    if len(missing_vars) > 0:
        raise exceptions.BadConfigurationVariable(missing_vars)


@step(label=None)
def select_level(ctx: IsolineContext):
    """The level is also accepted as a query parameter named after the level
    variable, eg isobaricInhPa=500."""
    dataset, query, variable = ctx.dataset, ctx.query, ctx.params.variable
    level_var = ctx.vars.level = get_level_var(dataset, ctx.dataset_config, variable)
    query_level = get_from_query(level_var, ctx.params.level, ctx.request)
    if query_level is None:
        return
    if level_var is None or level_var not in dataset:
        raise exceptions.BadSelection(f"Variable '{variable}' has no vertical level to select.")
    if dataset[level_var].ndim != 1:
        raise exceptions.BadSelection(
            f"Level variable '{level_var}' is not a 1D coordinate, a level cannot be selected."
        )
    # Closest level of the dataset, unless the level variable is interpolated (interp_vars)
    query.fixed_coords[level_var] = float(query_level)
    if (
        level_var in ctx.config.interpolation.vars.items
        and level_var not in query.interp_vars
    ):
        query.interp_vars.append(level_var)


@step(label=None)
def select_dimensions(ctx: IsolineContext):
    query, names = ctx.query, ctx.vars
    query.fixed_coords, query.fixed_dims = get_required_dims_and_coords(
        ctx.dataset,
        ctx.params.variable,
        query.fixed_coords,
        query.fixed_dims,
        ctx.request,
        optional_coords=[names.lon, names.lat],
        coords_keep_dims=[names.lon, names.lat],
        as_dims=ctx.config.as_dims or [],
    )


@step("Load coordinates")
def load_coordinates(ctx: IsolineContext):
    """Coordinates of the grid (gridded datasets only)."""
    query, grid = ctx.query, ctx.grid
    lon_da = sel(ctx.dataset, ctx.vars.lon, query.fixed_coords, query.fixed_dims)
    lat_da = sel(ctx.dataset, ctx.vars.lat, query.fixed_coords, query.fixed_dims)
    if lon_da.ndim == 0 or lat_da.ndim == 0 or (
        lon_da.ndim == 1 and lat_da.ndim == 1 and lon_da.dims == lat_da.dims
    ):
        raise exceptions.BadSelection(
            "Isolines can only be computed on gridded datasets (point lists are not supported)."
        )
    grid.is_regular_grid = lon_da.ndim == 1 and lat_da.ndim == 1
    if not grid.is_regular_grid:
        # Remove extra leading dimensions of size 1 (e.g. a single vertical level)
        lon_da = lon_da.squeeze([d for d in lon_da.dims[:-2] if lon_da.sizes[d] == 1])
        lat_da = lat_da.squeeze([d for d in lat_da.dims[:-2] if lat_da.sizes[d] == 1])
        if lon_da.ndim != 2 or lon_da.dims != lat_da.dims:
            raise exceptions.TooManyDimensions(lon_da.ndim)
    grid.lon_da, grid.lat_da = lon_da, lat_da
    grid.lon, grid.lat = lon_da.values, lat_da.values


@step("Apply bounding box")
def crop_to_bbox(ctx: IsolineContext):
    """Part of the grid covering the bounding box, with a margin of
    BBOX_INDEX_PADDING cells."""
    grid, bounding_box = ctx.grid, ctx.bounding_box
    lon, lat = grid.lon, grid.lat
    if grid.is_regular_grid:
        grid.row_dim, grid.col_dim = grid.lat_da.dims[0], grid.lon_da.dims[0]
        n_rows, n_cols = len(lat), len(lon)
    else:
        grid.row_dim, grid.col_dim = grid.lon_da.dims
        n_rows, n_cols = lon.shape
    row_min, row_max, col_min, col_max = 0, n_rows - 1, 0, n_cols - 1
    if bounding_box.has_bb:
        if grid.is_regular_grid:
            indices = bbox.apply_regular_grid_bounding_box(
                lon, lat, bounding_box, BBOX_INDEX_PADDING
            )
        else:
            _, _, indices = bbox.apply_irregular_bounding_box(
                lon, lat, bounding_box, False, 0.0, 0
            )
            indices.row_min = max(0, indices.row_min - BBOX_INDEX_PADDING)
            indices.row_max = min(n_rows - 1, indices.row_max + BBOX_INDEX_PADDING)
            indices.col_min = max(0, indices.col_min - BBOX_INDEX_PADDING)
            indices.col_max = min(n_cols - 1, indices.col_max + BBOX_INDEX_PADDING)
        row_min, row_max = indices.row_min, indices.row_max
        col_min, col_max = indices.col_min, indices.col_max
    grid.rows = slice(row_min, row_max + 1)
    grid.cols = slice(col_min, col_max + 1)
    if grid.is_regular_grid:
        grid.lon, grid.lat = lon[grid.cols], lat[grid.rows]
    else:
        grid.lon, grid.lat = lon[grid.rows, grid.cols], lat[grid.rows, grid.cols]


@step("Load variable values")
def load_values(ctx: IsolineContext):
    """Values of the part of the grid covering the bounding box, and the
    thresholds (given as a range, they are computed from these values)."""
    query, grid, variable, config = ctx.query, ctx.grid, ctx.params.variable, ctx.config
    row_dim, col_dim = grid.row_dim, grid.col_dim
    val_da = sel(
        ctx.dataset,
        variable,
        query.fixed_coords,
        query.fixed_dims,
        interp_vars=query.interp_vars,
        interp_method=config.interpolation.vars.method,
        interp_config=config.interpolation.vars.params or {},
    )
    if row_dim not in val_da.dims or col_dim not in val_da.dims:
        raise exceptions.BadSelection(
            f"Variable '{variable}' is not defined on the ({row_dim}, {col_dim}) grid."
        )
    # Only the part of the field covering the bounding box is read
    ctx.values = (
        val_da.isel({row_dim: grid.rows, col_dim: grid.cols})
        .squeeze([d for d in val_da.dims if d not in (row_dim, col_dim) and val_da.sizes[d] == 1])
        .transpose(row_dim, col_dim)
        .values
    )
    if ctx.values.shape[0] < 2 or ctx.values.shape[1] < 2:
        raise exceptions.NoDataInSelection(
            "At least 2x2 grid points are required to compute isolines."
        )
    ctx.thresholds = resolve_thresholds(ctx.params.thresholds, ctx.values)


@step("Extract isolines")
def compute_isolines(ctx: IsolineContext):
    ctx.isolines = generate_isolines(ctx.grid.lon, ctx.grid.lat, ctx.values, ctx.thresholds)


@step("Prepare output")
def prepare_output(ctx: IsolineContext):
    if ctx.params.format == "raw":
        ctx.out = format_isoline_raw(ctx.isolines, ctx.thresholds)
    elif ctx.params.format == "geojson":
        ctx.out = format_isoline_geojson(ctx.isolines, ctx.thresholds)
    else:
        raise exceptions.BadConfigurationVariable(f"Unsupported format: {ctx.params.format}")


ISOLINE_STEPS = [
    common.load_dataset,
    resolve_variables,
    select_level,
    common.normalize_longitudes,
    select_dimensions,
    load_coordinates,
    crop_to_bbox,
    load_values,
    compute_isolines,
    prepare_output,
    common.serialize,
]


def isoline(
    request: Request,
    dataset_id: str,
    variable: str,
    thresholds: list[float] | ThresholdRange,
    time: str | None = None,
    level: float | None = None,
    format: str = "raw",
    config: dict[str, Any] | ExtractionConfig | None = None,
    cancel_event: threading.Event | None = None,
) -> bytes:
    """Compute isolines and return them serialized as JSON bytes."""
    if not isinstance(config, ExtractionConfig):
        config = ExtractionConfig.model_validate(config or {})
    log = StepLoggerAndAborter(
        "isoline",
        parameters=(dataset_id, variable, thresholds, time, level, format, config),
        cancel_event=cancel_event,
    )
    ctx = IsolineContext(
        request=request,
        dataset_id=dataset_id,
        config=config,
        log=log,
        # Handle [0, 360] datasets and bounding boxes crossing the antimeridian
        bounding_box=BBoxContext.from_tuple(config.bbox),
        params=IsolineParams(variable, thresholds, time, level, format),
    )
    run_pipeline(ISOLINE_STEPS, ctx, log)
    return ctx.content
