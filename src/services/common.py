"""What the services (extract, probe, isoline, free selection) share: the base
of their context, and the steps and checks they have in common.

The beginnings of the services look alike but are not identical (single time
for isolines, one time list per point for probes, aliases for the free
selection...): only what is really common is shared here, each service
keeping its own resolution of the variables and of the time."""

from dataclasses import dataclass, field
from typing import Any

import xarray as xr
from fastapi import Request

from src import exceptions
from src.processing import bbox
from src.processing.contexts import BBoxContext, TimeRange
from src.schemas.config import ExtractionConfig
from src.services.pipeline import step
from src.utils import serialization
from src.utils.data import dgets, get_bounded_time, is_time_out_of_bounds_data
from src.utils.file import load_dataset as load_dataset_from_store
from src.utils.logging import StepLoggerAndAborter

FIXED_DIMENSIONS_KEY = "dimensions.fixed"
FIXED_VARIABLES_KEY = "variables.fixed"
LAT_VARIABLE_KEY = "variables.lat"
LON_VARIABLE_KEY = "variables.lon"
TIME_VARIABLE_KEY = "variables.time"


@dataclass
class DatasetVars:
    """Names of the coordinate variables of the dataset."""

    lon: str | None = None
    lat: str | None = None
    level: str | None = None
    time: str | None = None


@dataclass
class Query:
    """Arguments of the selection of a variable in the dataset (see `sel`)."""

    fixed_coords: dict = field(default_factory=dict)
    fixed_dims: dict = field(default_factory=dict)
    interp_vars: list[str] = field(default_factory=list)
    # Coordinates interpolated with the spatial method (e.g. the level)
    spatial_interp_vars: list[str] | None = None
    interp_methods: dict[str, str] | None = None
    interp_params: dict = field(default_factory=dict)
    # Requested level (None: every level, or no level)
    level: float | None = None


@dataclass(kw_only=True)
class ServiceContext:
    """Base of the context of a service: the request, the dataset, and the
    output. Each service adds what its own steps share."""

    request: Request
    dataset_id: str
    config: ExtractionConfig
    log: StepLoggerAndAborter
    dataset: xr.Dataset | None = None
    dataset_config: dict = field(default_factory=dict)
    vars: DatasetVars = field(default_factory=DatasetVars)
    query: Query = field(default_factory=Query)
    bounding_box: BBoxContext = field(default_factory=BBoxContext)
    out: Any = None
    content: bytes | None = None


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------


@step("Load dataset and config")
def load_dataset(ctx: ServiceContext):
    """Dataset and its configuration, with its fixed coordinates / dimensions."""
    ctx.dataset, ctx.dataset_config = load_dataset_from_store(ctx.dataset_id)
    ctx.query.fixed_coords, ctx.query.fixed_dims = dgets(
        ctx.dataset_config, [FIXED_VARIABLES_KEY, FIXED_DIMENSIONS_KEY], {}
    )


@step(label=None)
def normalize_longitudes(ctx: ServiceContext):
    """Longitudes of the dataset in the convention of the bounding box ([0, 360]
    or [-180, 180]), handling bounding boxes crossing the antimeridian."""
    ctx.dataset, _ = bbox.normalize_dataset_longitudes(
        ctx.dataset, ctx.vars.lon, ctx.vars.lat, bbox=ctx.bounding_box
    )


@step("Serialize output")
def serialize(ctx: ServiceContext):
    # Serialized here (in the worker thread) with orjson, which handles numpy
    # arrays natively, rather than by FastAPI in the event loop
    ctx.content = serialization.dumps(ctx.out)


# --------------------------------------------------------------------------
# Checks and selection helpers, called by the steps of the services
# --------------------------------------------------------------------------


def check_variables_exist(ctx: ServiceContext, variables: list[str]) -> None:
    not_found = [var for var in variables if var not in ctx.dataset]
    if not_found:
        raise exceptions.VariableNotFound(not_found)


def missing_lonlat(ctx: ServiceContext) -> list[str]:
    """Longitude / latitude variables missing from the dataset (to report with
    BadConfigurationVariable, along with the other missing variables)."""
    missing = []
    if ctx.vars.lon is None or ctx.vars.lon not in ctx.dataset:
        missing.append(f"lon ({ctx.vars.lon})")
    if ctx.vars.lat is None or ctx.vars.lat not in ctx.dataset:
        missing.append(f"lat ({ctx.vars.lat})")
    return missing


def time_out_of_bounds_error(time_info: dict) -> exceptions.TimeOutOfBounds:
    """The error of a time out of the dataset time extent (`time_info`: result
    of `is_time_out_of_bounds_data`)."""
    return exceptions.TimeOutOfBounds(
        time_str=time_info["time"],
        min_time=time_info["min_time"],
        max_time=time_info["max_time"],
    )


def select_time(ctx: ServiceContext, time_range: TimeRange) -> TimeRange:
    """Select the requested time (or time range) in the dataset: checked
    against the dataset time extent, bounded to it, fixed for the selection
    and interpolated if requested. Returns the bounded time range."""
    dataset, time_var, query = ctx.dataset, ctx.vars.time, ctx.query
    time_info = is_time_out_of_bounds_data(dataset, time_var, time_range)
    if time_info["out_of_bounds"]:
        raise time_out_of_bounds_error(time_info)
    bounded = get_bounded_time(dataset, time_var, time_range)
    indexer = bounded.get_indexer()
    if indexer is not None:
        query.fixed_coords[time_var] = indexer
        if ctx.config.interpolation.vars.time and time_var not in query.interp_vars:
            query.interp_vars.append(time_var)
        # Remove "time" from request parameters so that it is not used again
        # by the greedy lookup of get_required_dims_and_coords (case where
        # time is a variable in the dataset)
        ctx.request.query_params._dict.pop("time", None)
    return bounded
