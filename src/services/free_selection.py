"""Free selection of a variable (no spatial selection: any coordinate or
dimension can be fixed), as a pipeline of steps sharing a context (see
pipeline.py and common.py)."""

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
from fastapi import Request

from src import exceptions
from src.schemas.config import ExtractionConfig
from src.services import common
from src.services.common import ServiceContext
from src.services.pipeline import run_pipeline, step
from src.utils import serialization
from src.utils.data import get_aliased_variable, get_required_dims_and_coords, sel
from src.utils.logging import StepLoggerAndAborter


@dataclass(kw_only=True)
class FreeSelectionContext(ServiceContext):
    variable: str


@step(label=None)
def resolve_variables(ctx: FreeSelectionContext):
    """The variable (or its alias) and the interpolated variables must exist."""
    ctx.variable = get_aliased_variable(ctx.dataset, ctx.variable, ctx.dataset_config)
    if ctx.variable not in ctx.dataset:
        raise exceptions.VariableNotFound([ctx.variable])
    ctx.query.interp_vars = ctx.config.interpolation.vars.items
    for var in ctx.query.interp_vars:
        if var not in ctx.dataset:
            raise exceptions.VariableNotFound([var])


@step(label=None)
def select_dimensions(ctx: FreeSelectionContext):
    query = ctx.query
    query.fixed_coords, query.fixed_dims = get_required_dims_and_coords(
        ctx.dataset,
        ctx.variable,
        query.fixed_coords,
        query.fixed_dims,
        ctx.request,
        interp_vars=query.interp_vars,
        optional_dims="*",
        as_dims=ctx.config.as_dims or [],
    )


@step("Extract variable values for free selection")
def select_values(ctx: FreeSelectionContext):
    query = ctx.query
    data = sel(ctx.dataset, ctx.variable, query.fixed_coords, query.fixed_dims, query.interp_vars)
    data_values = data.values if hasattr(data, "values") else np.asarray(data)
    if np.issubdtype(data_values.dtype, np.number):
        # NaN are serialized as null by orjson
        data = serialization.json_array(data_values, flatten=False)
    else:
        data = data_values.tolist()
    ctx.out = {"data": data}


FREE_SELECTION_STEPS = [
    common.load_dataset,
    resolve_variables,
    select_dimensions,
    select_values,
    common.serialize,
]


def free_selection(
    request: Request,
    dataset_id: str,
    variable: str,
    config: dict[str, Any] | ExtractionConfig | None = None,
    cancel_event: threading.Event | None = None,
) -> bytes:
    """Select data freely and return it serialized as JSON bytes."""
    if not isinstance(config, ExtractionConfig):
        config = ExtractionConfig.model_validate(config or {})
    log = StepLoggerAndAborter(
        "free_selection",
        parameters=(dataset_id, variable, config),
        cancel_event=cancel_event,
    )
    ctx = FreeSelectionContext(
        request=request, dataset_id=dataset_id, config=config, log=log, variable=variable
    )
    run_pipeline(FREE_SELECTION_STEPS, ctx, log)
    return ctx.content
