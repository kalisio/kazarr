"""Extraction of the values of variables on a grid, as a pipeline of steps
sharing a context (see steps.py, and context.py for what they share)."""

import threading
from typing import Any

from fastapi import Request

from src.schemas.config import ExtractionConfig
from src.services import common
from src.services.extract import steps as s
from src.services.extract.context import ExtractContext, ExtractParams
from src.services.pipeline import Step, run_pipeline
from src.utils.logging import StepLoggerAndAborter

# Request, dataset and selection of the grid: common to every extraction
SELECTION_STEPS = [
    s.validate_request,
    common.load_dataset,
    s.resolve_variables,
    common.normalize_longitudes,
    s.resolve_time_steps,
    s.classify_grid,
    s.select_coordinates,
    s.select_levels,
    s.crop_to_selection,
    s.load_values,
    s.crop_coordinates,
    s.mask_selection,
    s.interpolate_irregular_level,
    s.prepare_global_props,
]

# Values reduced over the selection
SPATIAL_REDUCE_STEPS = [
    s.reduce_space,
    common.serialize,
]

# Values on the grid (mesh) or on the points of the selection (raw, GeoJSON)
GRID_OUTPUT_STEPS = [
    s.cell_to_point,
    s.generate_meshgrid,
    s.broadcast_levels,
    s.squeeze_irregular_grid,
    s.keep_inside_selection,
    s.prepare_output,
    common.serialize,
]


def extract_pipeline(ctx: ExtractContext) -> list[Step[ExtractContext]]:
    if ctx.config.spatial_reduce is not None:
        return SELECTION_STEPS + SPATIAL_REDUCE_STEPS
    return SELECTION_STEPS + GRID_OUTPUT_STEPS


def extract(
    request: Request,
    dataset_id: str,
    variables: str | list[str],
    time_range: str | None = None,
    level: float | None = None,
    format: str = "raw",
    config: dict[str, Any] | ExtractionConfig | None = None,
    cancel_event: threading.Event | None = None,
) -> bytes:
    """Extract data and return it serialized as JSON bytes.

    Several variables can be extracted at once (e.g. the u and v components of
    the wind) when they are defined on the same grid: the selection, the
    coordinates and the interpolation weights are computed once, each variable
    having its own values."""
    if not isinstance(config, ExtractionConfig):
        config = ExtractionConfig.model_validate(config or {})
    variables = [variables] if isinstance(variables, str) else list(variables)
    log = StepLoggerAndAborter(
        "extract",
        parameters=(dataset_id, variables, time_range, level, format, config),
        cancel_event=cancel_event,
    )
    ctx = ExtractContext(
        request=request,
        dataset_id=dataset_id,
        config=config,
        log=log,
        params=ExtractParams(variables, time_range, level, format),
    )
    run_pipeline(extract_pipeline(ctx), ctx, log)
    return ctx.content
