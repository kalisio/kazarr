"""Values of variables at given points (probes), as a pipeline of steps
sharing a context (see steps.py, and context.py for what they share)."""

import threading
from typing import Any

from fastapi import Request

from src.schemas.config import ExtractionConfig
from src.services import common
from src.services.pipeline import run_pipeline
from src.services.probe import steps as s
from src.services.probe.context import ProbeContext, ProbeParams
from src.utils.logging import StepLoggerAndAborter

PROBE_STEPS = [
    # Variables and times
    common.load_dataset,
    s.resolve_variables,
    s.select_times,
    # Grid and probes
    s.classify_grid,
    s.build_tree,
    s.locate_probes,
    # Probes outside the grid
    s.find_nearest_nodes,
    s.locate_in_cells,
    s.check_structured_grid_extent,
    s.check_regular_grid_extent,
    s.match_strict_points,
    s.compute_polar_cells,
    s.report_outside_probes,
    # Neighbors, samples and values
    s.compute_neighbors,
    s.expand_samples,
    s.prepare_batch,
    s.resolve_sample_times,
    s.flag_samples,
    s.read_values,
    # Output: one series per point, a (time, point) grid or a path
    s.prepare_series_output,
    s.fold_grid,
    s.prepare_output,
    common.serialize,
]


def probe(
    request: Request,
    dataset_id: str,
    variables: str | list[str],
    points: list[dict[str, float]],
    time_range: str | list[str] | None = None,
    point_times: list[list[str] | None] | None = None,
    is_path: bool = False,
    is_single_probe: bool = False,
    format: str = "raw",
    config: dict[str, Any] | ExtractionConfig | None = None,
    cancel_event: threading.Event | None = None,
) -> bytes:
    """Probe data at the given points and return it serialized as JSON bytes."""
    if not isinstance(config, ExtractionConfig):
        config = ExtractionConfig.model_validate(config or {})
    log = StepLoggerAndAborter(
        "probe",
        parameters=(
            dataset_id,
            variables,
            f"{len(points)} points",
            f"{len(time_range) if time_range else 0} times",
            is_path,
            format,
            config,
        ),
        cancel_event=cancel_event,
    )
    variables = variables if isinstance(variables, list) else [variables]
    ctx = ProbeContext(
        request=request,
        dataset_id=dataset_id,
        config=config,
        log=log,
        params=ProbeParams(
            variables, points, time_range, point_times, is_path, is_single_probe, format
        ),
    )
    run_pipeline(PROBE_STEPS, ctx, log)
    return ctx.content
