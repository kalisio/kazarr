import asyncio
import threading
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Query, Request, Response
from starlette.concurrency import run_in_threadpool

import src.schemas.requests as models
from src import exceptions
from src.schemas.requests import ProbePoint
from src.services import probe as probe_service
from src.utils.data import parse_query_dict
from src.utils.requests import watch_disconnection

router = APIRouter(tags=["Probe"])


@router.get(
    "/datasets/{dataset:path}/probe",
    summary="Get data at specific coordinates over time",
    description="Values of one or more variables at a location, at all times of the dataset "
    "unless `time` or `times` is given, eg a weather forecast at a city. "
    "Use listDatasets to get the names of the datasets and getDatasetMetadata to get the names of their variables, dimensions and time bounds.",
    operation_id="probeData",
)
async def probe_data(
    request: Request,
    base: Annotated[models.MultipleVariablesParams, Depends()],
    time: Annotated[models.MultiTimeParams, Depends()],
    spatial_interp: Annotated[models.SpatialInterpolationParams, Depends()],
    lon: Annotated[float, Query(description="The longitude coordinate to probe")],
    lat: Annotated[float, Query(description="The latitude coordinate to probe")],
    level: Annotated[
        float | None, Query(description="The level coordinate to probe")
    ] = None,
):
    interp_vars_params = base.interp_vars_params
    if interp_vars_params is not None and ":" in interp_vars_params:
        interp_vars_params = parse_query_dict(interp_vars_params)

    interp_spatial_params = spatial_interp.interp_spatial_params
    if interp_spatial_params is not None and ":" in interp_spatial_params:
        interp_spatial_params = parse_query_dict(interp_spatial_params)

    if base.variables is None and base.variable is None:
        raise exceptions.MissingQueryParameter("variables")
    if base.variables is not None and base.variable is not None:
        raise exceptions.UserInputBasedException(
            "INVALID_QUERY_PARAMETERS",
            "Cannot specify both 'variable' and 'variables' parameters. Please use 'variables' for probe endpoint.",
        )

    variables = [base.variable] if base.variable is not None else base.variables

    config = {
        "as_dims": base.as_dims,
        "interpolation": {
            "vars": {
                "items": base.interp_vars,
                "time": time.interp_time,
                "method": base.interp_vars_method,
                "params": interp_vars_params,
            },
            "spatial": {
                "enabled": spatial_interp.interp_spatial,
                "method": spatial_interp.interp_spatial_method,
                "params": interp_spatial_params,
            },
        },
    }

    if time.times:
        point_times = [time.times]
    elif time.time:
        point_times = [[time.time]]
    else:
        point_times = [None]

    cancel_event = threading.Event()
    watcher_task = asyncio.create_task(watch_disconnection(request, cancel_event))
    try:
        content = await run_in_threadpool(
            probe_service.probe,
            request,
            base.dataset,
            variables,
            points=[ProbePoint(lon=lon, lat=lat, level=level)],
            point_times=point_times,
            is_path=False,
            is_single_probe=True,
            format=base.format,
            config=config,
            cancel_event=cancel_event,
        )
    finally:
        watcher_task.cancel()
    return Response(content=content, media_type="application/json")


@router.post(
    "/datasets/{dataset:path}/probes",
    summary="Get data at multiple coordinates (batch probe)",
    description="Values of one or more variables at several locations in a single request. "
    "The body lists either `points` (all times for each point), or a `path` with one time per point in `times` "
    "(eg along a trajectory), or a GeoJSON FeatureCollection of Point features (with optional `times` property) "
    "or of a single LineString feature (with `times` property). "
    "Use listDatasets to get the names of the datasets and getDatasetMetadata to get the names of their variables, dimensions and time bounds.",
    operation_id="probePoints",
)
async def probe_data_multi(
    request: Request,
    base: Annotated[models.MultipleVariablesParams, Depends()],
    body: Annotated[models.MultiProbeBody, Body()],
    time: Annotated[models.MultiTimeParams, Depends()],
    spatial_interp: Annotated[models.SpatialInterpolationParams, Depends()],
):
    interp_vars_params = base.interp_vars_params
    if interp_vars_params is not None and ":" in interp_vars_params:
        interp_vars_params = parse_query_dict(interp_vars_params)

    interp_spatial_params = spatial_interp.interp_spatial_params
    if interp_spatial_params is not None and ":" in interp_spatial_params:
        interp_spatial_params = parse_query_dict(interp_spatial_params)

    if base.variables is None and base.variable is None:
        raise exceptions.MissingQueryParameter("variables")
    if base.variables is not None and base.variable is not None:
        raise exceptions.UserInputBasedException(
            "INVALID_QUERY_PARAMETERS",
            "Cannot specify both 'variable' and 'variables' parameters. Please use 'variables' for probe endpoint.",
        )

    variables = [base.variable] if base.variable is not None else base.variables

    config = {
        "as_dims": base.as_dims,
        "interpolation": {
            "vars": {
                "items": base.interp_vars,
                "time": time.interp_time,
                "method": base.interp_vars_method,
                "params": interp_vars_params,
            },
            "spatial": {
                "enabled": spatial_interp.interp_spatial,
                "method": spatial_interp.interp_spatial_method,
                "params": interp_spatial_params,
            },
        },
    }

    if body.times:
        times = body.times
    elif time.times:
        times = time.times
    else:
        times = time.time

    cancel_event = threading.Event()
    watcher_task = asyncio.create_task(watch_disconnection(request, cancel_event))
    try:
        content = await run_in_threadpool(
            probe_service.probe,
            request,
            base.dataset,
            variables,
            body.points,
            time_range=times,
            point_times=body.point_times,
            is_path=body.is_path,
            format=base.format,
            config=config,
            cancel_event=cancel_event,
        )
    finally:
        watcher_task.cancel()
    return Response(content=content, media_type="application/json")
