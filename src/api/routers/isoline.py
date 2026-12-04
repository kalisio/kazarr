import asyncio
import threading
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response
from starlette.concurrency import run_in_threadpool

import src.schemas.requests as models
from src import exceptions
from src.processing.isoline import ThresholdsMode, parse_thresholds
from src.services import isoline as isoline_service
from src.utils.data import parse_query_dict
from src.utils.requests import watch_disconnection

router = APIRouter(tags=["Isoline"])


@router.get(
    "/datasets/{dataset:path}/isoline",
    summary="Get isolines for a specific variable at a specific time",
    description="Lines of equal value of a variable at a time, eg isotherms or isobars, as raw data or GeoJSON. "
    "A single time is required when the dataset has a time dimension, and a single level when the variable has a vertical dimension. "
    "Use listDatasets to get the names of the datasets and getDatasetMetadata to get the names of their variables, dimensions and time bounds.",
    operation_id="getIsolines",
)
async def isoline_data(
    request: Request,
    base: Annotated[models.BaseParams, Depends()],
    time: Annotated[models.TimeParams, Depends()],
    bbox: Annotated[models.BBoxParams, Depends()],
    thresholds: Annotated[
        list[str],
        Query(
            description="Thresholds for isoline generation: either a list of values "
            "(thresholds=0&thresholds=5&thresholds=10), or a range 'min:max:step' giving the "
            "multiples of step between min and max (inclusive), plus min and max themselves when "
            "given. min and max are optional and taken from the data when omitted (in that case "
            "they are not added), e.g. '::5', '0::5', ':30:5'."
        ),
    ],
    thresholds_mode: Annotated[
        ThresholdsMode,
        Query(
            description="How a range 'min:max:step' is computed: 'absolute' gives the multiples "
            "of step (3:15:5 gives 3, 5, 10, 15), 'relative' gives min + k * step (3:15:5 gives "
            "3, 8, 13, 15). The relative mode requires min, and doesn't apply to a list of values."
        ),
    ] = "absolute",
    level: Annotated[
        float | None,
        Query(
            description="Vertical coordinate (altitude, depth, pressure...) of the level, required when the "
            "variable has a vertical dimension, eg 500 for 500 hPa. The closest level of the dataset is used, "
            "unless the level variable is in `interp_vars`."
        ),
    ] = None,
):
    interp_vars_params = base.interp_vars_params
    if interp_vars_params is not None and ":" in interp_vars_params:
        interp_vars_params = parse_query_dict(interp_vars_params)

    if base.variable is None:
        raise exceptions.MissingQueryParameter("variable")

    config = {
        "bbox": (bbox.lon_min, bbox.lat_min, bbox.lon_max, bbox.lat_max),
        "as_dims": base.as_dims,
        "interpolation": {
            "vars": {
                "items": base.interp_vars,
                "time": time.interp_time,
                "method": base.interp_vars_method,
                "params": interp_vars_params,
            }
        },
    }

    parsed_thresholds = parse_thresholds(thresholds, thresholds_mode)

    cancel_event = threading.Event()
    watcher_task = asyncio.create_task(watch_disconnection(request, cancel_event))
    try:
        content = await run_in_threadpool(
            isoline_service.isoline,
            request,
            base.dataset,
            base.variable,
            parsed_thresholds,
            time=time.time,
            level=level,
            format=base.format,
            config=config,
            cancel_event=cancel_event,
        )
    finally:
        watcher_task.cancel()
    return Response(content=content, media_type="application/json")
