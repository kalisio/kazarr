import asyncio
import threading
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from starlette.concurrency import run_in_threadpool

import src.schemas.requests as models
from src import exceptions
from src.services import free_selection as free_selection_service
from src.utils.data import parse_query_dict
from src.utils.requests import watch_disconnection

router = APIRouter(tags=["Select"])


@router.get(
    "/datasets/{dataset:path}/select",
    summary="Get data for free selection of dimensions and coordinates",
    description="All the values of a variable as raw multi-dimensional arrays, other query parameters "
    "named after dimensions or coordinates fixing their value. Results can be large, prefer extractData or probeData. "
    "Use listDatasets to get the names of the datasets and getDatasetMetadata to get the names of their variables, dimensions and time bounds.",
    operation_id="selectData",
)
async def free_selection_data(
    request: Request,
    base: Annotated[models.BaseParams, Depends()],
    time: Annotated[models.TimeParams, Depends()],
):
    interp_vars_params = base.interp_vars_params
    if interp_vars_params is not None and ":" in interp_vars_params:
        interp_vars_params = parse_query_dict(interp_vars_params)

    if base.variable is None:
        raise exceptions.MissingQueryParameter("variable")

    config = {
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

    cancel_event = threading.Event()
    watcher_task = asyncio.create_task(watch_disconnection(request, cancel_event))
    try:
        content = await run_in_threadpool(
            free_selection_service.free_selection,
            request,
            base.dataset,
            base.variable,
            config=config,
            cancel_event=cancel_event,
        )
    finally:
        watcher_task.cancel()
    return Response(content=content, media_type="application/json")
