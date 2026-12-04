import asyncio
import threading
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response
from starlette.concurrency import run_in_threadpool

import src.schemas.requests as models
from src import exceptions
from src.schemas.config import TimeReduceMethod
from src.services import extraction
from src.utils.data import parse_query_dict
from src.utils.requests import watch_disconnection

router = APIRouter(tags=["Extraction"])


@router.get(
    "/datasets/{dataset:path}/extract",
    summary="Get data at a specific time",
    description="Values of a variable over an area, at a time or over a time range "
    "(possibly reduced to a single field with `time_reduce`), as raw arrays, GeoJSON or mesh. "
    "Restrict the area with the bounding box to limit the size of the result. "
    "Use listDatasets to get the names of the datasets and getDatasetMetadata to get the names of their variables, dimensions and time bounds.",
    operation_id="extractData",
)
async def extract_data(
    request: Request,
    base: Annotated[models.MeshFormatParams, Depends()],
    bbox: Annotated[models.BBoxParams, Depends()],
    time: Annotated[models.TimeParams, Depends()],
    mesh: Annotated[models.MeshParams, Depends()],
    spatial_interp: Annotated[models.SpatialInterpolationParams, Depends()],
    level: Annotated[
        float | None, Query(description="The level coordinate to extract")
    ] = None,
    resolution_limit: Annotated[
        float | None, Query(description="The resolution limit for data extraction")
    ] = None,
    is_3d: Annotated[
        bool,
        Query(
            description="If True, performs a full 3D volume extraction. If False (default) and the dataset is 3D, a vertical coordinate must be provided.",
        ),
    ] = False,
    time_reduce: Annotated[
        TimeReduceMethod | None,
        Query(
            description=(
                "Reduces the time dimension into a single field. Requires 'time' to be a range ('start/end'). "
                "'delta': value at the last time step minus value at the first one (e.g. accumulated precipitation over the range, only those 2 steps are loaded); "
                "'sum', 'mean', 'min', 'max': aggregation over every time step in the range."
            ),
        ),
    ] = None,
):
    interp_vars_params = base.interp_vars_params
    if interp_vars_params is not None and ":" in interp_vars_params:
        interp_vars_params = parse_query_dict(interp_vars_params)

    interp_spatial_params = spatial_interp.interp_spatial_params
    if interp_spatial_params is not None and ":" in interp_spatial_params:
        interp_spatial_params = parse_query_dict(interp_spatial_params)

    if base.variable is None:
        raise exceptions.MissingQueryParameter("variable")

    config = {
        "bbox": (
            bbox.lon_min,
            bbox.lat_min,
            bbox.lon_max,
            bbox.lat_max,
            bbox.level_min,
            bbox.level_max,
        ),
        "is_3d": is_3d,
        "time_reduce": time_reduce,
        "as_dims": base.as_dims,
        "resolution_limit": resolution_limit,
        "mesh": {
            "tile_shape": (mesh.mesh_tile_size, mesh.mesh_tile_size)
            if mesh.mesh_tile_size is not None
            else None,
            "data_mapping": mesh.mesh_data_mapping,
        },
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

    cancel_event = threading.Event()
    watcher_task = asyncio.create_task(watch_disconnection(request, cancel_event))
    try:
        content = await run_in_threadpool(
            extraction.extract,
            request,
            base.dataset,
            base.variable,
            time_range=time.time,
            level=level,
            format=base.format,
            config=config,
            cancel_event=cancel_event,
        )
    finally:
        watcher_task.cancel()
    return Response(content=content, media_type="application/json")
