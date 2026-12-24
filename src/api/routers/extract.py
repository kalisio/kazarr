import asyncio
import threading
from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Query, Request, Response
from starlette.concurrency import run_in_threadpool

import src.schemas.requests as models
from src import exceptions
from src.schemas.config import TimeReduceMethod
from src.services import extraction
from src.utils.data import parse_query_dict
from src.utils.requests import watch_disconnection

router = APIRouter(tags=["Extraction"])


@dataclass
class ExtractParams:
    level: float | None = Query(None, description="The level coordinate to extract")
    resolution_limit: float | None = Query(
        None, description="The resolution limit for data extraction"
    )
    is_3d: bool = Query(
        False,
        description="If True, performs a full 3D volume extraction. If False (default) and the dataset is 3D, a vertical coordinate must be provided.",
    )
    time_reduce: TimeReduceMethod | None = Query(  # noqa: RUF009 - Literal alias, FastAPI handles it
        None,
        description=(
            "Reduces the time dimension into a single field. Requires 'time' to be a range ('start/end'). "
            "'delta': value at the last time step minus value at the first one (e.g. accumulated precipitation over the range, only those 2 steps are loaded); "
            "'sum', 'mean', 'min', 'max': aggregation over every time step in the range."
        ),
    )
    spatial_reduce: TimeReduceMethod | None = Query(  # noqa: RUF009 - Literal alias, FastAPI handles it
        None,
        description=(
            "Reduces the selected points (whole grid, bounding box or polygon) into a single value per time step "
            "(a single value with `time_reduce`): 'sum', 'mean' (arithmetic, not weighted by the cell areas), "
            "'min', 'max', over the non-null values. 'delta' is not supported. Not available with format='mesh'."
        ),
    )
    inside_only: bool | None = Query(
        None,
        description=(
            "If True (default, except with format='mesh'), only the points inside the selection (bounding box "
            "or polygon) are returned, as a list of points (`shape` is then the number of points, after the "
            "number of times if any), whatever the type of grid. If False, a regular grid returns the whole grid "
            "of the bounding box (`shape` is [rows, columns]), with null values outside the selection. "
            "No effect without a bounding box or a polygon. Not available with format='mesh'."
        ),
    )


def _build_config(
    base: models.MultipleVariablesMeshFormatParams,
    bbox: models.BBoxParams,
    time: models.TimeParams,
    mesh: models.MeshParams,
    spatial_interp: models.SpatialInterpolationParams,
    params: ExtractParams,
) -> dict:
    """Extraction config from the query parameters, shared by the GET and POST
    (polygon) extractions."""
    interp_vars_params = base.interp_vars_params
    if interp_vars_params is not None and ":" in interp_vars_params:
        interp_vars_params = parse_query_dict(interp_vars_params)

    interp_spatial_params = spatial_interp.interp_spatial_params
    if interp_spatial_params is not None and ":" in interp_spatial_params:
        interp_spatial_params = parse_query_dict(interp_spatial_params)

    return {
        "bbox": (
            bbox.lon_min,
            bbox.lat_min,
            bbox.lon_max,
            bbox.lat_max,
            bbox.level_min,
            bbox.level_max,
        ),
        "is_3d": params.is_3d,
        "time_reduce": params.time_reduce,
        "spatial_reduce": params.spatial_reduce,
        "inside_only": params.inside_only,
        "as_dims": base.as_dims,
        "resolution_limit": params.resolution_limit,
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


def _requested_variables(base: models.MultipleVariablesMeshFormatParams) -> list[str]:
    """The variables to extract: `variable`, or the list `variables` (e.g. the
    u and v components of the wind), not both."""
    if base.variable is None and not base.variables:
        raise exceptions.MissingQueryParameter("variable")
    if base.variable is not None and base.variables:
        raise exceptions.UserInputBasedException(
            "INVALID_QUERY_PARAMETERS",
            "Cannot specify both 'variable' and 'variables' parameters.",
        )
    variables = [base.variable] if base.variable is not None else base.variables
    # Duplicates removed, order kept
    return list(dict.fromkeys(variables))


async def _run_extract(
    request: Request,
    base: models.MultipleVariablesMeshFormatParams,
    time: models.TimeParams,
    params: ExtractParams,
    config: dict,
) -> Response:
    cancel_event = threading.Event()
    watcher_task = asyncio.create_task(watch_disconnection(request, cancel_event))
    try:
        content = await run_in_threadpool(
            extraction.extract,
            request,
            base.dataset,
            _requested_variables(base),
            time_range=time.time,
            level=params.level,
            format=base.format,
            config=config,
            cancel_event=cancel_event,
        )
    finally:
        watcher_task.cancel()
    return Response(content=content, media_type="application/json")


@router.get(
    "/datasets/{dataset:path}/extract",
    summary="Get data at a specific time",
    description="Values of a variable over an area, at a time or over a time range "
    "(possibly reduced to a single field with `time_reduce`), as raw arrays, GeoJSON or mesh. "
    "Several variables defined on the same grid (e.g. the u and v components of the wind) can be extracted "
    "together with the repeated `variables` parameter: they share the coordinates of the result, "
    "each one having its own values. "
    "Restrict the area with the bounding box to limit the size of the result. "
    "Use listDatasets to get the names of the datasets and getDatasetMetadata to get the names of their variables, dimensions and time bounds.",
    operation_id="extractData",
)
async def extract_data(
    request: Request,
    base: Annotated[models.MultipleVariablesMeshFormatParams, Depends()],
    bbox: Annotated[models.BBoxParams, Depends()],
    time: Annotated[models.TimeParams, Depends()],
    mesh: Annotated[models.MeshParams, Depends()],
    spatial_interp: Annotated[models.SpatialInterpolationParams, Depends()],
    params: Annotated[ExtractParams, Depends()],
):
    config = _build_config(base, bbox, time, mesh, spatial_interp, params)
    return await _run_extract(request, base, time, params, config)


@router.post(
    "/datasets/{dataset:path}/extract",
    summary="Get data inside a polygon",
    description="Same as GET extract, restricted to the grid points inside a polygon (or on its boundary): "
    "the body holds `polygon`, a GeoJSON Polygon or MultiPolygon geometry (holes allowed), a Feature holding one, "
    "or a FeatureCollection of such features. The features of a collection may share borders or overlap (e.g. "
    "neighbouring municipalities): the points inside at least one of them are selected, each point once. "
    "Its longitudes may be in [-180, 180] or [0, 360] whatever the convention of the dataset; a polygon crossing the "
    "antimeridian can be written with continuous longitudes (e.g. from 170 to 190) or split into a MultiPolygon. "
    "The polygon cannot be combined with the longitude / latitude bounding box, the level bounds can still be used. "
    "With data on cells, a cell is kept when its center is inside the polygon.",
    operation_id="extractDataInPolygon",
)
async def extract_data_in_polygon(
    request: Request,
    base: Annotated[models.MultipleVariablesMeshFormatParams, Depends()],
    bbox: Annotated[models.BBoxParams, Depends()],
    time: Annotated[models.TimeParams, Depends()],
    mesh: Annotated[models.MeshParams, Depends()],
    spatial_interp: Annotated[models.SpatialInterpolationParams, Depends()],
    params: Annotated[ExtractParams, Depends()],
    body: Annotated[models.ExtractPolygonBody, Body()],
):
    if any(
        v is not None for v in (bbox.lon_min, bbox.lat_min, bbox.lon_max, bbox.lat_max)
    ):
        raise exceptions.PolygonWithBoundingBox()
    config = _build_config(base, bbox, time, mesh, spatial_interp, params)
    config["polygon"] = body.polygon
    return await _run_extract(request, base, time, params, config)
