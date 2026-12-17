from typing import Any, get_args

import numpy as np

from src.processing import capabilities
from src.schemas.config import DEFAULT_INTERPOLATION_METHOD
from src.schemas.requests import VarsInterpolationMethod
from src.utils.data import dget, dgets, get_dataset_level_vars
from src.utils.file import get_dataset_id, load_dataset, load_datasets


def list_datasets(search_path: str | None = None) -> dict[str, Any]:
    datasets = load_datasets(search_path)
    return {"datasets": datasets}


def dataset_metadata(dataset_id: str) -> dict[str, Any]:
    dataset, config = load_dataset(dataset_id)
    variables = {}
    coords = {}
    for var in dataset.data_vars:
        variables[var] = {
            "dimensions": dataset[var].dims,
            "shape": dataset[var].shape,
            "attributes": dataset[var].attrs,
        }
        if len(dataset[var].dims) == 0:
            variables[var]["value"] = dataset[var].values.item()
    for coord in dataset.coords:
        coords[coord] = {
            "dimensions": dataset[coord].dims,
            "shape": dataset[coord].shape,
            "attributes": dataset[coord].attrs,
        }
        if len(dataset[coord].dims) == 0:
            coords[coord]["value"] = dataset[coord].values.item()

    lon_var, lat_var = dgets(config, ["variables.lon", "variables.lat"])
    bounding_box = False
    if lon_var in dataset and lat_var in dataset:
        bounding_box = {
            "lon": {
                "min": float(dataset[lon_var].min()),
                "max": float(dataset[lon_var].max()),
            },
            "lat": {
                "min": float(dataset[lat_var].min()),
                "max": float(dataset[lat_var].max()),
            },
        }
    vertical_axis = {}
    level_vars = get_dataset_level_vars(dataset, config)
    if isinstance(level_vars, str):
        level_vars = [level_vars]
    elif level_vars is None:
        level_vars = []

    for level_var in level_vars:
        if level_var in dataset:
            vertical_axis[level_var] = {
                "min": float(dataset[level_var].min()),
                "max": float(dataset[level_var].max()),
            }

    time_var = dget(config, "variables.time")
    time_bounds = False
    if (
        time_var in dataset
        and np.issubdtype(dataset[time_var].dtype, np.datetime64)
        and dataset[time_var].ndim == 1
    ):
        t_dim = dataset[time_var].dims[0]
        t_min = dataset[time_var].isel({t_dim: 0}).values
        t_max = dataset[time_var].isel({t_dim: -1}).values
        time_bounds = {
            "min": str(np.datetime_as_string(t_min)),
            "max": str(np.datetime_as_string(t_max)),
        }

    grid, interpolation = None, None
    if lon_var in dataset and lat_var in dataset:
        # The most constraining level variable: levels defined on the grid
        # nodes (irregular) restrict the methods of the whole dataset.
        levels = max(
            (dataset[v] for v in level_vars if v in dataset),
            key=lambda da: da.ndim,
            default=None,
        )
        grid = capabilities.classify_grid(
            dataset[lon_var], dataset[lat_var], levels, config
        )
        interpolation = {
            "spatial": capabilities.interpolation_capabilities(grid),
            "vars": {
                "methods": list(get_args(VarsInterpolationMethod)),
                "default": capabilities.NEAREST_METHOD,
                "interp_default": DEFAULT_INTERPOLATION_METHOD,
            },
        }

    return {
        "id": get_dataset_id(dataset_id),
        "description": config.get("description", ""),
        "variables": variables,
        "coordinates": coords,
        "bounding_box": bounding_box if bounding_box else None,
        "vertical_axis": vertical_axis if vertical_axis else None,
        "time_bounds": time_bounds if time_bounds else None,
        "grid": grid.to_dict() if grid else None,
        "interpolation": interpolation,
        "attributes": dataset.attrs,
    }
