from dataclasses import dataclass
from typing import Literal

from fastapi import Path, Query
from pydantic import BaseModel, model_validator

from src.exceptions import (
    InvalidPolygon,
    MultiProbeBodyMissingPoint,
    PathDoesNotSupportTimeRanges,
    PathInvalidTimesLength,
    PathMissingTimes,
    PointTimesDoNotSupportTimeRanges,
)

# Methods of the interpolation of variables (time, level...), by xarray
VarsInterpolationMethod = Literal[
    "linear",
    "nearest",
    "zero",
    "slinear",
    "quadratic",
    "cubic",
    "quintic",
    "polynomial",
    "pchip",
    "barycentric",
    "krogh",
    "akima",
    "makima",
]


# Methods of the spatial interpolation. The methods available on a dataset
# depend on its grid and on the operation (see src/processing/capabilities.py).
SpatialInterpolationMethod = Literal[
    "nearest", "linear", "barycentric", "cubic", "idw", "rbf", "polar_bilinear"
]


# Name of the dataset in paths, as returned by the list of datasets. It can contain '/'.
DATASET_PATH = Path(
    ...,
    description="Name of the dataset as returned by listDatasets, it can contain '/'",
)


@dataclass
class BaseParams:
    dataset: str = DATASET_PATH
    variable: str = Query(..., description="Name of the variable to query")
    format: Literal["raw", "geojson"] = Query(
        "raw",
        description="The format of the extracted data (Currently supported: 'raw', 'geojson')",
    )
    interp_vars: list[str] = Query(  # noqa: RUF009 - The ruff error "Do not perform function call `Query` in dataclass defaults" will not be a problem with FastAPI
        [],
        description="List of variables to interpolate",
    )
    interp_vars_method: VarsInterpolationMethod | None = Query(  # noqa: RUF009 - Literal alias, see above
        None,
        description=(
            "The method to use for interpolation of variables (including the time"
            " with `interp_time`). Defaults to 'linear' when `interp_time` or"
            " `interp_vars` is set, and to 'nearest' otherwise."
        ),
    )
    interp_vars_params: str | None = Query(
        None,
        description="Parameters of the interpolation of variables as comma-separated key:value pairs, depending on the method, eg 'order:2'",
        examples=["order:2"],
    )
    as_dims: list[str] = Query(  # noqa: RUF009 - The ruff error "Do not perform function call `Query` in dataclass defaults" will not be a problem with FastAPI
        [],
        description="If some variables have the same name as dimensions, will force them to be treated as dimensions",
    )


@dataclass
class MultipleVariablesParams(BaseParams):
    variable: str = Query(
        None,
        description="Name of the variable to query. One of 'variable' or 'variables' must be provided",
    )
    variables: list[str] = Query(  # noqa: RUF009 - The ruff error "Do not perform function call `Query` in dataclass defaults" will not be a problem with FastAPI
        None,
        description="List of variables to query. One of 'variable' or 'variables' must be provided",
    )


@dataclass
class MeshFormatParams(BaseParams):
    format: Literal["raw", "geojson", "mesh"] = Query(
        "raw",
        description="The format of the extracted data (Currently supported: 'raw', 'geojson', 'mesh' with additional parameters)",
    )


@dataclass
class MultipleVariablesMeshFormatParams(MultipleVariablesParams):
    format: Literal["raw", "geojson", "mesh"] = Query(
        "raw",
        description="The format of the extracted data (Currently supported: 'raw', 'geojson', 'mesh' with additional parameters)",
    )


@dataclass
class BBoxParams:
    lon_min: float | None = Query(
        None, description="Minimum longitude of the bounding box"
    )
    lat_min: float | None = Query(
        None, description="Minimum latitude of the bounding box"
    )
    lon_max: float | None = Query(
        None, description="Maximum longitude of the bounding box"
    )
    lat_max: float | None = Query(
        None, description="Maximum latitude of the bounding box"
    )
    level_min: float | None = Query(
        None,
        description="Minimum vertical coordinate (altitude/depth) of the bounding box",
    )
    level_max: float | None = Query(
        None,
        description="Maximum vertical coordinate (altitude/depth) of the bounding box",
    )


@dataclass
class TimeParams:
    time: str | None = Query(
        None,
        description=(
            "Time for which to retrieve data, as an ISO 8601 date-time, eg '2026-08-09T12:00:00Z', or a range 'start/end'. "
            "The closest time of the dataset is used unless `interp_time` is set. Not set: all times of the dataset. "
            "Required by operations needing a single time, such as isolines, when the dataset has a time dimension."
        ),
        examples=["2026-08-09T12:00:00Z", "2026-08-09T06:00:00Z/2026-08-09T12:00:00Z"],
    )
    interp_time: bool = Query(
        False,
        description="Whether to interpolate values on time dimension or to get the closest time step. Shortcut to interp_vars=TIME_VARIABLE_NAME. Interpolates linearly unless `interp_vars_method` is given.",
    )

@dataclass
class MultiTimeParams(TimeParams):
    times: list[str] | None = Query(  # noqa: RUF009 - The ruff error "Do not perform function call `Query` in dataclass defaults" will not be a problem with FastAPI
        None,
        description="List of times for which to retrieve data, as ISO 8601 date-times or ranges 'start/end' (see `time`)",
    )


@dataclass
class MeshParams:
    mesh_tile_size: int | None = Query(
        None,
        description="[format='mesh'] The size of the mesh tile to use when extracting data",
    )
    mesh_data_mapping: str | None = Query(
        "vertices",
        description="[format='mesh'] Whether the data of the mesh is on cells or on vertices. This will override the dataset configuration.",
    )


@dataclass
class SpatialInterpolationParams:
    interp_spatial: bool | None = Query(
        None,
        description=(
            "Whether to interpolate spatially. 'true': interpolate (linear, or idw where linear is not available, unless"
            " `interp_spatial_method` is given). 'false': strict mode, no"
            " interpolation; on point list datasets, a probe must match one of the"
            " points (within the `tolerance` of `interp_spatial_params`), otherwise"
            " it is reported as LOCATION_OUT_OF_BOUNDS. Not set: nearest."
            " An explicit `interp_spatial_method` takes precedence."
        ),
    )
    interp_spatial_method: SpatialInterpolationMethod | None = Query(  # noqa: RUF009 - Literal alias, see above
        None,
        description=(
            "The method to use for spatial interpolation. Takes precedence over"
            " `interp_spatial`. Defaults to 'linear' with `interp_spatial=true` ('idw' where 'linear' is not available),"
            " and to 'nearest' otherwise. For probes, 'linear' is bilinear between"
            " the 4 corners of the grid cell, on regular and structured irregular"
            " grids alike. 'barycentric' interpolates in the triangles of regular"
            " and structured irregular grids (each cell split along its"
            " (j, i)-(j+1, i+1) diagonal, as in the meshes). 'polar_bilinear' is bilinear interpolation in"
            " polar coordinates, for polar grids detected by the conversion tool."
            " The methods available depend on the grid of the dataset and on the"
            " endpoint (see `interpolation.spatial` in the dataset metadata);"
            " other methods are rejected with BAD_SELECTION."
        ),
    )
    interp_spatial_params: str = Query(
        "padding:1.0",
        description=(
            "Parameters of the spatial interpolation as comma-separated key:value pairs:"
            " 'padding' extends the bounding box by this coefficient to include data around it,"
            " 'tolerance' is the maximum difference in degrees between a probe and a point of a point list in strict mode,"
            " other parameters depend on the method, eg 'padding:0.5,neighbors:5'"
        ),
        examples=["padding:1.0", "padding:0.5,neighbors:5"],
    )


class ProbePoint(BaseModel):
    lon: float
    lat: float
    level: float | None = None


class GeoJSONGeometry(BaseModel):
    type: str
    coordinates: list

    def as_probe_point(self) -> "ProbePoint":
        """Convert a Point geometry to a ProbePoint."""
        return ProbePoint(
            lon=self.coordinates[0],
            lat=self.coordinates[1],
            level=self.coordinates[2] if len(self.coordinates) > 2 else None,
        )

    def as_probe_points(self) -> "list[ProbePoint]":
        """Convert a LineString geometry to a list of ProbePoints."""
        return [
            ProbePoint(
                lon=coord[0],
                lat=coord[1],
                level=coord[2] if len(coord) > 2 else None,
            )
            for coord in self.coordinates
        ]


class GeoJSONFeature(BaseModel):
    type: str
    geometry: GeoJSONGeometry
    properties: dict | None = None


class GeoJSONFeatureCollection(BaseModel):
    type: str
    features: list[GeoJSONFeature]


class MultiProbeBody(BaseModel):
    # ad hoc format — normal mode (all times for each point)
    points: list[ProbePoint] | None = None
    # ad hoc format — trajectory mode (time i for point i)
    path: list[ProbePoint] | None = None
    times: list[str] | None = None
    # GeoJSON FeatureCollection format
    type: str | None = None
    features: list[GeoJSONFeature] | None = None
    # Resolved after validation
    is_path: bool = False
    # Per-point times, parallel to `points`.
    point_times: list[list[str] | None] | None = None

    @model_validator(mode="after")
    def resolve_points(self) -> "MultiProbeBody":
        if self.type == "FeatureCollection" and self.features is not None:
            line_string_points: list[ProbePoint] = []
            point_points: list[ProbePoint] = []
            point_points_times: list[list[str] | None] = []
            for f in self.features:
                if f.geometry.type == "LineString":
                    line_string_points.extend(f.geometry.as_probe_points())
                    self.times = f.properties.get("times") if f.properties else None
                    break  # Only one LineString is allowed, so we can stop after the first one
                elif f.geometry.type == "Point":
                    point_points.append(f.geometry.as_probe_point())
                    point_points_times.append(
                        f.properties.get("times") if f.properties else None
                    )

            if line_string_points:
                self.path = line_string_points
            elif point_points:
                self.points = point_points
                self.point_times = point_points_times

        if self.path is not None:
            self.is_path = True
            if not self.times:
                raise PathMissingTimes()
            if len(self.times) != len(self.path):
                raise PathInvalidTimesLength(self.times, len(self.path))
            invalid_times = [t for t in self.times if "/" in t]
            if invalid_times:
                raise PathDoesNotSupportTimeRanges(invalid_times)
            # A trajectory is just a series with exactly one time per point.
            self.points = self.path
            self.point_times = [[t] for t in self.times]
        elif not self.points:
            raise MultiProbeBodyMissingPoint()
        elif self.point_times is None:
            self.point_times = [None] * len(self.points)

        for pt_times in self.point_times:
            if pt_times:
                invalid = [t for t in pt_times if "/" in t]
                if invalid:
                    raise PointTimesDoNotSupportTimeRanges(invalid)

        if self.is_path and any(
            pt_times is None or len(pt_times) != 1 for pt_times in self.point_times
        ):
            raise PathInvalidTimesLength(
                [t for pt_times in self.point_times for t in (pt_times or [])],
                len(self.points),
            )

        return self


class ExtractPolygonBody(BaseModel):
    """Body of the polygon extraction: `polygon` is a GeoJSON Polygon or
    MultiPolygon geometry (holes allowed), a Feature holding one, or a
    FeatureCollection of such features (e.g. neighbouring municipalities)."""

    polygon: dict

    @model_validator(mode="after")
    def resolve_geometry(self) -> "ExtractPolygonBody":
        if self.polygon.get("type") != "FeatureCollection":
            self.polygon = _resolve_polygon(self.polygon)
            return self

        features = self.polygon.get("features")
        if not isinstance(features, list) or not features:
            raise InvalidPolygon("the FeatureCollection has no features.")
        resolved = []
        for index, feature in enumerate(features):
            if not isinstance(feature, dict) or feature.get("type") != "Feature":
                raise InvalidPolygon("it is not a GeoJSON Feature.", feature_index=index)
            try:
                geometry = _resolve_polygon(feature)
            except InvalidPolygon as e:
                raise InvalidPolygon(e.reason, feature_index=index) from e
            resolved.append({"type": "Feature", "geometry": geometry})
        self.polygon = {"type": "FeatureCollection", "features": resolved}
        return self


def _resolve_polygon(polygon: dict) -> dict:
    """Bare GeoJSON geometry of a Polygon, a MultiPolygon or a Feature holding one."""
    if polygon.get("type") == "Feature":
        polygon = polygon.get("geometry")
        if not isinstance(polygon, dict):
            raise InvalidPolygon("the Feature has no geometry.")
    if polygon.get("type") not in ("Polygon", "MultiPolygon"):
        raise InvalidPolygon(
            "'polygon' must be a GeoJSON Polygon or MultiPolygon geometry, a Feature holding one, "
            f"or a FeatureCollection of such features (got '{polygon.get('type')}')."
        )
    return {"type": polygon["type"], "coordinates": polygon.get("coordinates")}
