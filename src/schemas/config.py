from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class MeshConfig(BaseModel):
    tile_shape: tuple[int, int] | None = None
    data_mapping: Literal["vertices", "cells"] = "vertices"


# Default method used when interpolation is requested through a boolean
# (`interp_time`, `interp_vars`, `interp_spatial=true`) without an explicit method
DEFAULT_INTERPOLATION_METHOD = "linear"


class InterpolationVarsConfig(BaseModel):
    items: list[str] = Field(default_factory=list)
    time: bool = False
    # None = not given: resolved by InterpolationConfig (see below)
    method: str | None = None
    params: dict[str, Any] | None = Field(default_factory=dict)


class InterpolationSpatialConfig(BaseModel):
    # `interp_spatial`: None = not given, True = interpolate, False = strict
    # (no interpolation, and for probes on point lists, the probe must match
    # one of the points)
    enabled: bool | None = None
    # None = not given: resolved by InterpolationConfig (see below)
    method: str | None = None
    # Whether `method` was given, or derived from `interp_spatial` (see below)
    explicit_method: bool = False
    # Setting padding to 1.0 as default in spatial interpolation parameters
    params: dict[str, Any] | None = Field(default_factory=lambda: {"padding": 1.0})

    @property
    def strict(self) -> bool:
        """Strict mode: `interp_spatial=false` with no method other than
        nearest (an explicit method wins over `interp_spatial`)."""
        return self.enabled is False and self.method == "nearest"


class InterpolationConfig(BaseModel):
    vars: InterpolationVarsConfig = Field(default_factory=InterpolationVarsConfig)
    spatial: InterpolationSpatialConfig = Field(
        default_factory=InterpolationSpatialConfig
    )

    @model_validator(mode="after")
    def resolve_methods(self):
        """Resolve the effective interpolation methods, with this priority:
        explicit method > interpolation booleans > nearest.

        - vars: interpolating the time (`interp_time`) or some variables
          (`interp_vars`) without a method means linear interpolation.
        - spatial: `interp_spatial=true` without a method means linear,
          `interp_spatial=false` or no `interp_spatial` means nearest.
        """
        if self.vars.method is None:
            self.vars.method = (
                DEFAULT_INTERPOLATION_METHOD
                if self.vars.time or self.vars.items
                else "nearest"
            )
        # Kept when given, e.g. when a resolved config is validated again
        if "explicit_method" not in self.spatial.model_fields_set:
            self.spatial.explicit_method = self.spatial.method is not None
        if self.spatial.method is None:
            self.spatial.method = (
                DEFAULT_INTERPOLATION_METHOD if self.spatial.enabled else "nearest"
            )
        return self


TimeReduceMethod = Literal["delta", "sum", "mean", "min", "max"]


class ExtractionConfig(BaseModel):
    bbox: tuple[float | None, ...] | None = None
    # GeoJSON Polygon or MultiPolygon geometry, or FeatureCollection of them:
    # only the points inside (at least one of the features) are kept
    polygon: dict[str, Any] | None = None
    is_3d: bool = False
    time_reduce: TimeReduceMethod | None = None
    # Reduction of the selected points into a single value (per time step).
    # Same methods as time_reduce, 'delta' is rejected (see extraction.extract).
    spatial_reduce: TimeReduceMethod | None = None
    # Only the points inside the selection are returned (as a list of points),
    # instead of the grid of the bounding box with nulls outside.
    # None: True, except with format='mesh' (see extraction.extract)
    inside_only: bool | None = None
    as_dims: list[str] | None = Field(default_factory=list)
    resolution_limit: float | None = None
    mesh: MeshConfig = Field(default_factory=MeshConfig)
    interpolation: InterpolationConfig = Field(default_factory=InterpolationConfig)

    def __repr_args__(self):
        # The config is logged (performance logs): summarize the polygon
        # instead of dumping all its coordinates.
        for name, value in super().__repr_args__():
            if name == "polygon" and value is not None:
                value = _summarize_geometry(value)
            yield name, value


def _summarize_geometry(geometry: dict[str, Any]) -> str:
    """'<type>(<n> ring(s), <n> vertices)', e.g. 'Polygon(2 rings, 42 vertices)'.
    For a FeatureCollection, the rings and vertices of all its features."""

    def rings(coordinates, depth):
        # Polygon: list of rings (depth 1), MultiPolygon: list of polygons (depth 2)
        if not isinstance(coordinates, list):
            return []
        if depth == 1:
            return [r for r in coordinates if isinstance(r, list)]
        return [r for c in coordinates for r in rings(c, depth - 1)]

    geometry_type = geometry.get("type", "?")
    if geometry_type == "FeatureCollection":
        geometries = [feature["geometry"] for feature in geometry["features"]]
    else:
        geometries = [geometry]
    all_rings = [
        ring
        for g in geometries
        for ring in rings(g.get("coordinates"), 2 if g.get("type") == "MultiPolygon" else 1)
    ]
    vertices = sum(len(r) for r in all_rings)
    summary = f"{len(all_rings)} ring{'s' if len(all_rings) != 1 else ''}, {vertices} vertices"
    if geometry_type == "MultiPolygon":
        parts = len(geometry.get("coordinates") or [])
        summary = f"{parts} part{'s' if parts != 1 else ''}, " + summary
    elif geometry_type == "FeatureCollection":
        count = len(geometries)
        summary = f"{count} feature{'s' if count != 1 else ''}, " + summary
    return f"{geometry_type}({summary})"


class MeshExtractionConfig(ExtractionConfig):
    variable: str | None = None
    level_variable: str | None = None
