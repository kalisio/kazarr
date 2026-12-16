"""Context shared by the steps of a probe.

It extends the context common to the services (see common.py: request,
dataset, `vars`, `query`, output), split by concern:

- `params`: the probe parameters, as received (never modified by the steps);
- `times`: the time samples, one per (point, time) pair;
- `grid`: the type of grid and the spatial interpolation method;
- `idw`: the parameters of the inverse distance weighting;
- `probes`: the probes located in the grid (one per point), their
  neighbors and the probes outside the grid;
- `samples`: the batch selection of every (point, time) sample;
- `values`: the values of each variable, one per sample.

A probe is resolved once per point, then broadcast to its samples (one per
requested time): every computation is made on the flat batch of samples, only
the output differs (one series per point, a (time, point) grid or a path).
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr

from src.processing.contexts import MultiTimeRange
from src.services.common import ServiceContext


@dataclass
class ProbeParams:
    """The probe parameters, as received."""

    variables: list[str]
    points: list
    # Times shared by the points (a time, a range, or a list of them)
    time_range: str | list[str] | None
    # Times of each point (None: the shared times)
    point_times: list[list[str] | None] | None
    is_path: bool
    # A single point: its errors are raised instead of reported
    is_single_probe: bool
    format: str


@dataclass
class SampleTimes:
    time_dim: str | None = None
    # One range per sample (bounded to the dataset time extent once checked)
    time_range: MultiTimeRange | None = None
    # Number of samples of each point
    group_sizes: list[int] = field(default_factory=list)
    # Every point asked for the same times: a (time, point) grid
    is_uniform_grid: bool = False
    # Every requested time of a single probe out of bounds (raised once the
    # location is checked too, see report_outside_probes)
    deferred_out_of_bounds: dict | None = None


@dataclass
class ProbeGrid:
    longitudes: xr.DataArray | None = None
    latitudes: xr.DataArray | None = None
    lon_values: np.ndarray | None = None
    lat_values: np.ndarray | None = None
    is_regular_grid: bool = False
    has_regular_level: bool = False
    # Requested level of each point, and whether any point has one
    levels: list[float | None] = field(default_factory=list)
    with_level: bool = False
    spatial_method: str | None = None
    spatial_params: dict = field(default_factory=dict)
    use_polar: bool = False
    polar_grid: dict | None = None
    # Lon/lat arrays of 2+ dimensions sharing the same dims (curvilinear, radial...)
    is_structured_irregular_grid: bool = False
    is_point_list: bool = False
    # Linear / barycentric interpolation in the cells of a structured irregular grid
    use_cells: bool = False
    # Strict mode (`interp_spatial=false`) on a point list
    is_strict_point_list: bool = False

    @property
    def has_irregular_level_axis(self) -> bool:
        """The level is an axis of the k-d tree (levels on the grid nodes)."""
        return self.with_level and not self.has_regular_level


@dataclass
class IdwParams:
    use_knn: bool = True
    knn_k: int | None = None
    max_radius: float | None = None
    power: float = 2.0
    # Vertical units equal to 1 horizontal degree
    level_scale: float = 1.0


@dataclass
class Probes:
    """The probes, one per requested point."""

    # Per probe: lon (normalized), lat, level, fixed coords / dims, and the
    # neighbors (spatial indexers) with their weights
    points_data: list[dict] = field(default_factory=list)
    # Points of the k-d tree space (irregular grids)
    target_pts: list = field(default_factory=list)
    # k-d tree of the grid nodes (irregular grids), and its points
    tree: Any = None
    grid_points: np.ndarray | None = None
    sphere_points: np.ndarray | None = None
    # Nearest horizontal grid node of every probe
    nearest_dist: np.ndarray | None = None
    nearest_idx: np.ndarray | None = None
    cell_stencil: Any = None
    polar_stencil: Any = None
    outside_mask: np.ndarray | None = None
    # Strict mode: closest point of the list, reported with the error
    strict_nearest_point: dict | None = None


@dataclass
class Samples:
    """The (point, time) samples, selected in one batch."""

    points_data: list[dict] = field(default_factory=list)
    outside_mask: np.ndarray | None = None
    lons: list = field(default_factory=list)
    lats: list = field(default_factory=list)
    levels: list = field(default_factory=list)
    fixed_coords: dict = field(default_factory=dict)
    fixed_dims: dict = field(default_factory=dict)
    spatial_indexers: dict | None = None
    weights: xr.DataArray | None = None
    # Time of each sample (None: dataset without time)
    times: list | None = None
    time_out_of_bounds: np.ndarray | None = None
    # Samples without value: outside the grid, or time out of bounds
    ignored_mask: np.ndarray | None = None
    errors: list = field(default_factory=list)


@dataclass(kw_only=True)
class ProbeContext(ServiceContext):
    params: ProbeParams
    times: SampleTimes = field(default_factory=SampleTimes)
    grid: ProbeGrid = field(default_factory=ProbeGrid)
    idw: IdwParams = field(default_factory=IdwParams)
    probes: Probes = field(default_factory=Probes)
    samples: Samples = field(default_factory=Samples)
    # Values of each variable: (1, sample), then reshaped by the output
    values: list = field(default_factory=list)
    var_props: dict = field(default_factory=dict)

    @property
    def output_mode(self) -> str:
        """A single connected trajectory line, a (time, point) grid, or one
        independent series per requested point."""
        if self.params.is_path:
            return "path"
        if self.times.is_uniform_grid:
            return "grid"
        return "series"
