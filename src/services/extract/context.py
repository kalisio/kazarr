"""Context shared by the steps of an extraction.

It extends the context common to the services (see common.py: request,
dataset, `vars`, `query`, `bounding_box`, output), split by concern, each
part being filled by a few steps only:

- `params`: the extraction parameters, as received (never modified by the steps);
- `selection`: the polygon of the selection, and whether only the points
  inside it are returned;
- `time`: the time selection;
- `grid`: the type of grid and how it is read (see grids.py);
- `window`: the part of the grid that is read (indices, decimation);
- `data`: the coordinates and values, transformed by the steps.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

from src.processing.contexts import GridIndices, TimeRange
from src.services.common import ServiceContext

if TYPE_CHECKING:
    from src.services.extract.grids import GridAccess


@dataclass
class ExtractParams:
    """The extraction parameters, as received."""

    variables: list[str]
    time: str | None
    level: float | None
    format: str

    @property
    def variable(self) -> str:
        """The reference variable: dimensions and vertical coordinate of the
        grid (all the variables share them)."""
        return self.variables[0]


@dataclass
class Selection:
    # Parsed polygon (its bounds being the bounding box), or None
    polygon: Any = None
    # Only the points inside the selection are returned (else the whole window)
    inside_only: bool = True


@dataclass
class TimeSelection:
    time_range: TimeRange = field(default_factory=TimeRange)
    # Time range bounded to the dataset time extent
    bounded: TimeRange | None = None
    # Time steps of the dataset in the range
    values: list = field(default_factory=list)
    # Several time steps returned (a time dimension in the output)
    is_multi_time: bool = False
    # Time steps used by the time reduction
    reduce_times: list | None = None


@dataclass
class GridShape:
    has_levels: bool = False
    has_regular_level: bool = False
    # Levels stored as a 3D variable: interpolated by a custom step
    has_irregular_level: bool = False
    # A volume is requested
    is_3d: bool = False
    # Every level is read (volume, or irregular level to interpolate)
    is_3d_grid: bool = False
    is_regular_grid: bool = False
    is_point_list: bool = False
    spatial_method: str | None = None
    spatial_params: dict = field(default_factory=dict)
    index_padding: int = 2
    spatial_padding: float = 1.0
    # How the grid is cropped and read, depending on its type
    access: "GridAccess | None" = None


@dataclass
class Window:
    """Part of the grid that is read."""

    indices: GridIndices = field(default_factory=GridIndices)
    step_row: int = 1
    step_col: int = 1
    level_min: int = 0
    level_max: int = 0
    step_level: int = 1

    @property
    def rows(self) -> slice:
        return slice(self.indices.row_min, self.indices.row_max + 1, self.step_row)

    @property
    def cols(self) -> slice:
        return slice(self.indices.col_min, self.indices.col_max + 1, self.step_col)

    @property
    def levels(self) -> slice:
        return slice(self.level_min, self.level_max + 1, self.step_level)


@dataclass
class Fields:
    """Coordinates and values of the extraction, transformed by the steps."""

    # Coordinates of the dataset (after the fixed coordinates selection)
    lons_in: np.ndarray | None = None
    lats_in: np.ndarray | None = None
    levels_in: xr.DataArray | None = None
    # Coordinates cropped by the bounding box of irregular grids
    lons_bbox: np.ndarray | None = None
    lats_bbox: np.ndarray | None = None
    # Coordinates of the extracted values
    lons: np.ndarray | None = None
    lats: np.ndarray | None = None
    levels: np.ndarray | None = None
    lons_1d: np.ndarray | None = None
    lats_1d: np.ndarray | None = None
    levels_1d: np.ndarray | None = None
    # One array of values per variable
    values: list = field(default_factory=list)
    # Points inside the selection (None: all of them)
    mask: np.ndarray | None = None


@dataclass(kw_only=True)
class ExtractContext(ServiceContext):
    params: ExtractParams
    selection: Selection = field(default_factory=Selection)
    time: TimeSelection = field(default_factory=TimeSelection)
    grid: GridShape = field(default_factory=GridShape)
    window: Window = field(default_factory=Window)
    data: Fields = field(default_factory=Fields)
    global_props: dict = field(default_factory=dict)

    @property
    def lazy_reduce(self) -> bool:
        """With a spatial reduction, the values stay lazy (dask) until reduced,
        so that they are loaded and reduced chunk by chunk instead of all at
        once. The custom vertical interpolation of irregular levels needs them
        in memory."""
        return self.config.spatial_reduce is not None and not (
            self.grid.has_irregular_level and self.query.level is not None
        )
