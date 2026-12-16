"""How each type of grid is cropped and read.

The type of grid is resolved once (see `grid_access`): the steps then call
its access instead of testing the type of grid at each stage.

- `crop`: window of the grid inside the bounding box (indices);
- `read`: values of a variable in the window;
- `coords`: coordinates of the values read.
"""

import dask.array as dask_array
import numpy as np
import xarray as xr

from src.processing import bbox
from src.services.extract.context import ExtractContext


def _load(ctx: ExtractContext, da: xr.DataArray):
    """Values of the selection: kept lazy (dask) for a lazy spatial reduction."""
    if ctx.lazy_reduce and isinstance(da.data, dask_array.Array):
        return da.data
    return da.values


def _crop_irregular(ctx: ExtractContext, lons, lats, is_regular_grid: bool):
    """Bounding box of a grid with 2D coordinates (or of a regular grid
    without bounding box): the cropped coordinates are kept for `coords`."""
    data, grid = ctx.data, ctx.grid
    data.lons_bbox, data.lats_bbox, ctx.window.indices = (
        bbox.apply_irregular_bounding_box(
            lons,
            lats,
            ctx.selection.bounding_box,
            is_regular_grid,
            grid.spatial_padding,
            _index_padding(ctx),
        )
    )


def _index_padding(ctx: ExtractContext) -> int:
    return ctx.grid.index_padding if ctx.params.format == "mesh" else 0


class GridAccess:
    def crop_label(self, ctx: ExtractContext) -> str:
        raise NotImplementedError

    def crop(self, ctx: ExtractContext) -> None:
        raise NotImplementedError

    def read(self, ctx: ExtractContext, da: xr.DataArray) -> tuple[np.ndarray, bool]:
        """Values of the window, and whether a size-1 level axis was squeezed out."""
        raise NotImplementedError

    def coords(self, ctx: ExtractContext) -> None:
        raise NotImplementedError


class PointListAccess(GridAccess):
    def crop_label(self, ctx):
        return "Point list: apply bounding box"

    def crop(self, ctx):
        ctx.window.indices = bbox.apply_point_list_bounding_box(
            ctx.data.lons_in, ctx.data.lats_in, ctx.selection.bounding_box
        )

    def read(self, ctx, da):
        point_indices = ctx.window.indices.point_indices
        vals = _load(ctx, da)
        if vals.ndim == 0:
            vals = vals.reshape(1)
        if ctx.time.is_multi_time and ctx.config.time_reduce is None:
            if vals.ndim == 1:
                # Point selection collapsed spatial dimension for a single point.
                return vals[:, np.newaxis], False
            return vals[:, point_indices], False
        return vals[point_indices], False

    def coords(self, ctx):
        point_indices = ctx.window.indices.point_indices
        ctx.data.lons = ctx.data.lons_in[point_indices]
        ctx.data.lats = ctx.data.lats_in[point_indices]


class Grid2DAccess(GridAccess):
    """Values read as (..., rows, cols)."""

    def read(self, ctx, da):
        w = ctx.window
        vals = _load(ctx, da[..., w.rows, w.cols])
        # Squeeze out a trailing size-1 level when doing 2D extraction from a dataset that has levels
        if not ctx.grid.is_3d and vals.ndim >= 3 and vals.shape[-3] == 1:
            return vals.squeeze(axis=-3), True
        return vals, False


class RegularGridAccess(Grid2DAccess):
    """1D longitude and latitude, on their own dimensions."""

    def crop_label(self, ctx):
        if ctx.selection.bounding_box.has_bb:
            return "Regular grid: apply bounding box"
        return "Unstructured grid: apply bounding box"

    def crop(self, ctx):
        data = ctx.data
        if ctx.selection.bounding_box.has_bb:
            ctx.window.indices = bbox.apply_regular_grid_bounding_box(
                data.lons_in, data.lats_in, ctx.selection.bounding_box, _index_padding(ctx)
            )
        else:
            _crop_irregular(ctx, data.lons_in, data.lats_in, True)

    def read(self, ctx, da):
        if not ctx.grid.is_3d_grid:
            return super().read(ctx, da)
        w = ctx.window
        if da.ndim >= 3:
            vals = _load(ctx, da[w.levels, w.rows, w.cols])
        else:
            vals = _load(ctx, da[..., w.rows, w.cols])
        # Transpose from (nz, ny, nx) → (nx, ny, nz) to match meshgrid(lons, lats, levels, indexing="ij")
        return vals.transpose(2, 1, 0), False

    def coords(self, ctx):
        data, w = ctx.data, ctx.window
        data.lons_1d = data.lons_in[w.cols]
        data.lats_1d = data.lats_in[w.rows]
        if ctx.grid.is_3d and data.levels_1d is not None:
            data.lons, data.lats, data.levels = np.meshgrid(
                data.lons_1d, data.lats_1d, data.levels_1d, indexing="ij"
            )
        else:
            data.lons, data.lats = np.meshgrid(data.lons_1d, data.lats_1d)


class Irregular3DGridAccess(GridAccess):
    """2D (or 3D) longitude and latitude, every level being read."""

    def crop_label(self, ctx):
        return "Irregular 3D grid: apply bounding box"

    def crop(self, ctx):
        lons, lats = ctx.data.lons_in, ctx.data.lats_in
        _crop_irregular(
            ctx,
            lons[0] if lons.ndim == 3 else lons,
            lats[0] if lats.ndim == 3 else lats,
            False,
        )

    def read(self, ctx, da):
        w = ctx.window
        levels = w.levels if ctx.grid.has_regular_level else slice(None)
        return _load(ctx, da[..., levels, w.rows, w.cols]), False

    def coords(self, ctx):
        data, w = ctx.data, ctx.window
        # Crop the full 3D coordinate arrays along spatial axes; keep all levels
        data.lons = data.lons_in[..., w.rows, w.cols]
        data.lats = data.lats_in[..., w.rows, w.cols]
        if ctx.grid.has_regular_level:
            data.levels = data.levels_1d
        else:
            data.levels = data.levels_in.values[..., w.rows, w.cols]


class UnstructuredGridAccess(Grid2DAccess):
    """2D longitude and latitude (curvilinear or unstructured grid)."""

    def crop_label(self, ctx):
        return "Unstructured grid: apply bounding box"

    def crop(self, ctx):
        _crop_irregular(ctx, ctx.data.lons_in, ctx.data.lats_in, False)

    def coords(self, ctx):
        data, w = ctx.data, ctx.window
        data.lons = data.lons_bbox[..., w.rows, w.cols]
        data.lats = data.lats_bbox[..., w.rows, w.cols]


POINT_LIST = PointListAccess()
REGULAR_GRID = RegularGridAccess()
IRREGULAR_3D_GRID = Irregular3DGridAccess()
UNSTRUCTURED_GRID = UnstructuredGridAccess()


def grid_access(ctx: ExtractContext) -> GridAccess:
    grid = ctx.grid
    if grid.is_point_list:
        return POINT_LIST
    if grid.is_regular_grid:
        return REGULAR_GRID
    if grid.is_3d_grid:
        return IRREGULAR_3D_GRID
    return UNSTRUCTURED_GRID

