"""
test_capabilities.py — Spatial interpolation methods available on a dataset.

The dataset metadata lists the spatial interpolation methods of every operation
(see src/processing/capabilities.py), and the probe and extract endpoints
reject any other method. These tests check, on a dataset of every grid type,
that the metadata is right and that every listed method is accepted while every
other one is rejected with BAD_SELECTION.
"""

import os
from typing import get_args

import numpy as np
import pytest
import xarray as xr
from fastapi.testclient import TestClient
from test_polar_bilinear import convert_sample, lonlat, polar_metadata, write_sample

import utils
from src.processing import capabilities
from src.schemas.requests import SpatialInterpolationMethod

TMP_FOLDER = os.environ.get("TEST_TMP_FOLDER", "test/tests_tmp")
TIME = "2026-01-01"
ALL_METHODS = get_args(SpatialInterpolationMethod)

REGULAR = "capabilities_regular"
STRUCTURED = "capabilities_structured_irregular_levels"
POINT_LIST = "capabilities_point_list"
POLAR = "capabilities_polar"

# Probe location inside the grid of every dataset (lon, lat), the polar one
# being set once the dataset is converted
PROBES = {
    REGULAR: (1.5, 41.5),
    STRUCTURED: (1.5, 41.5),
    POINT_LIST: (1.0, 41.0),
}
# Probes on datasets with levels need a level, or a level index for the
# horizontal probes
HORIZONTAL_PROBE = {REGULAR: "&level=100", STRUCTURED: "&k=0"}


def convert_dataset(convert, name, ds, variables):
    nc_path = os.path.join(TMP_FOLDER, f"{name}.nc")
    ds.to_netcdf(nc_path)
    convert(
        input_path=nc_path,
        output_path=os.path.join(TMP_FOLDER, f"{name}.zarr"),
        config={
            "variables": {"time": "time", **variables},
            "pipelines": {"preprocess": ["load_from_netcdf", "unify_chunks", "save"]},
            "version": 2,
        },
    )


def regular_dataset():
    lon = np.linspace(0.0, 4.0, 5)
    lat = np.linspace(40.0, 44.0, 5)
    height = np.array([0.0, 100.0, 200.0, 300.0])
    values = (
        lon[np.newaxis, np.newaxis, :]
        + lat[np.newaxis, :, np.newaxis]
        + height[:, np.newaxis, np.newaxis] / 100.0
    )
    return xr.Dataset(
        {"V": (("time", "height", "lat", "lon"), values[np.newaxis])},
        coords={
            "time": np.array([TIME], dtype="datetime64[ns]"),
            "height": height,
            "lat": lat,
            "lon": lon,
        },
    )


def structured_dataset():
    """Curvilinear grid with levels defined on the grid nodes."""
    k, y, x = np.meshgrid(np.arange(3.0), np.arange(5.0), np.arange(5.0), indexing="ij")
    lon = x + 0.1 * y
    lat = 40.0 + y + 0.1 * x
    z = k * 100.0 + 5.0 * x
    values = lon + lat + z / 100.0
    dims = ("k", "y", "x")
    return xr.Dataset(
        {
            "V": (("time", *dims), values[np.newaxis]),
            "lon": (dims, lon),
            "lat": (dims, lat),
            "z": (dims, z),
        },
        coords={"time": np.array([TIME], dtype="datetime64[ns]")},
    )


def point_list_dataset():
    lon = np.array([0.0, 1.0, 2.0, 3.0, 0.5, 2.5])
    lat = np.array([40.0, 41.0, 42.0, 43.0, 42.5, 40.5])
    return xr.Dataset(
        {
            "V": (("time", "n"), (lon + lat)[np.newaxis]),
            "lon": (("n",), lon),
            "lat": (("n",), lat),
        },
        coords={"time": np.array([TIME], dtype="datetime64[ns]")},
    )


def metadata(client, name):
    response = client.get(f"/datasets/{name}/metadata")
    assert response.status_code == 200
    return response.json()


def probe(client, name, method, level=None, extra=""):
    lon, lat = PROBES[name]
    variable = "F" if name == POLAR else "V"
    query = (
        f"/datasets/{name}/probe?variables={variable}&lon={lon}&lat={lat}"
        f"&interp_spatial_method={method}"
    )
    if name != POLAR:
        query += f"&time={TIME}"
    if level is not None:
        query += f"&level={level}"
    return client.get(query + extra)


def extract(client, name, method, level=None, volume=False):
    query = (
        f"/datasets/{name}/extract?variable=V&time={TIME}&format=mesh"
        f"&mesh_tile_size=8&interp_spatial_method={method}"
    )
    if level is not None:
        query += f"&level={level}"
    if volume:
        query += "&is_3d=true"
    return client.get(query)


def assert_accepted_iff_listed(responses, listed):
    for method, response in responses.items():
        if method in listed:
            assert response.status_code == 200, (method, response.json())
        else:
            assert response.status_code == 400, method
            detail = response.json()["detail"]
            assert detail["error_code"] == "BAD_SELECTION", method
            assert f"'{method}' is not available" in detail["message"]


@pytest.mark.Capabilities
class TestCapabilities:
    @pytest.fixture(scope="class", autouse=True)
    def datasets(self, convert):
        convert_dataset(
            convert,
            REGULAR,
            regular_dataset(),
            {"lon": "lon", "lat": "lat", "level": "height"},
        )
        convert_dataset(
            convert,
            STRUCTURED,
            structured_dataset(),
            {"lon": "lon", "lat": "lat", "level": "z"},
        )
        convert_dataset(
            convert, POINT_LIST, point_list_dataset(), {"lon": "lon", "lat": "lat"}
        )
        write_sample("radial_grid.nc", POLAR)
        convert_sample(convert, POLAR)
        PROBES[POLAR] = lonlat(
            polar_metadata(POLAR)["polar_grid"]["center"], 20.0, 6000.0
        )
        yield
        utils.cleanup_test_files()

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def test_metadata_regular(self, client: TestClient):
        data = metadata(client, REGULAR)
        assert data["grid"] == {"type": "regular", "polar": False, "levels": "regular"}
        spatial = data["interpolation"]["spatial"]
        assert spatial["probe"] == {
            "methods": ["nearest", "linear", "barycentric"],
            "default": "nearest",
            "interp_spatial_default": "linear",
        }
        assert spatial["probe_at_level"]["methods"] == [
            "nearest",
            "linear",
            "barycentric",
        ]
        assert spatial["extract"]["methods"] == ["nearest", "linear", "cubic"]
        assert spatial["extract_volume"]["methods"] == ["nearest", "linear", "cubic"]
        vars_ = data["interpolation"]["vars"]
        assert "linear" in vars_["methods"]
        assert vars_["default"] == "nearest"
        assert vars_["interp_default"] == "linear"

    def test_metadata_structured_irregular_levels(self, client: TestClient):
        data = metadata(client, STRUCTURED)
        assert data["grid"] == {
            "type": "structured",
            "polar": False,
            "levels": "irregular",
        }
        spatial = data["interpolation"]["spatial"]
        assert spatial["probe"]["methods"] == [
            "nearest",
            "linear",
            "barycentric",
            "idw",
        ]
        # No cells across the levels defined on the grid nodes
        assert spatial["probe_at_level"] == {
            "methods": ["nearest", "idw"],
            "default": "nearest",
            "interp_spatial_default": "idw",
        }
        assert spatial["extract"]["methods"] == [
            "nearest",
            "linear",
            "cubic",
            "idw",
            "rbf",
        ]
        assert spatial["extract_volume"]["methods"] == [
            "nearest",
            "linear",
            "idw",
            "rbf",
        ]

    def test_metadata_point_list(self, client: TestClient):
        data = metadata(client, POINT_LIST)
        assert data["grid"] == {"type": "point_list", "polar": False, "levels": "none"}
        spatial = data["interpolation"]["spatial"]
        assert set(spatial) == {"probe", "extract"}
        assert spatial["probe"]["methods"] == ["nearest", "idw"]
        assert spatial["probe"]["interp_spatial_default"] == "idw"

    def test_metadata_polar(self, client: TestClient):
        data = metadata(client, POLAR)
        assert data["grid"] == {"type": "structured", "polar": True, "levels": "none"}
        assert data["interpolation"]["spatial"]["probe"]["methods"] == [
            "nearest",
            "linear",
            "barycentric",
            "idw",
            "polar_bilinear",
        ]

    # ------------------------------------------------------------------
    # Every listed method is accepted, every other one is rejected
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("name", [REGULAR, STRUCTURED, POINT_LIST, POLAR])
    def test_probe_methods(self, client: TestClient, name):
        spatial = metadata(client, name)["interpolation"]["spatial"]
        extra = HORIZONTAL_PROBE.get(name, "")
        responses = {
            method: probe(client, name, method, extra=extra) for method in ALL_METHODS
        }
        assert_accepted_iff_listed(responses, spatial["probe"]["methods"])

    @pytest.mark.parametrize("name", [REGULAR, STRUCTURED])
    def test_probe_at_level_methods(self, client: TestClient, name):
        spatial = metadata(client, name)["interpolation"]["spatial"]
        responses = {
            method: probe(client, name, method, level=50.0) for method in ALL_METHODS
        }
        assert_accepted_iff_listed(responses, spatial["probe_at_level"]["methods"])

    @pytest.mark.parametrize("name", [REGULAR, STRUCTURED, POINT_LIST])
    def test_extract_methods(self, client: TestClient, name):
        spatial = metadata(client, name)["interpolation"]["spatial"]
        has_levels = "extract_volume" in spatial
        level = 50.0 if has_levels else None
        responses = {
            method: extract(client, name, method, level=level) for method in ALL_METHODS
        }
        assert_accepted_iff_listed(responses, spatial["extract"]["methods"])

    @pytest.mark.parametrize("name", [REGULAR, STRUCTURED])
    def test_extract_volume_methods(self, client: TestClient, name):
        spatial = metadata(client, name)["interpolation"]["spatial"]
        responses = {
            method: extract(client, name, method, volume=True) for method in ALL_METHODS
        }
        assert_accepted_iff_listed(responses, spatial["extract_volume"]["methods"])

    # ------------------------------------------------------------------
    # `interp_spatial=true` uses the default interpolation method of the grid
    # ------------------------------------------------------------------

    def test_interp_spatial_on_point_list_uses_idw(self, client: TestClient):
        lon, lat = PROBES[POINT_LIST]
        base = (
            f"/datasets/{POINT_LIST}/probe?variables=V&time={TIME}&lon={lon}&lat={lat}"
        )
        default = client.get(base + "&interp_spatial=true")
        idw = client.get(base + "&interp_spatial_method=idw")
        assert default.status_code == 200
        assert default.json()["values"] == idw.json()["values"]

    def test_interp_spatial_at_irregular_level_uses_idw(self, client: TestClient):
        lon, lat = PROBES[STRUCTURED]
        base = (
            f"/datasets/{STRUCTURED}/probe?variables=V&time={TIME}"
            f"&lon={lon}&lat={lat}&level=50"
        )
        default = client.get(base + "&interp_spatial=true")
        idw = client.get(base + "&interp_spatial_method=idw")
        assert default.status_code == 200
        assert default.json()["values"] == idw.json()["values"]


# ----------------------------------------------------------------------
# Unit tests
# ----------------------------------------------------------------------


def test_classify_grid():
    lon = xr.DataArray(np.zeros(3), dims=["lon"])
    lat = xr.DataArray(np.zeros(4), dims=["lat"])
    assert capabilities.classify_grid(lon, lat).type == capabilities.REGULAR_GRID

    lon = xr.DataArray(np.zeros(3), dims=["n"])
    lat = xr.DataArray(np.zeros(3), dims=["n"])
    assert capabilities.classify_grid(lon, lat).type == capabilities.POINT_LIST

    lon = xr.DataArray(np.zeros((3, 4)), dims=["y", "x"])
    lat = xr.DataArray(np.zeros((3, 4)), dims=["y", "x"])
    levels = xr.DataArray(np.zeros((2, 3, 4)), dims=["k", "y", "x"])
    grid = capabilities.classify_grid(lon, lat, levels)
    assert grid.type == capabilities.STRUCTURED_GRID
    assert grid.levels == capabilities.IRREGULAR_LEVELS
    assert not grid.polar


@pytest.mark.parametrize(
    ("leading_dims", "polar"), [({}, True), ({"elev": 1}, True), ({"elev": 3}, False)]
)
def test_classify_polar_grid(leading_dims, polar):
    lon = xr.DataArray(np.zeros((3, 4)), dims=["az", "r"])
    config = {"polar_grid": {"leading_dims": leading_dims}}
    assert capabilities.classify_grid(lon, lon, dataset_config=config).polar is polar


@pytest.mark.parametrize(("n_levels", "cubic"), [(3, False), (4, True)])
def test_cubic_needs_4_points_per_axis(n_levels, cubic):
    lon = xr.DataArray(np.zeros(5), dims=["lon"])
    lat = xr.DataArray(np.zeros(5), dims=["lat"])
    levels = xr.DataArray(np.zeros(n_levels), dims=["height"])
    grid = capabilities.classify_grid(lon, lat, levels)
    methods = capabilities.spatial_methods(grid, capabilities.EXTRACT)
    assert ("cubic" in methods) is cubic


def test_polar_bilinear_rejection_explains_missing_metadata():
    grid = capabilities.GridInfo(type=capabilities.STRUCTURED_GRID)
    with pytest.raises(Exception, match="needs polar grid metadata"):
        capabilities.resolve_spatial_method(
            grid, capabilities.PROBE, "polar_bilinear", explicit=True
        )


def test_explicit_linear_is_not_replaced():
    grid = capabilities.GridInfo(type=capabilities.POINT_LIST)
    assert (
        capabilities.resolve_spatial_method(
            grid, capabilities.PROBE, "linear", explicit=False
        )
        == "idw"
    )
    with pytest.raises(Exception, match="'linear' is not available"):
        capabilities.resolve_spatial_method(
            grid, capabilities.PROBE, "linear", explicit=True
        )
