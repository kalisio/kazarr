"""
test_extract_multiple_variables.py — Extraction of several variables at once
(`variables=U&variables=V`, e.g. the u and v components of the wind).

Each multi-variable extraction is compared with the single-variable extractions
of its variables: same coordinates (or mesh), and the same values for each
variable, on:
- a regular grid with levels (2D slice, 3D volume, bounding box, polygon,
  time / spatial reductions, raw / GeoJSON / mesh, interpolated mesh tiles),
- a structured irregular grid whose variables have nulls at different points
  (interpolated separately, the others together).
"""

import os

import numpy as np
import pytest
import xarray as xr
from fastapi.testclient import TestClient
from test_barycentric import DATASET_NAME as CURVILINEAR_NAME
from test_barycentric import TIMES as CURVILINEAR_TIMES
from test_barycentric import write_and_convert

import utils
from src.processing import interpolation

TMP_FOLDER = os.environ.get("TEST_TMP_FOLDER", "test/tests_tmp")

REGULAR_NAME = "multi_variables_regular_grid"
TIMES = ["2026-01-01", "2026-01-02", "2026-01-03"]
LEVELS = [10.0, 20.0, 30.0]
LATS = np.round(np.arange(45.1, 46.05, 0.1), 2)  # 10
LONS = np.round(np.arange(10.1, 11.55, 0.1), 2)  # 15
VARIABLES = ["U", "V"]
MULTI = "variables=U&variables=V"

BBOX = "lon_min=10.25&lat_min=45.25&lon_max=10.85&lat_max=45.65"
POLYGON = {
    "type": "Polygon",
    "coordinates": [
        [[10.05, 45.05], [11.55, 45.05], [11.55, 46.05], [10.05, 45.05]]
    ],
}


def assert_same_values(multi, single, var):
    np.testing.assert_allclose(
        np.array(multi, dtype=float), np.array(single, dtype=float), equal_nan=True
    )


def assert_same_as_single(multi: dict, singles: dict, format: str):
    """The multi-variable result `multi` holds, for each variable, the result of
    its single-variable extraction (`singles[var]`)."""
    for var, single in singles.items():
        if format == "geojson":
            assert len(multi["features"]) == len(single["features"])
            for f_multi, f_single in zip(
                multi["features"], single["features"], strict=True
            ):
                assert f_multi["geometry"] == f_single["geometry"]
                assert_same_values(
                    f_multi["properties"][var], f_single["properties"][var], var
                )
            assert (
                multi["properties"]["variables"][var]
                == single["properties"]["variables"][var]
            )
        elif format == "mesh":
            assert multi["vertices"] == single["vertices"]
            assert multi["indices"] == single["indices"]
            assert multi["resolution_factor"] == single["resolution_factor"]
            assert_same_values(multi["values"][var], single["values"], var)
            assert multi["variables"][var]["bounds"] == single["bounds"]
        else:
            for key in ("shape", "longitudes", "latitudes", "levels", "times"):
                assert multi.get(key) == single.get(key), key
            assert_same_values(multi["values"][var], single["values"][var], var)
            assert multi["variables"][var] == single["variables"][var]


def extract(client, name, query, polygon=None):
    url = f"/datasets/{name}/extract?{query}"
    if polygon is not None:
        return client.post(url, json={"polygon": polygon})
    return client.get(url)


def check_multi(client, name, query, variables, polygon=None):
    response = extract(
        client,
        name,
        "&".join(f"variables={v}" for v in variables) + f"&{query}",
        polygon,
    )
    assert response.status_code == 200, response.text
    multi = response.json()
    singles = {}
    for var in variables:
        response = extract(client, name, f"variable={var}&{query}", polygon)
        assert response.status_code == 200, response.text
        singles[var] = response.json()
    format = "raw"
    for fmt in ("geojson", "mesh"):
        if f"format={fmt}" in query:
            format = fmt
    if "spatial_reduce" in query:
        # Reduced values: one per variable, the counts per variable
        reduced = multi["properties"] if format == "geojson" else multi
        for var, single in singles.items():
            single_props = single["properties"] if format == "geojson" else single
            assert (
                reduced["spatial_reduce"]["count"][var]
                == single_props["spatial_reduce"]["count"]
            )
    else:
        assert_same_as_single(multi, singles, format)
    return multi


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_scattered_interpolation_of_stacked_variables():
    """Interpolated together or one by one: the same values, the variables
    with nulls at different points being interpolated separately."""
    rng = np.random.default_rng(0)
    lons, lats = rng.uniform(0, 10, 200), rng.uniform(0, 10, 200)
    u = np.sin(lons) + lats
    v = np.cos(lats) * lons
    w = u.copy()
    w[:10] = np.nan
    xi, yi = np.meshgrid(np.linspace(1, 9, 7), np.linspace(1, 9, 5), indexing="ij")
    for method, params in [
        ("linear", {}),
        ("nearest", {}),
        ("cubic", {}),
        ("idw", {"radius": 2.0}),
        ("rbf", {}),
    ]:
        together = interpolation._interpolate_scattered(
            interpolation.apply_spatial_interpolation_irregular_grid,
            [u, v, w],
            source_lons=lons,
            source_lats=lats,
            target_lon_mesh=xi,
            target_lat_mesh=yi,
            method=method,
            **params,
        )
        for values, result in zip([u, v, w], together, strict=True):
            alone = interpolation.apply_spatial_interpolation_irregular_grid(
                lons, lats, values, xi, yi, method=method, **params
            )
            assert result.shape == xi.shape
            np.testing.assert_allclose(result, alone, equal_nan=True)


# ---------------------------------------------------------------------------
# Regular grid with levels
# ---------------------------------------------------------------------------


@pytest.mark.RegularGrid
class TestMultipleVariablesRegularGrid:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    def test_generate_and_convert_dataset(self, convert):
        t, z, y, x = np.meshgrid(
            np.arange(len(TIMES)),
            np.array(LEVELS),
            LATS,
            LONS,
            indexing="ij",
        )
        dims = ("time", "height", "lat", "lon")
        ds = xr.Dataset(
            {
                "U": (dims, 10.0 * x - 3.0 * y + 0.1 * z + t, {"units": "m/s"}),
                "V": (dims, np.sin(x) * np.cos(y) + 0.01 * z - t, {"units": "m/s"}),
                # Not on the same grid: no level
                "T2": (("time", "lat", "lon"), (x + y)[:, 0]),
            },
            coords={
                "time": np.array(TIMES, dtype="datetime64[ns]"),
                "height": LEVELS,
                "lat": LATS,
                "lon": LONS,
            },
        )
        nc_path = os.path.join(TMP_FOLDER, f"{REGULAR_NAME}.nc")
        ds.to_netcdf(nc_path)
        output_path = os.path.join(TMP_FOLDER, f"{REGULAR_NAME}.zarr")
        convert(
            input_path=nc_path,
            output_path=output_path,
            config={
                "variables": {
                    "lon": "lon",
                    "lat": "lat",
                    "time": "time",
                    "level": "height",
                },
                "pipelines": {"preprocess": ["load_from_netcdf", "unify_chunks", "save"]},
                "version": 2,
            },
            mesh_type="regular",
        )
        assert os.path.exists(output_path)

    @pytest.mark.parametrize(
        "query",
        [
            "time=2026-01-02&level=20",
            "level=20",  # every time step
            "time=2026-01-02&level=15",  # interpolated level
            f"time=2026-01-02&level=20&{BBOX}",
            f"time=2026-01-02&level=20&{BBOX}&inside_only=false",
            "time=2026-01-02&level=20&resolution_limit=5",
            "time=2026-01-02&level=20&format=geojson",
            "time=2026-01-02&level=20&format=mesh",
            f"time=2026-01-02&level=20&format=mesh&{BBOX}",
            "time=2026-01-02&level=20&format=mesh&mesh_tile_size=8",
            "time=2026-01-02&level=20&mesh_data_mapping=cells&inside_only=false",
            "time=2026-01-01/2026-01-03&level=20&time_reduce=mean",
            "time=2026-01-01/2026-01-03&level=20&time_reduce=delta",
            "time=2026-01-02&is_3d=true",
            f"time=2026-01-02&is_3d=true&{BBOX}&level_min=15",
            "time=2026-01-02&is_3d=true&format=mesh",
            "time=2026-01-02&is_3d=true&format=mesh&mesh_tile_size=6",
            "time=2026-01-02&level=20&spatial_reduce=mean",
            f"level=20&spatial_reduce=max&{BBOX}",
            f"time=2026-01-02&level=20&spatial_reduce=min&{BBOX}&format=geojson",
            "time=2026-01-01/2026-01-03&level=20&time_reduce=sum&spatial_reduce=sum",
        ],
    )
    def test_same_as_single_variables(self, client: TestClient, query):
        check_multi(client, REGULAR_NAME, query, VARIABLES)

    @pytest.mark.parametrize(
        "query",
        [
            "time=2026-01-02&level=20",
            "time=2026-01-02&level=20&format=geojson",
            "time=2026-01-02&level=20&format=mesh&mesh_tile_size=8",
            "level=20&spatial_reduce=mean",
        ],
    )
    def test_polygon(self, client: TestClient, query):
        check_multi(client, REGULAR_NAME, query, VARIABLES, polygon=POLYGON)

    def test_output(self, client: TestClient):
        response = client.get(
            f"/datasets/{REGULAR_NAME}/extract?{MULTI}&time=2026-01-02&level=20"
        )
        assert response.status_code == 200
        data = response.json()
        assert list(data["values"]) == VARIABLES
        assert list(data["variables"]) == VARIABLES
        assert data["variables"]["U"]["units"] == "m/s"
        n = len(LATS) * len(LONS)
        assert len(data["longitudes"]) == n
        assert all(len(data["values"][var]) == n for var in VARIABLES)

    def test_single_variable_in_list(self, client: TestClient):
        """`variables=U` alone: the same output as `variable=U`."""
        query = "time=2026-01-02&level=20&format=mesh"
        multi = extract(client, REGULAR_NAME, f"variables=U&{query}").json()
        single = extract(client, REGULAR_NAME, f"variable=U&{query}").json()
        assert multi == single

    def test_spatial_reduce_output(self, client: TestClient):
        response = client.get(
            f"/datasets/{REGULAR_NAME}/extract?{MULTI}&level=20&spatial_reduce=mean"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["shape"] == [len(TIMES)]
        assert data["spatial_reduce"]["count"] == {
            var: [len(LATS) * len(LONS)] * len(TIMES) for var in VARIABLES
        }
        assert list(data["values"]) == VARIABLES

    def test_variable_and_variables_rejected(self, client: TestClient):
        response = client.get(
            f"/datasets/{REGULAR_NAME}/extract?variable=U&{MULTI}&level=20"
        )
        assert response.status_code == 400

    def test_missing_variable(self, client: TestClient):
        response = client.get(f"/datasets/{REGULAR_NAME}/extract?level=20")
        assert response.status_code == 400

    def test_unknown_variable(self, client: TestClient):
        response = client.get(
            f"/datasets/{REGULAR_NAME}/extract?variables=U&variables=W&level=20"
        )
        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "VARIABLE_NOT_FOUND"

    def test_incompatible_variables(self, client: TestClient):
        response = client.get(
            f"/datasets/{REGULAR_NAME}/extract?variables=U&variables=T2&time=2026-01-02&level=20"
        )
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert detail["error_code"] == "INCOMPATIBLE_VARIABLES"
        assert detail["payload"]["variables"] == ["U", "T2"]


# ---------------------------------------------------------------------------
# Structured irregular grid
# ---------------------------------------------------------------------------


@pytest.mark.RadialGrid
class TestMultipleVariablesIrregularGrid:
    """F and B of the triangle_grid dataset (test_barycentric): at the second
    time step, F has a null value where B has one."""

    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    def test_generate_and_convert_dataset(self, convert):
        assert os.path.exists(write_and_convert(convert))

    @pytest.mark.parametrize(
        "query",
        [
            f"time={CURVILINEAR_TIMES[0]}",
            f"time={CURVILINEAR_TIMES[1]}",
            "",  # every time step
            f"time={CURVILINEAR_TIMES[0]}&format=geojson",
            f"time={CURVILINEAR_TIMES[0]}&format=mesh",
            f"time={CURVILINEAR_TIMES[0]}&format=mesh&mesh_tile_size=12",
            f"time={CURVILINEAR_TIMES[0]}&format=mesh&mesh_tile_size=12&interp_spatial_method=idw&interp_spatial_params=radius:0.05",
            f"time={CURVILINEAR_TIMES[1]}&spatial_reduce=mean",
            "spatial_reduce=max",
        ],
    )
    def test_same_as_single_variables(self, client: TestClient, query):
        check_multi(client, CURVILINEAR_NAME, query, ["F", "B"])

    def test_mesh_with_nulls_of_one_variable(self, client: TestClient):
        """At the second time step, F is null at a node where B has a value:
        the node is a vertex of the mesh, null for F only."""
        query = f"time={CURVILINEAR_TIMES[1]}&format=mesh"
        multi = extract(client, CURVILINEAR_NAME, f"variables=F&variables=B&{query}")
        assert multi.status_code == 200
        multi = multi.json()
        f_values = multi["values"]["F"]
        assert sum(v is None for v in f_values) == 1
        assert all(v is not None for v in multi["values"]["B"])
        assert len(f_values) == len(multi["values"]["B"]) == len(multi["vertices"]) // 3
