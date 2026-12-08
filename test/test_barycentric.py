"""
test_barycentric.py — Barycentric interpolation of probes on structured
irregular grids (`interp_spatial_method=barycentric`): in the triangles of the grid,
each cell (j, i) being split along its (j, i)-(j+1, i+1) diagonal.

The test dataset uses the nodes of the radial_grid.nc sample (145 beams, the
last one duplicating the first one, and 25 gates up to 20 km) with:

- F, a field linear in longitude / latitude, which the interpolation
  reproduces up to the (tiny) difference between the lon/lat plane and the
  gnomonic plane where the barycentric weights are computed,
- B, a field equal to 1 at a single node and 0 elsewhere, which tells which
  diagonal splits the cells.
"""

import os

import numpy as np
import pytest
import xarray as xr
from fastapi.testclient import TestClient
from pyproj import Transformer

import utils
from src.utils.spatial import StructuredGridGeometry, lonlat_to_sphere_points

DATASET_NAME = "triangle_grid"
TMP_FOLDER = os.environ.get("TEST_TMP_FOLDER", "test/tests_tmp")
SAMPLES = os.path.join(os.path.dirname(__file__), "samples")
TIMES = ["2026-01-01", "2026-01-02"]
# Node of the B bump, and node set to NaN in F at the second time step
BUMP_NODE = (30, 8)  # (beam, gate)
NAN_NODE = (40, 12)
QUERY = "variables=F&variables=B&interp_spatial_method=barycentric"


def field(lon, lat):
    return 100.0 * lon + 50.0 * lat


def write_and_convert(convert):
    src = xr.open_dataset(os.path.join(SAMPLES, "radial_grid.nc"))
    dims = src["CoordX0"].dims  # (DimK0, DimJ0, DimI0)
    shape = src["CoordX0"].shape
    bump = np.zeros(shape)
    bump[0, BUMP_NODE[0], BUMP_NODE[1]] = 1.0
    # F is linear in the longitudes / latitudes given by the reprojection of
    # the conversion
    lons, lats = Transformer.from_crs(
        "EPSG:32631", "EPSG:4326", always_xy=True
    ).transform(src["CoordX0"].values, src["CoordY0"].values)
    values = np.stack([field(lons, lats), field(lons, lats)])
    values[1, 0, NAN_NODE[0], NAN_NODE[1]] = np.nan
    ds = xr.Dataset(
        {
            "F": (("time", *dims), values),
            "B": (("time", *dims), np.stack([bump, bump])),
            "lon": (dims, src["CoordX0"].values),
            "lat": (dims, src["CoordY0"].values),
        },
        coords={"time": np.array(TIMES, dtype="datetime64[ns]")},
    )
    nc_path = os.path.join(TMP_FOLDER, f"{DATASET_NAME}.nc")
    ds.to_netcdf(nc_path)
    output_path = os.path.join(TMP_FOLDER, f"{DATASET_NAME}.zarr")
    convert(
        input_path=nc_path,
        output_path=output_path,
        config={
            "variables": {"lon": "lon", "lat": "lat", "time": "time"},
            "reprojection": {"fromCrs": "EPSG:32631", "toCrs": "EPSG:4326"},
            "pipelines": {
                "preprocess": [
                    "load_from_netcdf",
                    "reproject_coordinates",
                    "unify_chunks",
                    "save",
                ]
            },
            "version": 2,
        },
    )
    return output_path


def nodes():
    ds = xr.open_zarr(os.path.join(TMP_FOLDER, f"{DATASET_NAME}.zarr"))
    return ds["lon"].values[0], ds["lat"].values[0]


def sphere_mix(lons, lats, weights):
    """Point of the sphere with the given barycentric weights of the nodes."""
    xyz = lonlat_to_sphere_points(np.asarray(lons), np.asarray(lats))
    p = np.asarray(weights) @ xyz
    p /= np.linalg.norm(p)
    return float(np.degrees(np.arctan2(p[1], p[0]))), float(np.degrees(np.arcsin(p[2])))


@pytest.mark.RadialGrid
class TestBarycentric:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    def probe(self, client, points, time=TIMES[0]):
        return client.post(
            f"/datasets/{DATASET_NAME}/probes?{QUERY}&time={time}",
            json={"points": [{"lon": lon, "lat": lat} for lon, lat in points]},
        )

    def test_convert_dataset(self, convert):
        assert os.path.exists(write_and_convert(convert))

    def test_probe_at_node(self, client: TestClient):
        lons, lats = nodes()
        lon, lat = float(lons[12, 7]), float(lats[12, 7])
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?{QUERY}&time={TIMES[0]}&lon={lon}&lat={lat}"
        )
        assert response.status_code == 200
        assert response.json()["values"]["F"][0] == pytest.approx(
            field(lon, lat), abs=1e-6
        )

    def test_linear_field_is_reproduced(self, client: TestClient):
        lons, lats = nodes()
        rng = np.random.default_rng(0)
        points = []
        for _ in range(50):
            # Random point of a random cell (beams 0-143, the last beam
            # duplicating the first one)
            j, i = int(rng.integers(0, 144)), int(rng.integers(0, 24))
            corners = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            weights = rng.dirichlet(np.ones(4))
            points.append(
                sphere_mix(
                    [lons[c] for c in corners], [lats[c] for c in corners], weights
                )
            )

        response = self.probe(client, points)

        assert response.status_code == 200
        values = np.array(response.json()["values"]["F"][0], dtype=float)
        expected = np.array([field(lon, lat) for lon, lat in points])
        # Cells are up to ~0.01 deg wide, i.e. ~1 in F
        np.testing.assert_allclose(values, expected, atol=1e-3)

    def test_across_the_seam(self, client: TestClient):
        """Cells between the last distinct beam and the first one."""
        lons, lats = nodes()
        corners = [(143, 10), (143, 11), (144, 11), (144, 10)]
        point = sphere_mix(
            [lons[c] for c in corners], [lats[c] for c in corners], [0.25] * 4
        )

        response = self.probe(client, [point])

        assert response.status_code == 200
        assert response.json()["values"]["F"][0][0] == pytest.approx(
            field(*point), abs=1e-3
        )

    def test_cells_split_along_the_ij_diagonal(self, client: TestClient):
        """The middle of the (j, i)-(j+1, i+1) diagonal of a cell only depends
        on these 2 nodes, the middle of the other diagonal on all 4 nodes."""
        lons, lats = nodes()
        j, i = BUMP_NODE
        # Diagonal of cell (j, i): (j, i) - (j+1, i+1). The bump node is one
        # of its ends: weight 0.5.
        on_diagonal = sphere_mix(
            [lons[j, i], lons[j + 1, i + 1]],
            [lats[j, i], lats[j + 1, i + 1]],
            [0.5, 0.5],
        )
        # Diagonal of cell (j, i - 1): (j, i - 1) - (j+1, i). The bump node is
        # off it: weight 0.
        off_diagonal = sphere_mix(
            [lons[j, i - 1], lons[j + 1, i]],
            [lats[j, i - 1], lats[j + 1, i]],
            [0.5, 0.5],
        )

        response = self.probe(client, [on_diagonal, off_diagonal])

        assert response.status_code == 200
        values = response.json()["values"]["B"][0]
        assert values[0] == pytest.approx(0.5, abs=1e-3)
        assert values[1] == pytest.approx(0.0, abs=1e-3)

    def test_nan_node_is_ignored(self, client: TestClient):
        lons, lats = nodes()
        j, i = NAN_NODE
        # Middle of the diagonal (j, i) - (j+1, i+1): only depends on its ends,
        # (j, i) being NaN at the second time step
        point = sphere_mix(
            [lons[j, i], lons[j + 1, i + 1]],
            [lats[j, i], lats[j + 1, i + 1]],
            [0.5, 0.5],
        )

        response = self.probe(client, [point], time=TIMES[1])

        assert response.status_code == 200
        expected = field(lons[j + 1, i + 1], lats[j + 1, i + 1])
        assert response.json()["values"]["F"][0][0] == pytest.approx(expected, abs=1e-3)

    def test_outside_the_grid(self, client: TestClient):
        """Probes in the empty disk around the center (before the first gate)
        or beyond the last gate are outside: there is no triangle there."""
        lons, lats = nodes()
        center = sphere_mix(lons[:144, 0], lats[:144, 0], np.full(144, 1 / 144))
        beyond = sphere_mix(
            [lons[0, -1], center[0]], [lats[0, -1], center[1]], [1.2, -0.2]
        )
        inside = sphere_mix(
            [lons[5, 5], lons[5, 6]], [lats[5, 5], lats[5, 6]], [0.5, 0.5]
        )

        for point in (center, beyond):
            response = client.get(
                f"/datasets/{DATASET_NAME}/probe?{QUERY}&time={TIMES[0]}"
                f"&lon={point[0]}&lat={point[1]}"
            )
            assert response.status_code == 400
            assert response.json()["detail"]["error_code"] == "LOCATION_OUT_OF_BOUNDS"

        response = self.probe(client, [inside, center])
        assert response.status_code == 200
        values = response.json()["values"]["F"][0]
        assert values[0] == pytest.approx(field(*inside), abs=1e-3)
        assert values[1] is None


# ----------------------------------------------------------------------
# Unit tests
# ----------------------------------------------------------------------


def small_grid():
    lon, lat = np.meshgrid(
        np.arange(4) * 0.01, 45.0 + np.arange(3) * 0.01, indexing="xy"
    )
    return lon, lat  # (J=3, I=4)


@pytest.mark.parametrize(
    ("weights", "triangle"),
    [
        # Below the diagonal (j, i)-(j+1, i+1): triangle (j, i), (j, i+1), (j+1, i+1)
        ([0.6, 0.3, 0.1, 0.0], {(1, 1), (1, 2), (2, 2)}),
        # Above it: triangle (j, i), (j+1, i), (j+1, i+1)
        ([0.6, 0.0, 0.1, 0.3], {(1, 1), (2, 1), (2, 2)}),
    ],
)
def test_locate_triangles(weights, triangle):
    lon, lat = small_grid()
    geometry = StructuredGridGeometry(lon, lat)
    corners = [(1, 1), (1, 2), (2, 2), (2, 1)]
    point = sphere_mix([lon[c] for c in corners], [lat[c] for c in corners], weights)
    query = lonlat_to_sphere_points(np.array([point[0]]), np.array([point[1]]))
    nearest = np.ravel_multi_index((1, 1), lon.shape)

    stencil = geometry.locate_triangles(query, np.array([nearest]))

    assert not stencil.outside[0]
    found = set(
        zip(stencil.indices[0][0].tolist(), stencil.indices[1][0].tolist(), strict=True)
    )
    assert found == triangle
    assert stencil.weights[0].sum() == pytest.approx(1.0)
    expected = {c: w for c, w in zip(corners, weights, strict=True)}
    for j, i, w in zip(
        stencil.indices[0][0], stencil.indices[1][0], stencil.weights[0], strict=True
    ):
        assert w == pytest.approx(expected[(j, i)], abs=1e-4)


def test_locate_triangles_outside():
    lon, lat = small_grid()
    geometry = StructuredGridGeometry(lon, lat)
    query = lonlat_to_sphere_points(np.array([0.1]), np.array([45.1]))
    nearest = np.ravel_multi_index((2, 3), lon.shape)

    stencil = geometry.locate_triangles(query, np.array([nearest]))

    assert stencil.outside[0]


def test_locate_triangles_rejects_data_on_cells():
    lon, lat = small_grid()
    with pytest.raises(ValueError):
        StructuredGridGeometry(lon, lat, data_on_cells=True).locate_triangles(
            np.zeros((1, 3)), np.array([0])
        )
