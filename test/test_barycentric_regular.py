"""
test_barycentric_regular.py — Barycentric interpolation of probes on regular
grids (`interp_spatial_method=barycentric`): in the triangles of the grid, every
cell being split along the diagonal joining its node of lower longitude and
latitude indices to its node of higher ones, as in the meshes (pyvista).

The test dataset has uneven longitudes, decreasing latitudes and 3 levels, with:

- F, a field linear in longitude / latitude / level, which the interpolation
  reproduces exactly (one node set to NaN at the second time step),
- B, a field equal to 1 at a single node and 0 elsewhere, which tells which
  diagonal splits the cells.
"""

import numpy as np
import pytest
import xarray as xr
from fastapi.testclient import TestClient
from test_capabilities import convert_dataset

import utils
from src.utils.spatial import _regular_axis_cells, regular_grid_triangle_stencil

DATASET_NAME = "barycentric_regular"
TIMES = ["2026-01-01", "2026-01-02"]
LONS = np.array([0.0, 1.0, 2.5, 4.0, 6.0])
LATS = np.array([44.0, 43.0, 41.5, 40.0])  # Decreasing
HEIGHTS = np.array([0.0, 100.0, 200.0])
# (lon index, lat index) of the B bump, and of the node set to NaN in F at the
# second time step
BUMP_NODE = (2, 1)
NAN_NODE = (1, 2)
QUERY = "variables=F&variables=B&interp_spatial_method=barycentric&level=0"


def field(lon, lat, height=0.0):
    return 100.0 * lon + 50.0 * lat + height


def dataset():
    lon = LONS[np.newaxis, np.newaxis, :]
    lat = LATS[np.newaxis, :, np.newaxis]
    height = HEIGHTS[:, np.newaxis, np.newaxis]
    f = np.broadcast_to(field(lon, lat, height), (len(HEIGHTS), len(LATS), len(LONS)))
    values = np.stack([f, f])
    values[1, :, NAN_NODE[1], NAN_NODE[0]] = np.nan
    bump = np.zeros(f.shape)
    bump[:, BUMP_NODE[1], BUMP_NODE[0]] = 1.0
    return xr.Dataset(
        {
            "F": (("time", "height", "lat", "lon"), values),
            "B": (("time", "height", "lat", "lon"), np.stack([bump, bump])),
        },
        coords={
            "time": np.array(TIMES, dtype="datetime64[ns]"),
            "height": HEIGHTS,
            "lat": LATS,
            "lon": LONS,
        },
    )


def cell_center(a, b):
    """Center of the cell of lower (lon, lat) indices (a, b)."""
    return (LONS[a] + LONS[a + 1]) / 2, (LATS[b] + LATS[b + 1]) / 2


def probe(client, lon, lat, query=QUERY, time=TIMES[0]):
    return client.get(
        f"/datasets/{DATASET_NAME}/probe?{query}&time={time}&lon={lon}&lat={lat}"
    )


@pytest.mark.RegularGrid
class TestBarycentricRegular:
    @pytest.fixture(scope="class", autouse=True)
    def converted(self, convert):
        convert_dataset(
            convert,
            DATASET_NAME,
            dataset(),
            {"lon": "lon", "lat": "lat", "level": "height"},
        )
        yield
        utils.cleanup_test_files()

    def test_node_value(self, client: TestClient):
        response = probe(client, LONS[3], LATS[2])

        assert response.status_code == 200
        values = response.json()["values"]
        assert values["F"][0] == pytest.approx(field(LONS[3], LATS[2]))
        assert values["B"][0] == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("lon", "lat"), [(0.3, 43.9), (1.7, 42.2), (3.1, 40.6), (5.9, 41.0)]
    )
    def test_linear_field_reproduced(self, client: TestClient, lon, lat):
        response = probe(client, lon, lat)

        assert response.status_code == 200
        assert response.json()["values"]["F"][0] == pytest.approx(field(lon, lat))

    @pytest.mark.parametrize(
        ("cell", "expected"),
        [
            # The bump node is on the diagonal of these cells...
            ((1, 0), 0.5),
            ((2, 1), 0.5),
            # ... and off the diagonal of these ones
            ((2, 0), 0.0),
            ((1, 1), 0.0),
        ],
    )
    def test_diagonal(self, client: TestClient, cell, expected):
        """At the center of a cell, barycentric gives the mean of the 2 nodes
        of its diagonal; linear gives the mean of its 4 nodes."""
        lon, lat = cell_center(*cell)

        barycentric = probe(client, lon, lat)
        linear = probe(client, lon, lat, query=QUERY.replace("barycentric", "linear"))

        assert barycentric.json()["values"]["B"][0] == pytest.approx(expected)
        assert linear.json()["values"]["B"][0] == pytest.approx(0.25)

    def test_level_interpolated_linearly(self, client: TestClient):
        lon, lat = 1.7, 42.2
        response = probe(client, lon, lat, query=QUERY.replace("level=0", "level=150"))

        assert response.status_code == 200
        assert response.json()["values"]["F"][0] == pytest.approx(
            field(lon, lat, 150.0)
        )

    def test_nan_node_renormalized(self, client: TestClient):
        """A missing node is skipped, the weights of the others renormalized."""
        a, b = NAN_NODE
        # Below the diagonal of the cell (a, b): triangle (a, b), (a+1, b),
        # (a+1, b+1), with (a, b) the NaN node
        s, t = 0.6, 0.2
        lon = LONS[a] + s * (LONS[a + 1] - LONS[a])
        lat = LATS[b] + t * (LATS[b + 1] - LATS[b])
        w_b, w_c = s - t, t
        expected = (
            w_b * field(LONS[a + 1], LATS[b]) + w_c * field(LONS[a + 1], LATS[b + 1])
        ) / (w_b + w_c)

        response = probe(client, lon, lat, time=TIMES[1])

        assert response.status_code == 200
        assert response.json()["values"]["F"][0] == pytest.approx(expected)

    def test_outside(self, client: TestClient):
        response = probe(client, 7.0, 42.0)

        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "LOCATION_OUT_OF_BOUNDS"

    def test_probes(self, client: TestClient):
        """Several probes at once, one of them outside the grid."""
        response = client.post(
            f"/datasets/{DATASET_NAME}/probes?variables=F&time={TIMES[0]}"
            "&interp_spatial_method=barycentric",
            json={
                "points": [
                    {"lon": 0.3, "lat": 43.9, "level": 0},
                    {"lon": 7.0, "lat": 42.0, "level": 0},
                    {"lon": 3.1, "lat": 40.6, "level": 0},
                ],
            },
        )

        assert response.status_code == 200, response.json()
        values = response.json()["values"]["F"][0]
        assert values[0] == pytest.approx(field(0.3, 43.9))
        assert values[1] is None
        assert values[2] == pytest.approx(field(3.1, 40.6))


# ----------------------------------------------------------------------
# Unit tests
# ----------------------------------------------------------------------


def pyvista_triangle_values(lons, lats, node_values, points):
    """Value of each point in the triangle of the pyvista triangulation of the
    regular grid containing it (as displayed by the meshes)."""
    import pyvista as pv

    lon_2d, lat_2d = np.meshgrid(lons, lats, indexing="ij")
    grid = pv.StructuredGrid(lon_2d, lat_2d, np.zeros_like(lon_2d))
    tri = grid.triangulate().cells.reshape(-1, 4)[:, 1:]
    xy = grid.points[:, :2]
    # Node values in the pyvista point order (Fortran order of the (lon, lat) arrays)
    values = np.asarray(node_values).ravel(order="F")
    out = []
    for p in points:
        for t in tri:
            a, b, c = xy[t]
            m = np.column_stack([b - a, c - a])
            wb, wc = np.linalg.solve(m, np.asarray(p) - a)
            w = np.array([1 - wb - wc, wb, wc])
            if w.min() >= -1e-12:
                out.append(float(w @ values[t]))
                break
    return np.array(out)


@pytest.mark.parametrize("lat_order", [1, -1])
def test_stencil_matches_mesh_triangles(lat_order):
    rng = np.random.default_rng(0)
    lons = np.array([0.0, 1.0, 2.5, 4.0, 6.0])
    lats = np.array([40.0, 41.5, 43.0, 44.0])[::lat_order]
    node_values = rng.random((len(lons), len(lats)))  # (lon, lat)
    points = np.column_stack([rng.uniform(0.0, 6.0, 200), rng.uniform(40.0, 44.0, 200)])

    stencil = regular_grid_triangle_stencil(lons, lats, points[:, 0], points[:, 1])
    lon_idx, lat_idx = stencil.indices
    values = np.sum(stencil.weights * node_values[lon_idx, lat_idx], axis=1)

    np.testing.assert_allclose(
        values, pyvista_triangle_values(lons, lats, node_values, points), atol=1e-12
    )
    np.testing.assert_allclose(stencil.weights.sum(axis=1), 1.0)
    assert stencil.weights.min() >= 0.0


def test_axis_cells_wrap_around_full_circle():
    lons = np.arange(0.0, 360.0, 10.0)
    low, high, s = _regular_axis_cells(
        lons, np.array([355.0, 352.0, -8.0, 15.0]), 360.0
    )

    # Between the last node (350) and the first one (0 = 360)
    assert low[:3].tolist() == [0, 0, 0]
    assert high[:3].tolist() == [35, 35, 35]
    # -8 is 352
    np.testing.assert_allclose(s[:3], [0.5, 0.8, 0.8])
    assert (low[3], high[3]) == (1, 2)
    assert s[3] == pytest.approx(0.5)


def test_axis_cells_no_wrap_on_partial_axis():
    lons = np.arange(0.0, 100.0, 10.0)
    low, high, s = _regular_axis_cells(lons, np.array([95.0]), 360.0)

    # Clamped to the last cell (the probe is flagged outside separately)
    assert (low[0], high[0]) == (8, 9)
    assert s[0] == pytest.approx(1.0)
