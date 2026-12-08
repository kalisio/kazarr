"""
test_linear_structured.py — Linear interpolation of probes on structured
irregular grids (`interp_spatial_method=linear`): bilinear between the 4
corners of the cell containing each probe, as on regular grids.

Uses the same dataset as test_barycentric.py (nodes of the radial_grid.nc
sample, F linear in longitude / latitude, B equal to 1 at a single node).
"""

import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_barycentric import (
    BUMP_NODE,
    DATASET_NAME,
    NAN_NODE,
    TIMES,
    field,
    nodes,
    small_grid,
    sphere_mix,
    write_and_convert,
)

import utils
from src.utils.spatial import (
    StructuredGridGeometry,
    _bilinear_weights,
    lonlat_to_sphere_points,
)

QUERY = "variables=F&variables=B&interp_spatial_method=linear"


def cell_corners(j, i):
    return [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]


@pytest.mark.RadialGrid
class TestLinearStructured:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    def probe(self, client, points, time=TIMES[0], query=QUERY):
        return client.post(
            f"/datasets/{DATASET_NAME}/probes?{query}&time={time}",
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
            corners = cell_corners(int(rng.integers(0, 144)), int(rng.integers(0, 24)))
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
        np.testing.assert_allclose(values, expected, atol=1e-3)

    def test_across_the_seam(self, client: TestClient):
        lons, lats = nodes()
        corners = cell_corners(143, 10)
        point = sphere_mix(
            [lons[c] for c in corners], [lats[c] for c in corners], [0.25] * 4
        )

        response = self.probe(client, [point])

        assert response.status_code == 200
        assert response.json()["values"]["F"][0][0] == pytest.approx(
            field(*point), abs=1e-3
        )

    def test_no_diagonal(self, client: TestClient):
        """At the center of a cell, each of its 4 corners weighs 1/4, whatever
        the diagonal. The triangles give about 0.5 there when the node is on
        the diagonal, and about 0 when it is off it (not exactly: the cells
        are trapezoids, whose center is not exactly on their diagonals)."""
        lons, lats = nodes()
        j, i = BUMP_NODE
        # The bump node is the (j, i) corner of cell (j, i), on the diagonal
        # splitting it into triangles, and the (j, i+1) corner of cell
        # (j, i-1), off its diagonal.
        centers = [
            sphere_mix(
                [lons[c] for c in corners], [lats[c] for c in corners], [0.25] * 4
            )
            for corners in (cell_corners(j, i), cell_corners(j, i - 1))
        ]

        linear = self.probe(client, centers)
        triangles = self.probe(
            client, centers, query=QUERY.replace("linear", "barycentric")
        )

        assert linear.status_code == 200
        assert triangles.status_code == 200
        np.testing.assert_allclose(
            linear.json()["values"]["B"][0], [0.25, 0.25], atol=1e-6
        )
        np.testing.assert_allclose(
            triangles.json()["values"]["B"][0], [0.5, 0.0], atol=0.05
        )

    def test_nan_node_is_ignored(self, client: TestClient):
        """The weights of the 3 other corners are renormalized."""
        lons, lats = nodes()
        corners = cell_corners(*NAN_NODE)
        point = sphere_mix(
            [lons[c] for c in corners], [lats[c] for c in corners], [0.25] * 4
        )

        response = self.probe(client, [point], time=TIMES[1])

        assert response.status_code == 200
        expected = np.mean([field(lons[c], lats[c]) for c in corners[1:]])
        assert response.json()["values"]["F"][0][0] == pytest.approx(expected, abs=1e-3)

    def test_outside_the_grid(self, client: TestClient):
        lons, lats = nodes()
        center = sphere_mix(lons[:144, 0], lats[:144, 0], np.full(144, 1 / 144))
        beyond = sphere_mix(
            [lons[0, -1], center[0]], [lats[0, -1], center[1]], [1.2, -0.2]
        )

        for point in (center, beyond):
            response = client.get(
                f"/datasets/{DATASET_NAME}/probe?{QUERY}&time={TIMES[0]}"
                f"&lon={point[0]}&lat={point[1]}"
            )
            assert response.status_code == 400
            assert response.json()["detail"]["error_code"] == "LOCATION_OUT_OF_BOUNDS"

    def test_interp_spatial_is_linear(self, client: TestClient):
        lons, lats = nodes()
        corners = cell_corners(20, 5)
        point = sphere_mix(
            [lons[c] for c in corners], [lats[c] for c in corners], [0.1, 0.2, 0.3, 0.4]
        )
        base = (
            f"/datasets/{DATASET_NAME}/probe?variables=B&time={TIMES[0]}"
            f"&lon={point[0]}&lat={point[1]}"
        )

        flag = client.get(base + "&interp_spatial=true")
        linear = client.get(base + "&interp_spatial_method=linear")

        assert flag.status_code == 200
        assert flag.json()["values"] == linear.json()["values"]

    def test_barycentric_extract_is_rejected(self, client: TestClient):
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=F&time={TIMES[0]}"
            "&interp_spatial_method=barycentric"
        )
        assert response.status_code == 400


# ----------------------------------------------------------------------
# Unit tests
# ----------------------------------------------------------------------


def bilinear_point(corners, s, t):
    """Point (s, t) of the bilinear quadrilateral of the given (n, 4, 2) corners."""
    c0, c1, c2, c3 = (corners[:, k] for k in range(4))
    s, t = s[:, None], t[:, None]
    return (1 - s) * (1 - t) * c0 + s * (1 - t) * c1 + s * t * c2 + (1 - s) * t * c3


@pytest.mark.parametrize(
    "shape",
    [
        [[0, 0], [1, 0], [1, 1], [0, 1]],  # square
        [[0, 0], [1, 0.2], [1.3, 1.2], [0.3, 1.0]],  # parallelogram (linear case)
        [[0, 0], [1, 0], [1.4, 1.1], [-0.2, 0.8]],  # general quadrilateral
    ],
)
def test_bilinear_weights_invert_the_cell(shape):
    rng = np.random.default_rng(1)
    n = 500
    # Small cells, like the gnomonic coordinates of real grid cells
    corners = np.broadcast_to(np.array(shape, dtype=float) * 1e-4, (n, 4, 2))
    s, t = rng.random(n), rng.random(n)
    # Coordinates of the corners relative to the probe, at the origin
    rel = corners - bilinear_point(corners, s, t)[:, None, :]

    positions, weights = _bilinear_weights(rel[..., 0], rel[..., 1])

    np.testing.assert_array_equal(positions, np.broadcast_to(np.arange(4), (n, 4)))
    expected = np.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], axis=-1)
    np.testing.assert_allclose(weights, expected, atol=1e-9)


def test_bilinear_weights_degenerate_cell():
    """A flat cell falls back to the weights of the triangles."""
    u = np.array([[-1.0, 1.0, 1.0, -1.0]]) * 1e-4
    v = np.zeros((1, 4))

    _, weights = _bilinear_weights(u, v)

    assert np.all(np.isfinite(weights))
    assert weights.sum() == pytest.approx(1.0)


def test_locate_bilinear():
    lon, lat = small_grid()
    geometry = StructuredGridGeometry(lon, lat)
    corners = cell_corners(1, 1)
    s, t = 0.3, 0.6
    weights = [(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t]
    point = sphere_mix([lon[c] for c in corners], [lat[c] for c in corners], weights)
    query = lonlat_to_sphere_points(np.array([point[0]]), np.array([point[1]]))
    nearest = np.ravel_multi_index((1, 1), lon.shape)

    stencil = geometry.locate_bilinear(query, np.array([nearest]))

    assert not stencil.outside[0]
    found = list(
        zip(stencil.indices[0][0].tolist(), stencil.indices[1][0].tolist(), strict=True)
    )
    assert found == corners
    np.testing.assert_allclose(stencil.weights[0], weights, atol=1e-4)


def test_locate_bilinear_rejects_data_on_cells():
    lon, lat = small_grid()
    with pytest.raises(ValueError):
        StructuredGridGeometry(lon, lat, data_on_cells=True).locate_bilinear(
            np.zeros((1, 3)), np.array([0])
        )
