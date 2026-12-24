"""
test_extract_polygon.py — Extraction of the grid points inside a polygon
(POST /datasets/{dataset}/extract with a GeoJSON Polygon / MultiPolygon / FeatureCollection).

- Unit tests of the polygon helpers (validation, holes, longitude conventions).
- Regular grid: the grid is kept, the points outside the polygon are null.
- Point list and structured irregular grid: only the points inside are returned.
"""

import os

import dask.array as dask_array
import numpy as np
import pytest
import shapely
from fastapi.testclient import TestClient
from test_barycentric import DATASET_NAME as CURVILINEAR_NAME
from test_barycentric import TIMES as CURVILINEAR_TIMES
from test_barycentric import nodes, write_and_convert

import utils
from src import exceptions
from src.processing import bbox as bbox_module
from src.processing import polygon as poly
from src.schemas.config import ExtractionConfig
from src.services import extraction

TMP_FOLDER = os.environ.get("TEST_TMP_FOLDER", "test/tests_tmp")

# Regular grid: lon 10.1 .. 11.5, lat 45.1 .. 46.0, step 0.1
REGULAR_NAME = "polygon_regular_grid"
TIMES = 3
LATS = 10
LONS = 15

# Point list (stations): 5 of them south of 44.9°N
POINTS_NAME = "polygon_point_list"
STATION_LONS = [2.35, 5.37, 4.84, 1.44, 7.26, -1.55, 3.88, 7.75, -0.58, 3.06]
STATION_LATS = [48.86, 43.30, 45.76, 43.60, 43.71, 47.22, 43.61, 48.57, 44.84, 50.63]


def square(lon_min, lat_min, lon_max, lat_max):
    return [
        [lon_min, lat_min],
        [lon_max, lat_min],
        [lon_max, lat_max],
        [lon_min, lat_max],
        [lon_min, lat_min],
    ]


def polygon(*rings):
    return {"type": "Polygon", "coordinates": list(rings)}


def collection(*geometries):
    return {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"name": str(i)}, "geometry": g}
            for i, g in enumerate(geometries)
        ],
    }


def non_null(values):
    return [v for v in values if v is not None]


def as_float(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


NUMPY_REDUCE = {"sum": np.nansum, "mean": np.nanmean, "min": np.nanmin, "max": np.nanmax}


# ---------------------------------------------------------------------------
# Polygon helpers
# ---------------------------------------------------------------------------


class TestPolygonHelpers:
    def test_rejects_other_geometries(self):
        with pytest.raises(exceptions.InvalidPolygon):
            poly.parse_polygon({"type": "Point", "coordinates": [0, 0]})

    def test_rejects_self_intersecting_polygon(self):
        bowtie = polygon([[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]])
        with pytest.raises(exceptions.InvalidPolygon):
            poly.parse_polygon(bowtie)

    def test_rejects_malformed_coordinates(self):
        with pytest.raises(exceptions.InvalidPolygon):
            poly.parse_polygon({"type": "Polygon", "coordinates": [[[0, 0], [1]]]})

    def test_hole_and_boundary(self):
        geom = poly.parse_polygon(polygon(square(0, 0, 10, 10), square(4, 4, 6, 6)))
        lons = np.array([1.0, 5.0, 10.0, 11.0])
        lats = np.array([1.0, 5.0, 5.0, 5.0])
        # inside, in the hole, on the boundary, outside
        np.testing.assert_array_equal(
            poly.polygon_mask(geom, lons, lats), [True, False, True, False]
        )

    def test_multipolygon(self):
        geom = poly.parse_polygon(
            {
                "type": "MultiPolygon",
                "coordinates": [[square(0, 0, 1, 1)], [[*square(5, 5, 6, 6)]]],
            }
        )
        mask = poly.polygon_mask(geom, np.array([0.5, 5.5, 3.0]), np.array([0.5, 5.5, 3.0]))
        np.testing.assert_array_equal(mask, [True, True, False])

    def test_longitude_conventions(self):
        """A polygon in [-180, 180] selects points in [0, 360] and conversely."""
        west = poly.parse_polygon(polygon(square(-10, 0, -5, 5)))
        east = poly.parse_polygon(polygon(square(350, 0, 355, 5)))
        np.testing.assert_array_equal(
            poly.polygon_mask(west, np.array([352.0, -8.0]), np.array([2.0, 2.0])),
            [True, True],
        )
        np.testing.assert_array_equal(
            poly.polygon_mask(east, np.array([352.0, -8.0]), np.array([2.0, 2.0])),
            [True, True],
        )

    def test_antimeridian_with_continuous_longitudes(self):
        geom = poly.parse_polygon(polygon(square(170, 0, 190, 5)))
        lons = np.array([175.0, -175.0, 185.0, 160.0])
        lats = np.full(4, 2.0)
        np.testing.assert_array_equal(
            poly.polygon_mask(geom, lons, lats), [True, True, True, False]
        )


    def test_config_repr_summarizes_the_polygon(self):
        # The config is logged: its repr must not dump the coordinates
        square = [[10.0, 45.0], [11.0, 45.0], [11.0, 46.0], [10.0, 46.0], [10.0, 45.0]]
        config = ExtractionConfig(polygon={"type": "MultiPolygon", "coordinates": [[square, square], [square]]})
        text = repr(config)
        assert "polygon='MultiPolygon(2 parts, 3 rings, 15 vertices)'" in text
        assert "45.0" not in text 
        assert "45.0" not in str(config)
        # The data itself is untouched
        assert config.polygon["coordinates"][1] == [square]
        assert "polygon='Polygon(1 ring, 5 vertices)'" in repr(
            ExtractionConfig(polygon={"type": "Polygon", "coordinates": [square]})
        )


    def test_feature_collection_is_the_union_of_its_features(self):
        """Shared border and overlap: invalid in a MultiPolygon, not here."""
        parts = [square(0, 0, 2, 2), square(2, 0, 4, 2), square(3, 0, 6, 2)]
        with pytest.raises(exceptions.InvalidPolygon):
            poly.parse_polygon({"type": "MultiPolygon", "coordinates": [[p] for p in parts]})
        geom = poly.parse_polygon(collection(*(polygon(p) for p in parts)))
        # inside the first, on the shared border, in the overlap, in the last, outside
        lons = np.array([1.0, 2.0, 3.5, 5.0, 7.0])
        np.testing.assert_array_equal(
            poly.polygon_mask(geom, lons, np.ones(5)), [True, True, True, True, False]
        )

    def test_feature_collection_mask_matches_the_merged_polygons(self):
        """On a 2D grid with NaN coordinates and the other longitude convention."""
        rng = np.random.default_rng(0)
        west, south = rng.uniform(-8, 6, 40), rng.uniform(40, 48, 40)
        geoms = poly.parse_polygon(
            collection(
                *(
                    polygon([[w, s], [w + 2, s + 0.5], [w + 1, s + 2], [w, s]])
                    for w, s in zip(west, south, strict=True)
                )
            )
        )
        lons, lats = np.meshgrid(np.linspace(-10, 10, 90), np.linspace(39, 51, 70))
        merged = shapely.union_all(geoms)
        expected = shapely.intersects_xy(merged, lons, lats)
        lons, lats = np.mod(lons, 360), lats.copy()
        lons[3, 4], lats[30, 40] = np.nan, np.nan
        expected[3, 4], expected[30, 40] = False, False
        assert 0 < expected.sum() < expected.size
        np.testing.assert_array_equal(poly.polygon_mask(geoms, lons, lats), expected)

    @pytest.mark.parametrize("overlap", [0, 0.5])
    def test_merged_geojson(self, overlap):
        geoms = poly.parse_polygon(
            collection(polygon(square(0, 0, 2 + overlap, 2)), polygon(square(2, 0, 4, 2)))
        )
        merged = shapely.geometry.shape(poly.merged_geojson(geoms))
        assert merged.is_valid
        assert merged.equals(shapely.box(0, 0, 4, 2))

    def test_invalid_feature_is_located(self):
        bowtie = polygon([[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]])
        with pytest.raises(exceptions.InvalidPolygon) as error:
            poly.parse_polygon(collection(polygon(square(0, 0, 1, 1)), bowtie))
        assert error.value.payload == {"feature_index": 1}

    def test_config_repr_summarizes_the_collection(self):
        config = ExtractionConfig(
            polygon=collection(
                polygon(square(0, 0, 9, 9), square(4, 4, 6, 6)),
                {"type": "MultiPolygon", "coordinates": [[square(20, 0, 21, 1)]]},
            )
        )
        assert "polygon='FeatureCollection(2 features, 3 rings, 15 vertices)'" in repr(config)


class TestReduceSpace:
    @pytest.mark.parametrize("method", ["sum", "mean", "min", "max"])
    def test_dask_matches_numpy(self, method):
        """Same result chunk by chunk, an all-null time step giving null."""
        vals = np.random.default_rng(0).random((3, 20, 30))
        vals[0, 5:, :] = np.nan
        vals[1] = np.nan
        expected, expected_counts = extraction._reduce_space(vals, method, True)
        reduced, counts = extraction._reduce_space(
            dask_array.from_array(vals, chunks=(1, 7, 11)), method, True
        )
        np.testing.assert_allclose(reduced, expected)
        np.testing.assert_array_equal(counts, expected_counts)
        assert np.isnan(reduced[1]) 
        assert counts[1] == 0


@pytest.fixture
def spy_reduce_space(monkeypatch):
    """Records the type of the values given to the spatial reduction."""
    calls = []
    original = extraction._reduce_space

    def spy(vals, *args):
        calls.append(type(vals))
        return original(vals, *args)

    monkeypatch.setattr(extraction, "_reduce_space", spy)
    return calls


@pytest.fixture
def spy_irregular_padding(monkeypatch):
    """Records the spatial padding of the irregular bounding boxes."""
    paddings = []
    original = bbox_module.apply_irregular_bounding_box

    def spy(lons, lats, bounding_box, is_regular_grid, spatial_padding, pad):
        paddings.append(spatial_padding)
        return original(lons, lats, bounding_box, is_regular_grid, spatial_padding, pad)

    monkeypatch.setattr(bbox_module, "apply_irregular_bounding_box", spy)
    return paddings


# ---------------------------------------------------------------------------
# Regular grid
# ---------------------------------------------------------------------------


@pytest.mark.RegularGrid
class TestExtractPolygonRegularGrid:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    def extract(self, client, body, query="variable=Value&time=2026-01-02"):
        return client.post(f"/datasets/{REGULAR_NAME}/extract?{query}", json=body)

    def test_generate_and_convert_dataset(self, convert):
        description = {
            "Value": {
                "type": "float",
                "method": "linear",
                "step": 1,
                "dimensions": [
                    {"name": "time", "type": "date", "size": TIMES, "start": "2026-01-01", "freq": "D"},
                    {"name": "lat", "type": "latitude", "size": LATS, "start": 45.1, "step": 0.1},
                    {"name": "lon", "type": "longitude", "size": LONS, "start": 10.1, "step": 0.1},
                ],
            }
        }
        utils.DatasetGenerator(description=description).generate().save(
            REGULAR_NAME, to_netcdf=True
        )
        output_path = os.path.join(TMP_FOLDER, f"{REGULAR_NAME}.zarr")
        convert(
            input_path=os.path.join(TMP_FOLDER, f"{REGULAR_NAME}.nc"),
            output_path=output_path,
            config={
                "variables": {"lon": "lon", "lat": "lat", "time": "time"},
                "pipelines": {"preprocess": ["load_from_netcdf", "unify_chunks", "save"]},
                "version": 2,
            },
            mesh_type="regular",
        )
        assert os.path.exists(output_path)

    def test_simple_polygon(self, client: TestClient):
        """Lon 10.3 .. 10.5 x lat 45.3 .. 45.5: 9 points."""
        response = self.extract(
            client, {"polygon": polygon(square(10.25, 45.25, 10.55, 45.55))}
        )
        assert response.status_code == 200
        data = response.json()
        values = data["values"]["Value"]
        assert len(non_null(values)) == 9
        lons = np.array(data["longitudes"], dtype=float)
        lats = np.array(data["latitudes"], dtype=float)
        inside = np.array([v is not None for v in values])
        assert lons[inside].min() > 10.25
        assert lons[inside].max() < 10.55
        assert lats[inside].min() > 45.25
        assert lats[inside].max() < 45.55

    def test_triangle(self, client: TestClient):
        """Only the points below the diagonal of the square are kept."""
        triangle = polygon(
            [[10.05, 45.05], [11.55, 45.05], [11.55, 46.05], [10.05, 45.05]]
        )
        response = self.extract(client, {"polygon": triangle})
        assert response.status_code == 200
        data = response.json()
        values = data["values"]["Value"]
        lons = np.array(data["longitudes"], dtype=float)
        lats = np.array(data["latitudes"], dtype=float)
        expected = poly.polygon_mask(poly.parse_polygon(triangle), lons, lats)
        assert 0 < expected.sum() < LONS * LATS
        np.testing.assert_array_equal([v is not None for v in values], expected)

    def test_polygon_with_hole(self, client: TestClient):
        """The whole grid minus a 4 x 4 hole."""
        body = {
            "polygon": polygon(
                square(10.05, 45.05, 11.55, 46.05), square(10.55, 45.35, 10.95, 45.75)
            )
        }
        response = self.extract(client, body)
        assert response.status_code == 200
        assert len(non_null(response.json()["values"]["Value"])) == LONS * LATS - 16

    def test_multipolygon(self, client: TestClient):
        body = {
            "polygon": {
                "type": "MultiPolygon",
                "coordinates": [
                    [square(10.25, 45.25, 10.55, 45.55)],  # 3 x 3
                    [square(11.15, 45.75, 11.35, 45.95)],  # 2 x 2
                ],
            }
        }
        response = self.extract(client, body)
        assert response.status_code == 200
        assert len(non_null(response.json()["values"]["Value"])) == 13

    def test_feature(self, client: TestClient):
        body = {
            "polygon": {
                "type": "Feature",
                "properties": {},
                "geometry": polygon(square(10.25, 45.25, 10.55, 45.55)),
            }
        }
        response = self.extract(client, body)
        assert response.status_code == 200
        assert len(non_null(response.json()["values"]["Value"])) == 9

    # Two squares sharing the lon = 10.4 border, which goes through grid
    # points: 3 x 3 points in each, 3 of them common to both
    NEIGHBOURS = (
        polygon(square(10.15, 45.25, 10.4, 45.55)),
        polygon(square(10.4, 45.25, 10.65, 45.55)),
    )

    @pytest.mark.parametrize("fmt", ["raw", "geojson"])
    def test_feature_collection(self, client: TestClient, fmt):
        """Same output as the merged square: no point is lost nor duplicated."""
        query = f"variable=Value&time=2026-01-02&format={fmt}"
        response = self.extract(client, {"polygon": collection(*self.NEIGHBOURS)}, query=query)
        assert response.status_code == 200
        merged = {"polygon": polygon(square(10.15, 45.25, 10.65, 45.55))}
        assert response.json() == self.extract(client, merged, query=query).json()

    def test_feature_collection_disjoint(self, client: TestClient):
        body = {
            "polygon": collection(
                polygon(square(10.15, 45.15, 10.35, 45.35)),
                polygon(square(11.15, 45.65, 11.35, 45.85)),
            )
        }
        response = self.extract(client, body)
        assert response.status_code == 200
        assert response.json()["shape"] == [8]

    def test_feature_collection_spatial_reduce(self, client: TestClient):
        """A single value over the union: the common points count once."""
        body = {"polygon": collection(*self.NEIGHBOURS)}
        values = self.extract(client, body).json()["values"]["Value"]
        query = "variable=Value&time=2026-01-02&spatial_reduce=sum&format=geojson"
        response = self.extract(client, body, query=query)
        assert response.status_code == 200
        data = response.json()
        [feature] = data["features"]
        assert feature["properties"]["Value"] == pytest.approx(sum(values))
        assert feature["geometry"]["type"] == "Polygon"
        assert poly.polygon_bbox(poly.parse_polygon(feature["geometry"])) == (10.15, 45.25, 10.65, 45.55)

    @pytest.mark.parametrize(
        ("body", "payload"),
        [
            ({"type": "FeatureCollection"}, None),
            (collection(), None),
            (collection(polygon(square(10, 45, 11, 46)), None), {"feature_index": 1}),
            (collection({"type": "Point", "coordinates": [10, 45]}), {"feature_index": 0}),
            (
                {"type": "FeatureCollection", "features": [polygon(square(10, 45, 11, 46))]},
                {"feature_index": 0},
            ),
            (
                collection(polygon([[10, 45], [11, 46], [11, 45], [10, 46], [10, 45]])),
                {"feature_index": 0},
            ),
        ],
    )
    def test_invalid_feature_collection(self, client: TestClient, body, payload):
        response = self.extract(client, {"polygon": body})
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert detail["error_code"] == "INVALID_POLYGON"
        assert detail.get("payload") == payload

    def test_polygon_in_other_longitude_convention(self, client: TestClient):
        response = self.extract(
            client, {"polygon": polygon(square(370.25, 45.25, 370.55, 45.55))}
        )
        assert response.status_code == 200
        assert len(non_null(response.json()["values"]["Value"])) == 9

    def test_all_times(self, client: TestClient):
        response = self.extract(
            client,
            {"polygon": polygon(square(10.25, 45.25, 10.55, 45.55))},
            query="variable=Value",
        )
        assert response.status_code == 200
        values = response.json()["values"]["Value"]
        assert len(values) == TIMES
        for step in values:
            assert len(non_null(step)) == 9

    def test_time_reduce(self, client: TestClient):
        response = self.extract(
            client,
            {"polygon": polygon(square(10.25, 45.25, 10.55, 45.55))},
            query="variable=Value&time=2026-01-01/2026-01-03&time_reduce=mean",
        )
        assert response.status_code == 200
        assert len(non_null(response.json()["values"]["Value"])) == 9

    # inside_only (default): a list of the points inside, like the irregular
    # grids, instead of the grid of the bounding box with nulls (inside_only=false)

    @pytest.mark.parametrize(
        "query",
        [
            "variable=Value&time=2026-01-02",
            "variable=Value",  # all times
            "variable=Value&time=2026-01-01/2026-01-03&time_reduce=mean",
        ],
    )
    def test_inside_only_by_default(self, client: TestClient, query):
        triangle = polygon(
            [[10.05, 45.05], [11.55, 45.05], [11.55, 46.05], [10.05, 45.05]]
        )
        grid = self.extract(client, {"polygon": triangle}, query=query + "&inside_only=false").json()
        response = self.extract(client, {"polygon": triangle}, query=query)
        assert response.json() == self.extract(
            client, {"polygon": triangle}, query=query + "&inside_only=true"
        ).json()
        assert response.status_code == 200
        data = response.json()

        lons = np.array(grid["longitudes"], dtype=float)
        lats = np.array(grid["latitudes"], dtype=float)
        inside = poly.polygon_mask(poly.parse_polygon(triangle), lons, lats)
        assert 0 < inside.sum() < LONS * LATS
        # (times, points) with one list of values per time
        assert data["shape"][-1] == int(inside.sum())
        np.testing.assert_allclose(data["longitudes"], lons[inside])
        np.testing.assert_allclose(data["latitudes"], lats[inside])

        grid_values = grid["values"]["Value"]
        values = data["values"]["Value"]
        if isinstance(grid_values[0], list):  # one list of values per time
            assert len(values) == len(grid_values)
            for step, grid_step in zip(values, grid_values, strict=True):
                np.testing.assert_allclose(as_float(step), as_float(grid_step)[inside])
        else:
            np.testing.assert_allclose(as_float(values), as_float(grid_values)[inside])
        assert None not in np.ravel(values).tolist()

    def test_inside_only_bounding_box(self, client: TestClient):
        """The bounding box of the GET extraction: no padding rows / columns."""
        query = (
            "variable=Value&time=2026-01-02"
            "&lon_min=10.25&lon_max=10.55&lat_min=45.25&lat_max=45.55"
        )
        grid = client.get(f"/datasets/{REGULAR_NAME}/extract?{query}&inside_only=false").json()
        assert len(grid["shape"]) == 2
        assert len(non_null(grid["values"]["Value"])) == 9
        assert None in grid["values"]["Value"]  # padding rows / columns
        response = client.get(f"/datasets/{REGULAR_NAME}/extract?{query}")
        assert response.status_code == 200
        data = response.json()
        assert data["shape"] == [9]
        assert len(data["values"]["Value"]) == 9
        assert None not in data["values"]["Value"]
        assert sorted(non_null(grid["values"]["Value"])) == sorted(data["values"]["Value"])
        assert all(10.25 < lon < 10.55 for lon in data["longitudes"])
        assert all(45.25 < lat < 45.55 for lat in data["latitudes"])

    def test_inside_only_geojson(self, client: TestClient):
        response = self.extract(
            client,
            {"polygon": polygon(square(10.25, 45.25, 10.55, 45.55))},
            query="variable=Value&time=2026-01-02&format=geojson",
        )
        assert response.status_code == 200
        features = response.json()["features"]
        assert len(features) == 9
        assert all(f["properties"]["Value"] is not None for f in features)

    def test_inside_only_cells(self, client: TestClient):
        """Data on cells: the points (cell corners) of the converted grid that
        are inside the polygon."""
        body = {"polygon": polygon(square(10.25, 45.25, 10.55, 45.55))}
        query = "variable=Value&time=2026-01-02&mesh_data_mapping=cells"
        response = self.extract(client, body, query=query)
        assert response.status_code == 200
        data = response.json()
        assert data["shape"] == [len(data["longitudes"])]
        assert len(data["longitudes"]) > 0
        assert all(10.25 <= lon <= 10.55 for lon in data["longitudes"])
        assert all(45.25 <= lat <= 45.55 for lat in data["latitudes"])

    def test_mesh_keeps_the_whole_grid_by_default(self, client: TestClient):
        response = self.extract(
            client,
            {"polygon": polygon(square(10.25, 45.25, 10.55, 45.55))},
            query="variable=Value&time=2026-01-02&format=mesh",
        )
        assert response.status_code == 200

    def test_inside_only_rejected_with_mesh(self, client: TestClient):
        response = self.extract(
            client,
            {"polygon": polygon(square(10.25, 45.25, 10.55, 45.55))},
            query="variable=Value&time=2026-01-02&format=mesh&inside_only=true",
        )
        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "BAD_SELECTION"

    def test_geojson(self, client: TestClient):
        response = self.extract(
            client,
            {"polygon": polygon(square(10.25, 45.25, 10.55, 45.55))},
            query="variable=Value&time=2026-01-02&format=geojson",
        )
        assert response.status_code == 200
        features = response.json()["features"]
        with_value = [
            f for f in features if f["properties"].get("Value") is not None
        ]
        assert len(with_value) == 9

    @pytest.mark.parametrize("tile", ["", "&mesh_tile_size=8"])
    def test_mesh(self, client: TestClient, tile):
        response = self.extract(
            client,
            {"polygon": polygon(square(10.25, 45.25, 10.55, 45.55))},
            query=f"variable=Value&time=2026-01-02&format=mesh{tile}",
        )
        assert response.status_code == 200

    def test_polygon_outside_the_grid(self, client: TestClient):
        response = self.extract(client, {"polygon": polygon(square(0, 0, 1, 1))})
        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "NO_DATA_IN_SELECTION"

    def test_polygon_with_bbox_is_rejected(self, client: TestClient):
        response = self.extract(
            client,
            {"polygon": polygon(square(10.25, 45.25, 10.55, 45.55))},
            query="variable=Value&time=2026-01-02&lon_min=10",
        )
        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "POLYGON_WITH_BOUNDING_BOX"

    def test_invalid_polygon_is_rejected(self, client: TestClient):
        bowtie = polygon([[10, 45], [11, 46], [11, 45], [10, 46], [10, 45]])
        response = self.extract(client, {"polygon": bowtie})
        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "INVALID_POLYGON"

    def test_other_geometry_is_rejected(self, client: TestClient):
        response = self.extract(
            client, {"polygon": {"type": "Point", "coordinates": [10.3, 45.3]}}
        )
        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "INVALID_POLYGON"

    def test_missing_polygon(self, client: TestClient):
        response = self.extract(client, {})
        assert response.status_code == 422

    # ------------------------------------------------------------------
    # spatial_reduce
    # ------------------------------------------------------------------

    TRIANGLE = polygon([[10.05, 45.05], [11.55, 45.05], [11.55, 46.05], [10.05, 45.05]])

    @pytest.mark.parametrize("method", ["sum", "mean", "min", "max"])
    def test_spatial_reduce_polygon(self, client: TestClient, method):
        body = {"polygon": self.TRIANGLE}
        values = as_float(self.extract(client, body).json()["values"]["Value"])

        response = self.extract(
            client, body, query=f"variable=Value&time=2026-01-02&spatial_reduce={method}"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["shape"] == []
        assert data["values"]["Value"] == pytest.approx(NUMPY_REDUCE[method](values))
        assert data["spatial_reduce"] == {
            "method": method,
            "count": int(np.isfinite(values).sum()),
        }

    def test_spatial_reduce_whole_grid(self, client: TestClient):
        values = as_float(
            client.get(f"/datasets/{REGULAR_NAME}/extract?variable=Value&time=2026-01-02")
            .json()["values"]["Value"]
        )
        response = client.get(
            f"/datasets/{REGULAR_NAME}/extract?variable=Value&time=2026-01-02&spatial_reduce=mean"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["values"]["Value"] == pytest.approx(values.mean())
        assert data["spatial_reduce"]["count"] == LONS * LATS

    def test_spatial_reduce_bbox(self, client: TestClient):
        """Same points as the 3 x 3 square polygon."""
        query = "variable=Value&time=2026-01-02&lon_min=10.25&lat_min=45.25&lon_max=10.55&lat_max=45.55"
        values = as_float(
            client.get(f"/datasets/{REGULAR_NAME}/extract?{query}").json()["values"]["Value"]
        )
        response = client.get(
            f"/datasets/{REGULAR_NAME}/extract?{query}&spatial_reduce=max&format=geojson"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["properties"]["spatial_reduce"]["count"] == 9
        [feature] = data["features"]
        assert feature["properties"]["Value"] == pytest.approx(np.nanmax(values))
        assert feature["geometry"]["type"] == "Polygon"
        assert feature["geometry"]["coordinates"][0][0] == [10.25, 45.25]

    def test_spatial_reduce_all_times(self, client: TestClient):
        body = {"polygon": self.TRIANGLE}
        steps = self.extract(client, body, query="variable=Value").json()["values"]["Value"]
        response = self.extract(client, body, query="variable=Value&spatial_reduce=mean")
        assert response.status_code == 200
        data = response.json()
        assert data["shape"] == [TIMES]
        assert len(data["times"]) == TIMES
        np.testing.assert_allclose(
            data["values"]["Value"], [np.nanmean(as_float(step)) for step in steps]
        )
        assert data["spatial_reduce"]["count"] == [len(non_null(steps[0]))] * TIMES

    def test_spatial_reduce_with_time_reduce(self, client: TestClient):
        body = {"polygon": self.TRIANGLE}
        query = "variable=Value&time=2026-01-01/2026-01-03&time_reduce=mean"
        field = as_float(self.extract(client, body, query=query).json()["values"]["Value"])
        response = self.extract(client, body, query=f"{query}&spatial_reduce=max")
        assert response.status_code == 200
        data = response.json()
        assert data["values"]["Value"] == pytest.approx(np.nanmax(field))
        assert data["time_reduce"]["method"] == "mean"

    def test_spatial_reduce_geojson_polygon(self, client: TestClient):
        response = self.extract(
            client,
            {"polygon": self.TRIANGLE},
            query="variable=Value&time=2026-01-02&spatial_reduce=min&format=geojson",
        )
        assert response.status_code == 200
        [feature] = response.json()["features"]
        assert feature["geometry"] == self.TRIANGLE

    def test_spatial_reduce_is_lazy(self, client: TestClient, spy_reduce_space):
        response = self.extract(
            client,
            {"polygon": self.TRIANGLE},
            query="variable=Value&spatial_reduce=mean",
        )
        assert response.status_code == 200
        assert spy_reduce_space == [dask_array.Array]

    def test_spatial_reduce_delta_is_rejected(self, client: TestClient):
        response = self.extract(
            client,
            {"polygon": self.TRIANGLE},
            query="variable=Value&time=2026-01-02&spatial_reduce=delta",
        )
        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "INVALID_SPATIAL_REDUCE"

    def test_spatial_reduce_mesh_is_rejected(self, client: TestClient):
        response = self.extract(
            client,
            {"polygon": self.TRIANGLE},
            query="variable=Value&time=2026-01-02&spatial_reduce=mean&format=mesh",
        )
        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "INVALID_SPATIAL_REDUCE"

    def test_spatial_reduce_ignores_resolution_limit(self, client: TestClient):
        response = client.get(
            f"/datasets/{REGULAR_NAME}/extract?variable=Value&time=2026-01-02"
            "&spatial_reduce=sum&resolution_limit=3"
        )
        assert response.status_code == 200
        assert response.json()["spatial_reduce"]["count"] == LONS * LATS


# ---------------------------------------------------------------------------
# Point list
# ---------------------------------------------------------------------------


@pytest.mark.PointList
class TestExtractPolygonPointList:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    def test_generate_and_convert_dataset(self, convert):
        description = {
            "Humidity": {
                "type": "float",
                "method": "cos",
                "bounds": {"min": 0, "max": 100},
                "dimensions": [
                    {"name": "time", "type": "date", "size": 2, "start": "2026-01-01", "freq": "1h"},
                    {"name": "DimN", "size": "lat.DimN"},
                ],
            },
            "lat": {"type": "array", "values": STATION_LATS, "dimensions": ["DimN"]},
            "lon": {"type": "array", "values": STATION_LONS, "dimensions": ["DimN"]},
        }
        utils.DatasetGenerator(description=description).generate().save(
            POINTS_NAME, to_netcdf=True
        )
        output_path = os.path.join(TMP_FOLDER, f"{POINTS_NAME}.zarr")
        convert(
            input_path=os.path.join(TMP_FOLDER, f"{POINTS_NAME}.nc"),
            output_path=output_path,
            config={
                "variables": {"lon": "lon", "lat": "lat", "time": "time"},
                "pipelines": {"preprocess": ["load_from_netcdf", "unify_chunks", "save"]},
                "version": 2,
            },
        )
        assert os.path.exists(output_path)

    def test_only_points_inside_are_returned(self, client: TestClient):
        response = client.post(
            f"/datasets/{POINTS_NAME}/extract?variable=Humidity&time=2026-01-01",
            json={"polygon": polygon(square(-5, 42, 10, 44.9))},
        )
        assert response.status_code == 200
        data = response.json()
        assert sorted(np.round(data["latitudes"], 2).tolist()) == [
            43.30, 43.60, 43.61, 43.71, 44.84
        ]
        assert len(non_null(data["values"]["Humidity"])) == 5

    def test_spatial_reduce(self, client: TestClient):
        url = f"/datasets/{POINTS_NAME}/extract?variable=Humidity&time=2026-01-01"
        body = {"polygon": polygon(square(-5, 42, 10, 44.9))}
        values = as_float(client.post(url, json=body).json()["values"]["Humidity"])
        response = client.post(f"{url}&spatial_reduce=sum", json=body)
        assert response.status_code == 200
        data = response.json()
        assert data["values"]["Humidity"] == pytest.approx(np.nansum(values))
        assert data["spatial_reduce"]["count"] == 5


# ---------------------------------------------------------------------------
# Structured irregular (curvilinear) grid
# ---------------------------------------------------------------------------


@pytest.mark.RadialGrid
class TestExtractPolygonCurvilinearGrid:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    def test_convert_dataset(self, convert):
        assert os.path.exists(write_and_convert(convert))

    def check(self, client, geometry):
        lons, lats = nodes()
        expected = poly.polygon_mask(poly.parse_polygon(geometry), lons, lats)
        assert expected.sum() > 0
        response = client.post(
            f"/datasets/{CURVILINEAR_NAME}/extract?variable=F&time={CURVILINEAR_TIMES[0]}",
            json={"polygon": geometry},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["longitudes"]) == int(expected.sum())
        np.testing.assert_allclose(
            sorted(data["longitudes"]), sorted(lons[expected].tolist())
        )

    def test_polygon(self, client: TestClient):
        lons, lats = nodes()
        lon_c, lat_c = float(np.mean(lons)), float(np.mean(lats))
        self.check(client, polygon(square(lon_c, lat_c, lon_c + 0.1, lat_c + 0.08)))

    def test_spatial_reduce(self, client: TestClient):
        lons, lats = nodes()
        lon_c, lat_c = float(np.mean(lons)), float(np.mean(lats))
        body = {"polygon": polygon(square(lon_c, lat_c, lon_c + 0.1, lat_c + 0.08))}
        url = f"/datasets/{CURVILINEAR_NAME}/extract?variable=F&time={CURVILINEAR_TIMES[0]}"
        values = as_float(client.post(url, json=body).json()["values"]["F"])
        response = client.post(f"{url}&spatial_reduce=mean", json=body)
        assert response.status_code == 200
        assert response.json()["values"]["F"] == pytest.approx(np.nanmean(values))

    @pytest.mark.parametrize(
        "query, expected_padding",
        [
            ("", 0.0),  # polygon: the points around are masked anyway
            ("&spatial_reduce=mean", 0.0),
            ("&format=mesh", 1.0),  # the mesh interpolation uses them
        ],
    )
    def test_no_padding_when_useless(
        self, client: TestClient, spy_irregular_padding, query, expected_padding
    ):
        lons, lats = nodes()
        lon_c, lat_c = float(np.mean(lons)), float(np.mean(lats))
        response = client.post(
            f"/datasets/{CURVILINEAR_NAME}/extract?variable=F&time={CURVILINEAR_TIMES[0]}{query}",
            json={"polygon": polygon(square(lon_c, lat_c, lon_c + 0.1, lat_c + 0.08))},
        )
        assert response.status_code == 200
        assert spy_irregular_padding == [expected_padding]

    def test_bbox_keeps_its_padding(self, client: TestClient, spy_irregular_padding):
        """Unchanged behavior of the bounding box extraction."""
        lons, lats = nodes()
        lon_c, lat_c = float(np.mean(lons)), float(np.mean(lats))
        response = client.get(
            f"/datasets/{CURVILINEAR_NAME}/extract?variable=F&time={CURVILINEAR_TIMES[0]}"
            f"&lon_min={lon_c}&lat_min={lat_c}&lon_max={lon_c + 0.1}&lat_max={lat_c + 0.08}"
        )
        assert response.status_code == 200
        assert spy_irregular_padding == [1.0]

    def test_polygon_with_hole(self, client: TestClient):
        lons, lats = nodes()
        lon_c, lat_c = float(np.mean(lons)), float(np.mean(lats))
        self.check(
            client,
            polygon(
                square(lon_c - 0.15, lat_c - 0.1, lon_c + 0.15, lat_c + 0.1),
                square(lon_c - 0.05, lat_c - 0.03, lon_c + 0.05, lat_c + 0.03),
            ),
        )
