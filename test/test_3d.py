"""
test_3d.py — Tests for 3D (volumetric) dataset extraction and mesh.

A "3D dataset" is a regular grid with an additional vertical dimension
(e.g. pressure levels, altitude layers). The dataset has shape (time, level, lat, lon).

Tests cover:
- 2D slice extraction from a 3D dataset (providing a level coordinate)
- Full 3D volume extraction (is_3d=true)
- 3D extraction with a vertical bounding box (z_min / z_max)
- 3D GeoJSON output including 'level' coordinates
- 2D mesh from a 3D dataset (slice at a given level)
- 3D volumetric mesh generation
- Probe on a 3D dataset with levels
- Error cases: missing level on 2D request, z bbox out of range
"""

import os

import pytest
from fastapi.testclient import TestClient

import utils

# ---------------------------------------------------------------------------
# Dataset parameters
# ---------------------------------------------------------------------------
TIMES = 3
LEVELS = 4
LATS = 8
LONS = 10

LAT_START = 43.0
LAT_STEP = 0.5
LON_START = 2.0
LON_STEP = 0.5
LEVEL_START = 100.0  # e.g. pressure levels in hPa
LEVEL_STEP = 100.0  # 100, 200, 300, 400

DATASET_REGULAR = "dataset_regular_3d"
TMP_FOLDER = os.environ.get("TEST_TMP_FOLDER", "test/tests_tmp")


@pytest.mark.Dataset3D
class TestRegularGrid3D:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def test_generate_dataset(self):
        """Generate a synthetic 3D dataset (time × level × lat × lon) and save as NetCDF."""
        description = {
            "Value": {
                "type": "float",
                "method": "linear",
                "step": 1,
                "dimensions": [
                    {
                        "name": "time",
                        "type": "date",
                        "size": TIMES,
                        "start": "2026-01-01",
                        "freq": "D",
                    },
                    {
                        "name": "height",
                        "type": "float",
                        "size": LEVELS,
                        "start": LEVEL_START,
                        "step": LEVEL_STEP,
                    },
                    {
                        "name": "lat",
                        "type": "latitude",
                        "size": LATS,
                        "start": LAT_START,
                        "step": LAT_STEP,
                    },
                    {
                        "name": "lon",
                        "type": "longitude",
                        "size": LONS,
                        "start": LON_START,
                        "step": LON_STEP,
                    },
                ],
            }
        }
        dataset = utils.DatasetGenerator(description=description).generate()
        dataset.save(DATASET_REGULAR, to_netcdf=True)

        assert os.path.exists(os.path.join(TMP_FOLDER, f"{DATASET_REGULAR}.nc"))

    def test_convert_dataset(self, convert):
        """Convert the 3D NetCDF to Zarr with lon/lat/level/time variable mappings."""
        output_path = os.path.join(TMP_FOLDER, f"{DATASET_REGULAR}.zarr")
        convert(
            input_path=os.path.join(TMP_FOLDER, f"{DATASET_REGULAR}.nc"),
            output_path=output_path,
            config={
                "variables": {
                    "lon": "lon",
                    "lat": "lat",
                    "time": "time",
                    "level": "height",
                },
                "pipelines": {
                    "preprocess": ["load_from_netcdf", "unify_chunks", "save"]
                },
                "version": 2,
            },
        )
        assert os.path.exists(output_path)

    # ------------------------------------------------------------------
    # Extract — 2D slice from 3D dataset
    # ------------------------------------------------------------------

    def test_extract_2d_slice(self, client: TestClient):
        """Extracting a 2D slice by providing a level coordinate returns a flat grid."""
        response = client.get(
            f"/datasets/{DATASET_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&level={LEVEL_START}"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert "levels" in data
        assert len(data["values"]["Value"]) == LATS * LONS

    def test_extract_2d_missing_level_fails(self, client: TestClient):
        """Requesting 2D extraction (is_3d=false) without a level should fail."""
        response = client.get(
            f"/datasets/{DATASET_REGULAR}/extract?variable=Value&time=2026-01-01"
        )
        # Should return 400 or 422 because the level dimension is unsatisfied
        assert response.status_code in (400, 422)

    def test_extract_2d_slice_interpolated(self, client: TestClient):
        """Extracting a 2D slice at a non-existing level returns interpolated values."""
        level_mid = LEVEL_START + LEVEL_STEP / 2  # Midway between first two levels
        response = client.get(
            f"/datasets/{DATASET_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&level={level_mid}&interp_spatial_method=linear"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert "levels" in data
        assert len(data["values"]["Value"]) == LATS * LONS

    # ------------------------------------------------------------------
    # Extract — full 3D volume
    # ------------------------------------------------------------------

    def test_extract_3d_volume(self, client: TestClient):
        """3D extraction returns all levels × lat × lon points."""
        response = client.get(
            f"/datasets/{DATASET_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert "levels" in data
        assert len(data["values"]["Value"]) == LONS * LATS * LEVELS

    def test_extract_3d_levels_present(self, client: TestClient):
        """Levels array in 3D output must have the same length as values."""
        response = client.get(
            f"/datasets/{DATASET_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["levels"]) == len(data["values"]["Value"])

    def test_extract_3d_level_bbox(self, client: TestClient):
        """3D extraction with level_min/level_max returns only levels inside the range."""
        level_min = LEVEL_START
        level_max = LEVEL_START + LEVEL_STEP  # only first 2 levels

        response = client.get(
            f"/datasets/{DATASET_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
            f"&level_min={level_min}&level_max={level_max}"
        )
        assert response.status_code == 200
        data = response.json()
        levels = data["levels"]
        assert all(level_min <= level <= level_max for level in levels)
        # 2 levels × LATS × LONS
        assert len(data["values"]["Value"]) == 2 * LATS * LONS

    def test_extract_3d_inside_only(self, client: TestClient):
        """inside_only (default) on a 3D volume: the points of every level inside the
        longitude / latitude bounding box, aligned with their values."""
        query = (
            f"/datasets/{DATASET_REGULAR}/extract?variable=Value&time=2026-01-01&is_3d=true"
            "&lon_min=2.75&lon_max=3.75&lat_min=43.75&lat_max=44.75"
        )
        grid = client.get(query + "&inside_only=false").json()
        assert None in grid["values"]["Value"]  # padding outside the bounding box
        response = client.get(query)
        assert response.status_code == 200
        data = response.json()
        values = data["values"]["Value"]
        # 2 longitudes x 2 latitudes x every level
        assert len(values) == 2 * 2 * LEVELS
        assert data["shape"] == [len(values)]
        assert len(data["longitudes"]) == len(data["latitudes"]) == len(data["levels"]) == len(values)
        assert None not in values
        assert all(2.75 < lon < 3.75 for lon in data["longitudes"])
        assert all(43.75 < lat < 44.75 for lat in data["latitudes"])
        assert sorted(set(data["levels"])) == [LEVEL_START + i * LEVEL_STEP for i in range(LEVELS)]
        # Same (lon, lat, level) -> value as in the grid output
        expected = {
            (lon, lat, level): value
            for lon, lat, level, value in zip(
                grid["longitudes"], grid["latitudes"], grid["levels"], grid["values"]["Value"], strict=True
            )
        }
        for lon, lat, level, value in zip(
            data["longitudes"], data["latitudes"], data["levels"], values, strict=True
        ):
            assert expected[(lon, lat, level)] == value

    def test_extract_3d_level_and_bbox_conflicts(self, client: TestClient):
        """Specifying level along with level_min and level_max should return only the specified level, even if it is outside of level_min/level_max range."""
        level_min = LEVEL_START + LEVEL_STEP
        level_max = LEVEL_START + LEVEL_STEP * 2
        response = client.get(
            f"/datasets/{DATASET_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
            f"&level={LEVEL_START}&level_min={level_min}&level_max={level_max}"
        )
        assert response.status_code == 200
        data = response.json()
        levels = data["levels"]
        assert all(level == LEVEL_START for level in levels)

    def test_extract_3d_level_bbox_out_of_range(self, client: TestClient):
        """Level bounding box outside dataset extent should return an error."""
        response = client.get(
            f"/datasets/{DATASET_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
            f"&level_min=9999&level_max=99999"
        )
        assert response.status_code in (400, 404, 422)

    def test_extract_cells_data_mapping(self, client: TestClient):
        """Extract endpoint with mesh_data_mapping=cells returns a list of cell values."""
        response = client.get(
            f"/datasets/{DATASET_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true&mesh_data_mapping=cells"
        )

        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "Value" in data["values"]
        assert isinstance(data["values"]["Value"], list)
        assert len(data["values"]["Value"]) > 0
        assert all(isinstance(v, (int, float)) for v in data["values"]["Value"])
        assert len(data["longitudes"]) == (LONS + 1) * (LATS + 1) * (LEVELS + 1)

    # ------------------------------------------------------------------
    # Extract — GeoJSON 3D
    # ------------------------------------------------------------------

    def test_extract_3d_geojson(self, client: TestClient):
        """GeoJSON 3D output embeds level as the third coordinate."""
        response = client.get(
            f"/datasets/{DATASET_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true&format=geojson"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["type"] == "FeatureCollection"
        features = data["features"]
        assert len(features) > 0
        # Each feature must have a 3-element coordinate array [lon, lat, level]
        first_coords = features[0]["geometry"]["coordinates"]
        assert len(first_coords) == 3

    # ------------------------------------------------------------------
    # Probe
    # ------------------------------------------------------------------

    def test_probe_with_level(self, client: TestClient):
        """Probe at a 3D point with an explicit level coordinate."""
        response = client.post(
            f"/datasets/{DATASET_REGULAR}/probes?variables=Value&time=2026-01-01",
            json={
                "points": [{"lon": LON_START, "lat": LAT_START, "level": LEVEL_START}]
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert "variables" in data
        assert "Value" in data["variables"]
        values = data["values"]["Value"]
        assert isinstance(values, list)
        assert len(values) == 1
        assert all(isinstance(v, list) for v in values)

    def test_probe_with_level_geojson(self, client: TestClient):
        """Probe with an explicit level coordinate using GeoJSON input."""
        response = client.post(
            f"/datasets/{DATASET_REGULAR}/probes?variables=Value&time=2026-01-01",
            json={
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Point",
                            "coordinates": [LON_START, LAT_START, LEVEL_START],
                        },
                    }
                ],
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert "variables" in data
        assert "Value" in data["variables"]
        values = data["values"]["Value"]
        assert isinstance(values, list)
        assert len(values) == 1
        assert all(isinstance(v, list) for v in values)

    def test_probe_with_level_interpolation(self, client: TestClient):
        """Probe at a 3D point with interpolation between levels."""
        level_mid = LEVEL_START + LEVEL_STEP / 2  # Midway between first two levels
        point1 = client.get(
            f"/datasets/{DATASET_REGULAR}/probe?variables=Value&time=2026-01-01&lon={LON_START}&lat={LAT_START}&level={LEVEL_START}",
        )
        point2 = client.get(
            f"/datasets/{DATASET_REGULAR}/probe?variables=Value&time=2026-01-01&lon={LON_START}&lat={LAT_START}&level={LEVEL_START + LEVEL_STEP}",
        )
        point_interp = client.get(
            f"/datasets/{DATASET_REGULAR}/probe?variables=Value&time=2026-01-01&lon={LON_START}&lat={LAT_START}&level={level_mid}&interp_spatial_method=linear",
        )
        assert point1.status_code == 200
        assert point2.status_code == 200
        assert point_interp.status_code == 200
        data1 = point1.json()
        data2 = point2.json()
        data_interp = point_interp.json()
        val1 = data1["values"]["Value"][0]
        val2 = data2["values"]["Value"][0]
        val_interp = data_interp["values"]["Value"][0]
        assert val_interp == pytest.approx((val1 + val2) / 2, rel=0.1)

    def test_probe_interp_vars_level_snaps_time(self, client: TestClient):
        """`interp_vars=<level variable>` without a method interpolates the
        level linearly, while the time (not interpolated) is snapped to the
        closest dataset time step, which is the one reported. (The level
        variable of this dataset is named `height`.)"""
        level_mid = LEVEL_START + LEVEL_STEP / 2
        base = (
            f"/datasets/{DATASET_REGULAR}/probe?variables=Value"
            f"&lon={LON_START}&lat={LAT_START}"
        )
        point1 = client.get(base + f"&time=2026-01-01&level={LEVEL_START}")
        point2 = client.get(base + f"&time=2026-01-01&level={LEVEL_START + LEVEL_STEP}")
        response = client.get(
            base + f"&time=2026-01-01T05:00:00&level={level_mid}&interp_vars=height"
        )

        assert response.status_code == 200
        data = response.json()
        v1 = point1.json()["values"]["Value"][0]
        v2 = point2.json()["values"]["Value"][0]
        assert data["values"]["Value"][0] == pytest.approx((v1 + v2) / 2)
        assert data["times"][0].startswith("2026-01-01T00:00")

    # ------------------------------------------------------------------
    # Mesh — 2D slice
    # ------------------------------------------------------------------

    def test_mesh_2d_slice(self, client: TestClient):
        """Mesh endpoint on a 3D dataset without is_3d returns a 2D triangulated surface."""
        response = client.get(f"/datasets/{DATASET_REGULAR}/mesh")
        assert response.status_code == 200
        data = response.json()
        assert "vertices" in data
        assert "indices" in data
        assert data["is_3d"] is False
        assert len(data["vertices"]) > 0
        assert len(data["indices"]) > 0

    # ------------------------------------------------------------------
    # Mesh — 3D volume
    # ------------------------------------------------------------------

    def test_mesh_3d_volume(self, client: TestClient):
        """Mesh endpoint with is_3d=true returns a volumetric tetrahedral mesh."""
        response = client.get(f"/datasets/{DATASET_REGULAR}/mesh?is_3d=true")
        assert response.status_code == 200
        data = response.json()
        assert "vertices" in data
        assert "indices" in data
        assert data["is_3d"] is True
        assert len(data["vertices"]) > 0
        assert len(data["indices"]) > 0

    def test_mesh_3d_geojson(self, client: TestClient):
        """Mesh endpoint with is_3d=true and format=geojson returns a FeatureCollection with 3D coords."""
        response = client.get(
            f"/datasets/{DATASET_REGULAR}/mesh?is_3d=true&format=geojson"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["type"] == "FeatureCollection"
        features = data["features"]
        assert len(features) > 0
        first_coords = features[0]["geometry"]["coordinates"]
        assert len(first_coords) == 3

    # ------------------------------------------------------------------
    # Dataset metadata
    # ------------------------------------------------------------------

    def test_dataset_metadata_vertical_axis(self, client: TestClient):
        """Dataset metadata exposes Humidity variable and bounding box."""
        response = client.get(f"/datasets/{DATASET_REGULAR}/metadata")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == DATASET_REGULAR
        assert "vertical_axis" in data
        assert "height" in data["vertical_axis"]
        assert data["vertical_axis"]["height"]["min"] == LEVEL_START
        assert (
            data["vertical_axis"]["height"]["max"]
            == LEVEL_START + (LEVELS - 1) * LEVEL_STEP
        )


DATASET_NON_REGULAR = "dataset_3d_non_regular"
NR_LATS = 11
NR_LONS = 39
NR_LEVELS = 3
NR_LEVEL_START = 0
NR_LEVEL_STEP = 100


@pytest.mark.Dataset3D
class TestNonRegularGrid3D:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def test_generate_dataset(self):
        """Generate a synthetic 3D dataset (time × level × lat × lon) and save as NetCDF."""
        description = {
            "Value": {
                "type": "float",
                "method": "linear",
                "step": 1,
                "dimensions": [
                    {
                        "name": "time",
                        "type": "date",
                        "size": TIMES,
                        "start": "2026-01-01",
                        "freq": "D",
                    },
                    {"name": "DimK", "size": "lat.DimK"},
                    {"name": "DimJ", "size": "lat.DimJ"},
                    {"name": "DimI", "size": "lat.DimI"},
                ],
            },
            "lat": {
                "type": "load",
                "sample": "3d_grid.nc",
                "variable": "CoordY0",
                "dimensions": ["DimK", "DimJ", "DimI"],
            },
            "lon": {
                "type": "load",
                "sample": "3d_grid.nc",
                "variable": "CoordX0",
                "dimensions": ["DimK", "DimJ", "DimI"],
            },
            "level": {
                "type": "load",
                "sample": "3d_grid.nc",
                "variable": "CoordZ0",
                "dimensions": ["DimK", "DimJ", "DimI"],
            },
        }
        dataset = utils.DatasetGenerator(description=description).generate()
        dataset.save(DATASET_NON_REGULAR, to_netcdf=True)

        assert os.path.exists(os.path.join(TMP_FOLDER, f"{DATASET_NON_REGULAR}.nc"))

    def test_convert_dataset(self, convert):
        """Convert the 3D NetCDF to Zarr with lon/lat/level/time variable mappings."""
        output_path = os.path.join(TMP_FOLDER, f"{DATASET_NON_REGULAR}.zarr")
        convert(
            input_path=os.path.join(TMP_FOLDER, f"{DATASET_NON_REGULAR}.nc"),
            output_path=output_path,
            config={
                "variables": {
                    "lon": "lon",
                    "lat": "lat",
                    "time": "time",
                    "level": "level",
                },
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
        assert os.path.exists(output_path)

    # ------------------------------------------------------------------
    # Extract — 2D slice from 3D dataset
    # ------------------------------------------------------------------

    def test_extract_2d_slice(self, client: TestClient):
        """Extracting a 2D slice by providing a level coordinate returns a flat grid."""
        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&DimK=1"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert (
            "levels" in data
        )  # 2D slice but irregular grid => one value of level, but NR_LONS * NR_LATS values
        assert len(data["values"]["Value"]) == NR_LONS * NR_LATS

    def test_extract_2d_missing_level_fails(self, client: TestClient):
        """Requesting 2D extraction (is_3d=false) without a level should fail."""
        client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract?variable=Value&time=2026-01-01"
        )
        pytest.skip(
            "With irregular grids, extract allow latitude and longitude coordinates not to be fixed, and so their dimensions are not fixed either. But, as level share the same dimensions as lat/lon, it is currently not possible to check if the level dimension is fixed or not. This test should be re-enabled once we have a better way to check if the level dimension is satisfied or not."
        )

    def test_extract_2d_slice_with_level(self, client: TestClient):
        """Extracting a 2D slice from an irregular 3D dataset using level parameter."""
        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&level={NR_LEVEL_START}"
        )
        assert response.status_code == 200
        data = response.json()
        assert "Value" in data["values"]
        assert len(data["values"]["Value"]) == NR_LONS * NR_LATS
        assert data["values"]["Value"][0] == 0
        assert data["values"]["Value"][-1] == NR_LATS * NR_LONS - 1

    def test_extract_2d_slice_interpolated(self, client: TestClient):
        """Extracting a 2D slice at a non-existing level on an irregular grid returns interpolated values."""
        level_mid = NR_LEVEL_START + NR_LEVEL_STEP / 2
        slice1 = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&level={NR_LEVEL_START}"
        )
        slice2 = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&level={NR_LEVEL_START + NR_LEVEL_STEP}"
        )
        slice_interp = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&level={level_mid}&interp_spatial_method=linear"
        )
        assert slice1.status_code == 200
        assert slice2.status_code == 200
        assert slice_interp.status_code == 200
        data1 = slice1.json()
        data2 = slice2.json()
        data_interp = slice_interp.json()
        assert "Value" in data1["values"]
        assert "Value" in data2["values"]
        assert "Value" in data_interp["values"]
        assert all(
            data_interp["values"]["Value"][i]
            == pytest.approx(
                (data1["values"]["Value"][i] + data2["values"]["Value"][i]) / 2, rel=0.1
            )
            for i in range(len(data_interp["values"]["Value"]))
        )

    # ------------------------------------------------------------------
    # Extract — full 3D volume
    # ------------------------------------------------------------------

    def test_extract_3d_volume(self, client: TestClient):
        """3D extraction returns all levels × lat × lon points."""
        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert "levels" in data
        assert len(data["values"]["Value"]) == NR_LEVELS * NR_LONS * NR_LATS

    def test_extract_3d_levels_present(self, client: TestClient):
        """Levels array in 3D output must have the same length as values."""
        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["levels"]) == len(data["values"]["Value"])

    def test_extract_3d_level_bbox(self, client: TestClient):
        """3D extraction with level_min/level_max returns only levels inside the range."""
        z = 100

        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
            f"&level_min={z}&level_max={z}"
        )
        assert response.status_code == 200
        data = response.json()
        levels = data["levels"]
        assert all(z == level for level in levels)
        # 1 level × LATS × LONS
        assert len(data["values"]["Value"]) == 1 * NR_LATS * NR_LONS

    def test_extract_3d_level_bbox_out_of_range(self, client: TestClient):
        """Level bounding box outside dataset extent should return an error."""
        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
            f"&level_min=9999&level_max=99999"
        )
        assert response.status_code in (400, 404, 422)

    def test_extract_3d_full_bbox(self, client: TestClient):
        """3D extraction with lon/lat/level bounding box returns only points inside the box."""
        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
            f"&lon_min=2.0&lon_max=2.1&lat_min=50.96&lat_max=51.0&level_min=100&level_max=200"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert "levels" in data
        assert len(data["values"]["Value"]) > 0

    def test_extract_bbox_with_level_interpolated(self, client: TestClient):
        """3D extraction with lon/lat/level bounding box returns only points inside the box."""
        base_request = (
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
            f"&lon_min=2.0&lon_max=2.1&lat_min=50.96&lat_max=51.0&level="
        )
        slice1 = client.get(f"{base_request}100")
        slice2 = client.get(f"{base_request}200")
        slice_interp = client.get(f"{base_request}150&interp_spatial_method=linear")
        assert slice1.status_code == 200
        assert slice2.status_code == 200
        assert slice_interp.status_code == 200
        data1 = slice1.json()
        data2 = slice2.json()
        data_interp = slice_interp.json()
        values = data_interp["values"]["Value"]
        assert all(
            values[i] is None
            or values[i]
            == pytest.approx(
                (data1["values"]["Value"][i] + data2["values"]["Value"][i]) / 2, rel=0.1
            )
            for i in range(len(data_interp["values"]["Value"]))
        )

    # ------------------------------------------------------------------
    # Extract — GeoJSON 3D
    # ------------------------------------------------------------------

    def test_extract_3d_geojson(self, client: TestClient):
        """GeoJSON 3D output embeds level as the third coordinate."""
        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true&format=geojson"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["type"] == "FeatureCollection"
        features = data["features"]
        assert len(features) > 0
        # Each feature must have a 3-element coordinate array [lon, lat, level]
        first_coords = features[0]["geometry"]["coordinates"]
        assert len(first_coords) == 3

    # ------------------------------------------------------------------
    # Probe
    # ------------------------------------------------------------------

    def test_probe_with_level(self, client: TestClient):
        """Probe at a 3D point on irregular grid with explicit level coordinate."""
        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variable=Value&time=2026-01-01&lon=2.0644&lat=50.97832&level=100",
        )
        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert "variables" in data
        assert "Value" in data["variables"]
        values = data["values"]["Value"]
        assert isinstance(values, list)
        assert len(values) == 1

    def test_probe_with_level_geojson(self, client: TestClient):
        """Probe with explicit level coordinate on irregular grid using GeoJSON input."""
        response = client.post(
            f"/datasets/{DATASET_NON_REGULAR}/probes?variables=Value&time=2026-01-01&level=100",
            json={
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Point",
                            "coordinates": [2.0644, 50.97832],
                        },
                    }
                ],
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert "variables" in data
        assert "Value" in data["variables"]
        values = data["values"]["Value"]
        assert isinstance(values, list)
        assert len(values) == 1
        assert all(isinstance(v, list) for v in values)

    def test_probe_with_level_interpolation(self, client: TestClient):
        """Probe at a 3D point with level interpolation on irregular grid."""
        probe_lon = 2.06440
        probe_lat = 50.97832
        point1 = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01&lon={probe_lon}&lat={probe_lat}&level=100",
        )
        point2 = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01&lon={probe_lon}&lat={probe_lat}&level=200",
        )
        interp_point = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01&lon={probe_lon}&lat={probe_lat}&level=150&interp_spatial_method=idw&interp_spatial_params=radius:200",
        )

        assert point1.status_code == 200
        assert point2.status_code == 200
        assert interp_point.status_code == 200
        data1 = point1.json()
        data2 = point2.json()
        data_interp = interp_point.json()
        val1 = data1["values"]["Value"][0]
        val2 = data2["values"]["Value"][0]
        val_interp = data_interp["values"]["Value"][0]
        assert val1 < val_interp < val2

    def test_probe_level_interpolation_level_scale_default_matches_explicit(
        self, client: TestClient
    ):
        """Omitting `level_scale` must be identical to passing `level_scale:1`."""
        probe_lon = 2.06440
        probe_lat = 50.97832

        r_default = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=radius:200",
        )
        r_explicit = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=radius:200,level_scale:1",
        )

        assert r_default.status_code == 200
        assert r_explicit.status_code == 200
        assert r_default.json()["values"]["Value"] == r_explicit.json()["values"]["Value"]

    def test_probe_level_interpolation_level_scale_changes_weighting(
        self, client: TestClient
    ):
        """`level_scale` must have an actual effect on the IDW weighting."""
        probe_lon = 2.06440
        probe_lat = 50.97832

        point1 = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=100",
        )
        point2 = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=200",
        )
        assert point1.status_code == 200
        assert point2.status_code == 200
        val1 = point1.json()["values"]["Value"][0]
        val2 = point2.json()["values"]["Value"][0]

        r_small_scale = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=radius:200,level_scale:1",
        )
        r_large_scale = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=radius:200,level_scale:10000",
        )

        assert r_small_scale.status_code == 200
        assert r_large_scale.status_code == 200
        val_small_scale = r_small_scale.json()["values"]["Value"][0]
        val_large_scale = r_large_scale.json()["values"]["Value"][0]

        # Both remain a valid weighted average of the surrounding levels...
        assert val1 < val_small_scale < val2
        assert val1 < val_large_scale < val2
        # ...but level_scale genuinely changed the weighting, not just a
        # cosmetic no-op.
        assert val_small_scale != pytest.approx(val_large_scale)

    def test_probe_level_interpolation_invalid_level_scale(self, client: TestClient):
        """A non-positive `level_scale` is rejected with a clear error."""
        probe_lon = 2.06440
        probe_lat = 50.97832

        for invalid_value in ["0", "-1"]:
            response = client.get(
                f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
                f"&lon={probe_lon}&lat={probe_lat}&level=150"
                f"&interp_spatial_method=idw&interp_spatial_params=radius:200,level_scale:{invalid_value}",
            )
            assert response.status_code == 400
            assert response.json()["detail"]["error_code"] == "BAD_SELECTION"

    # ------------------------------------------------------------------
    # IDW neighbor selection: "k" (nearest-neighbors) vs "radius"
    # ------------------------------------------------------------------

    def test_probe_idw_default_is_knn(self, client: TestClient):
        """Omitting both `k` and `radius` must behave exactly like an
        explicit `k` equal to the built-in default (k-NN is now the default
        neighbor-selection strategy, no longer "radius")."""
        probe_lon = 2.06440
        probe_lat = 50.97832

        r_default = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw",
        )
        r_explicit_k = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=k:4",
        )

        assert r_default.status_code == 200
        assert r_explicit_k.status_code == 200
        assert (
            r_default.json()["values"]["Value"] == r_explicit_k.json()["values"]["Value"]
        )

    def test_probe_idw_explicit_radius_overrides_knn_default(self, client: TestClient):
        """Passing `radius` alone (no `k`) must still select radius mode,
        not the new k-NN default."""
        probe_lon = 2.06440
        probe_lat = 50.97832

        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=radius:200",
        )
        assert response.status_code == 200

    def test_probe_idw_k_wins_when_both_k_and_radius_given(self, client: TestClient):
        """If both `k` and `radius` are given, `k` takes precedence."""
        probe_lon = 2.06440
        probe_lat = 50.97832

        r_k_and_radius = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=k:4,radius:0.001",
        )
        r_k_only = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=k:4",
        )

        assert r_k_and_radius.status_code == 200
        assert r_k_only.status_code == 200
        # A `radius` this tiny would normally find no candidates at all
        # (NoDataInSelection) -- succeeding here, and matching the k-only
        # result, confirms "radius" was ignored in favor of "k".
        assert (
            r_k_and_radius.json()["values"]["Value"]
            == r_k_only.json()["values"]["Value"]
        )

    def test_probe_idw_invalid_k(self, client: TestClient):
        """A non-positive or non-integer `k` is rejected with a clear error."""
        probe_lon = 2.06440
        probe_lat = 50.97832

        for invalid_value in ["0", "-1", "abc"]:
            response = client.get(
                f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
                f"&lon={probe_lon}&lat={probe_lat}&level=150"
                f"&interp_spatial_method=idw&interp_spatial_params=k:{invalid_value}",
            )
            assert response.status_code == 400
            assert response.json()["detail"]["error_code"] == "BAD_SELECTION"

    def test_probe_idw_knn_mode_level_interpolation(self, client: TestClient):
        """"k" mode must interpolate between levels just like "radius" mode."""
        probe_lon = 2.06440
        probe_lat = 50.97832
        point1 = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=100",
        )
        point2 = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=200",
        )
        interp_point = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=k:6",
        )

        assert point1.status_code == 200
        assert point2.status_code == 200
        assert interp_point.status_code == 200
        val1 = point1.json()["values"]["Value"][0]
        val2 = point2.json()["values"]["Value"][0]
        val_interp = interp_point.json()["values"]["Value"][0]
        assert val1 < val_interp < val2

    def test_probe_idw_knn_mode_level_scale_changes_weighting(
        self, client: TestClient
    ):
        """`level_scale` must also affect "k" mode's weighting -- this is
        the mode whose neighbor *selection* now bakes `level_scale` into
        the KD-tree's own coordinates (previously the tree was built with
        the raw, unscaled level axis, biasing which neighbors "k" picked in
        the first place, regardless of how they were later weighted)."""
        probe_lon = 2.06440
        probe_lat = 50.97832

        point1 = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=100",
        )
        point2 = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=200",
        )
        assert point1.status_code == 200
        assert point2.status_code == 200
        val1 = point1.json()["values"]["Value"][0]
        val2 = point2.json()["values"]["Value"][0]

        r_small_scale = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=k:6,level_scale:1",
        )
        r_large_scale = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=150"
            "&interp_spatial_method=idw&interp_spatial_params=k:6,level_scale:10000",
        )

        assert r_small_scale.status_code == 200
        assert r_large_scale.status_code == 200
        val_small_scale = r_small_scale.json()["values"]["Value"][0]
        val_large_scale = r_large_scale.json()["values"]["Value"][0]

        assert val1 < val_small_scale < val2
        assert val1 < val_large_scale < val2
        assert val_small_scale != pytest.approx(val_large_scale)

    # ------------------------------------------------------------------
    # Mesh — 2D slice
    # ------------------------------------------------------------------

    def test_mesh_2d_slice(self, client: TestClient):
        """Mesh endpoint on a 3D dataset without is_3d returns a 2D triangulated surface."""
        response = client.get(f"/datasets/{DATASET_NON_REGULAR}/mesh")
        assert response.status_code == 200
        data = response.json()
        assert "vertices" in data
        assert "indices" in data
        assert data["is_3d"] is False
        assert len(data["vertices"]) > 0
        assert len(data["indices"]) > 0

    # ------------------------------------------------------------------
    # Mesh — 3D volume
    # ------------------------------------------------------------------

    def test_mesh_3d_volume(self, client: TestClient):
        """Mesh endpoint with is_3d=true returns a volumetric tetrahedral mesh."""
        response = client.get(f"/datasets/{DATASET_NON_REGULAR}/mesh?is_3d=true")
        assert response.status_code == 200
        data = response.json()
        assert "vertices" in data
        assert "indices" in data
        assert data["is_3d"] is True
        assert len(data["vertices"]) > 0
        assert len(data["indices"]) > 0

    def test_mesh_3d_geojson(self, client: TestClient):
        """Mesh endpoint with is_3d=true and format=geojson returns a FeatureCollection with 3D coords."""
        response = client.get(
            f"/datasets/{DATASET_NON_REGULAR}/mesh?is_3d=true&format=geojson"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["type"] == "FeatureCollection"
        features = data["features"]
        assert len(features) > 0
        first_coords = features[0]["geometry"]["coordinates"]
        assert len(first_coords) == 3

    # ------------------------------------------------------------------
    # Dataset metadata
    # ------------------------------------------------------------------

    def test_dataset_metadata_vertical_axis(self, client: TestClient):
        """Dataset metadata exposes Humidity variable and bounding box."""
        response = client.get(f"/datasets/{DATASET_NON_REGULAR}/metadata")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == DATASET_NON_REGULAR
        assert "vertical_axis" in data
        assert "level" in data["vertical_axis"]
        assert data["vertical_axis"]["level"]["min"] == NR_LEVEL_START
        assert (
            data["vertical_axis"]["level"]["max"]
            == NR_LEVEL_START + (NR_LEVELS - 1) * NR_LEVEL_STEP
        )


DATASET_MIXED = "dataset_3d_irregular_spatial_regular_vertical"


@pytest.mark.Dataset3D
class TestSimplifyGrid3D:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def test_generate_dataset(self):
        """Generate a synthetic 3D dataset (time × level × lat × lon) and save as NetCDF."""
        description = {
            "Value": {
                "type": "float",
                "method": "linear",
                "step": 1,
                "dimensions": [
                    {
                        "name": "time",
                        "type": "date",
                        "size": TIMES,
                        "start": "2026-01-01",
                        "freq": "D",
                    },
                    {"name": "DimK", "size": "lat.DimK"},
                    {"name": "DimJ", "size": "lat.DimJ"},
                    {"name": "DimI", "size": "lat.DimI"},
                ],
            },
            "lat": {
                "type": "load",
                "sample": "3d_grid.nc",
                "variable": "CoordY0",
                "dimensions": ["DimK", "DimJ", "DimI"],
            },
            "lon": {
                "type": "load",
                "sample": "3d_grid.nc",
                "variable": "CoordX0",
                "dimensions": ["DimK", "DimJ", "DimI"],
            },
            "height": {
                "type": "load",
                "sample": "3d_grid.nc",
                "variable": "CoordZ0",
                "dimensions": ["DimK", "DimJ", "DimI"],
            },
        }
        dataset = utils.DatasetGenerator(description=description).generate()
        dataset.save(DATASET_MIXED, to_netcdf=True)

        assert os.path.exists(os.path.join(TMP_FOLDER, f"{DATASET_MIXED}.nc"))

    def test_convert_dataset(self, convert):
        """Convert the 3D NetCDF to Zarr with lon/lat/level/time variable mappings."""
        output_path = os.path.join(TMP_FOLDER, f"{DATASET_MIXED}.zarr")
        convert(
            input_path=os.path.join(TMP_FOLDER, f"{DATASET_MIXED}.nc"),
            output_path=output_path,
            config={
                "variables": {
                    "lon": "lon",
                    "lat": "lat",
                    "time": "time",
                    "level": "height",
                },
                "reprojection": {"fromCrs": "EPSG:32631", "toCrs": "EPSG:4326"},
                "pipelines": {
                    "preprocess": [
                        "load_from_netcdf",
                        "reproject_coordinates",
                        "simplify_grid",
                        "unify_chunks",
                        "save",
                    ]
                },
                "version": 2,
            },
        )
        assert os.path.exists(output_path)

    # ------------------------------------------------------------------
    # Extract — 2D slice from 3D dataset
    # ------------------------------------------------------------------

    def test_extract_2d_slice(self, client: TestClient):
        """Extracting a 2D slice by providing a level coordinate returns a flat grid."""
        response = client.get(
            f"/datasets/{DATASET_MIXED}/extract?variable=Value&time=2026-01-01&DimK=1"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert (
            "levels" not in data
        )  # 2D slice: no level in output as selected with dimension | TODO: get corresponding level value to add in output data
        assert len(data["values"]["Value"]) == NR_LONS * NR_LATS

    def test_extract_2d_missing_level_fails(self, client: TestClient):
        """Requesting 2D extraction (is_3d=false) without a level should fail."""
        response = client.get(
            f"/datasets/{DATASET_MIXED}/extract?variable=Value&time=2026-01-01"
        )
        assert response.status_code in (400, 422)

    def test_extract_2d_slice_with_level(self, client: TestClient):
        """Extracting a 2D slice from an irregular 3D dataset using level parameter."""
        response = client.get(
            f"/datasets/{DATASET_MIXED}/extract"
            f"?variable=Value&time=2026-01-01&level={NR_LEVEL_START}"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert "levels" in data  # 2D slice: no level in output
        assert len(data["values"]["Value"]) == NR_LONS * NR_LATS

    # ------------------------------------------------------------------
    # Extract — full 3D volume
    # ------------------------------------------------------------------

    def test_extract_3d_volume(self, client: TestClient):
        """3D extraction returns all levels × lat × lon points."""
        response = client.get(
            f"/datasets/{DATASET_MIXED}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert "levels" in data
        assert len(data["values"]["Value"]) == NR_LEVELS * NR_LONS * NR_LATS

    def test_extract_3d_level_bbox(self, client: TestClient):
        """3D extraction with level_min/level_max returns only levels inside the range."""
        z = 100

        response = client.get(
            f"/datasets/{DATASET_MIXED}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
            f"&level_min={z}&level_max={z}"
        )
        assert response.status_code == 200
        data = response.json()
        levels = data["levels"]
        assert all(z == level for level in levels)
        # 1 level × LATS × LONS
        assert len(data["values"]["Value"]) == 1 * NR_LATS * NR_LONS

    def test_extract_3d_level_bbox_out_of_range(self, client: TestClient):
        """Level bounding box outside dataset extent should return an error."""
        response = client.get(
            f"/datasets/{DATASET_MIXED}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true"
            f"&level_min=9999&level_max=99999"
        )
        assert response.status_code in (400, 404, 422)

    # ------------------------------------------------------------------
    # Extract — GeoJSON 3D
    # ------------------------------------------------------------------

    def test_extract_3d_geojson(self, client: TestClient):
        """GeoJSON 3D output embeds level as the third coordinate."""
        response = client.get(
            f"/datasets/{DATASET_MIXED}/extract"
            f"?variable=Value&time=2026-01-01&is_3d=true&format=geojson"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["type"] == "FeatureCollection"
        features = data["features"]
        assert len(features) > 0
        # Each feature must have a 3-element coordinate array [lon, lat, level]
        first_coords = features[0]["geometry"]["coordinates"]
        assert len(first_coords) == 3

    # ------------------------------------------------------------------
    # Probe
    # ------------------------------------------------------------------

    def test_probe_with_level(self, client: TestClient):
        """Probe at a 3D point on irregular grid with explicit level coordinate."""
        response = client.get(
            f"/datasets/{DATASET_MIXED}/probe?variable=Value&time=2026-01-01&lon=2.0644&lat=50.97832&level=100",
        )
        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert "variables" in data
        assert "Value" in data["variables"]
        values = data["values"]["Value"]
        assert isinstance(values, list)
        assert len(values) == 1

    def test_probe_with_level_geojson(self, client: TestClient):
        """Probe with explicit level coordinate on irregular grid using GeoJSON input."""
        response = client.post(
            f"/datasets/{DATASET_MIXED}/probes?variables=Value&time=2026-01-01",
            json={
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Point",
                            "coordinates": [2.0644, 50.97832, 100],
                        },
                    }
                ],
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert "variables" in data
        assert "Value" in data["variables"]
        values = data["values"]["Value"]
        assert isinstance(values, list)
        assert len(values) == 1
        assert all(isinstance(v, list) for v in values)

    def test_probe_with_level_interpolation(self, client: TestClient):
        """Probe at a 3D point with level interpolation on irregular grid."""
        probe_lon = 2.06440
        probe_lat = 50.97832
        point1 = client.get(
            f"/datasets/{DATASET_MIXED}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=100"
            "&interp_spatial_method=idw&interp_spatial_params=radius:200",
        )
        point2 = client.get(
            f"/datasets/{DATASET_MIXED}/probe?variables=Value&time=2026-01-01"
            f"&lon={probe_lon}&lat={probe_lat}&level=200"
            "&interp_spatial_method=idw&interp_spatial_params=radius:200",
        )
        assert point1.status_code == 200
        assert point2.status_code == 200
        val1 = point1.json()["values"]["Value"][0]
        val2 = point2.json()["values"]["Value"][0]

        for level, fraction in ((125, 0.25), (175, 0.75)):
            response = client.get(
                f"/datasets/{DATASET_MIXED}/probe?variables=Value&time=2026-01-01"
                f"&lon={probe_lon}&lat={probe_lat}&level={level}"
                "&interp_spatial_method=idw&interp_spatial_params=radius:200",
            )
            assert response.status_code == 200
            val_interp = response.json()["values"]["Value"][0]
            expected = val1 + fraction * (val2 - val1)
            assert val_interp == pytest.approx(expected, rel=1e-3)

    # ------------------------------------------------------------------
    # Mesh — 2D slice
    # ------------------------------------------------------------------

    def test_mesh_2d_slice(self, client: TestClient):
        """Mesh endpoint on a 3D dataset without is_3d returns a 2D triangulated surface."""
        response = client.get(f"/datasets/{DATASET_MIXED}/mesh")
        assert response.status_code == 200
        data = response.json()
        assert "vertices" in data
        assert "indices" in data
        assert data["is_3d"] is False
        assert len(data["vertices"]) > 0
        assert len(data["indices"]) > 0

    # ------------------------------------------------------------------
    # Mesh — 3D volume
    # ------------------------------------------------------------------

    def test_mesh_3d_volume(self, client: TestClient):
        """Mesh endpoint with is_3d=true returns a volumetric tetrahedral mesh."""
        response = client.get(f"/datasets/{DATASET_MIXED}/mesh?is_3d=true")
        assert response.status_code == 200
        data = response.json()
        assert "vertices" in data
        assert "indices" in data
        assert data["is_3d"] is True
        assert len(data["vertices"]) > 0
        assert len(data["indices"]) > 0

    def test_mesh_3d_geojson(self, client: TestClient):
        """Mesh endpoint with is_3d=true and format=geojson returns a FeatureCollection with 3D coords."""
        response = client.get(
            f"/datasets/{DATASET_MIXED}/mesh?is_3d=true&format=geojson"
        )
        assert response.status_code == 200
        data = response.json()
        assert data["type"] == "FeatureCollection"
        features = data["features"]
        assert len(features) > 0
        first_coords = features[0]["geometry"]["coordinates"]
        assert len(first_coords) == 3

    # ------------------------------------------------------------------
    # Dataset metadata
    # ------------------------------------------------------------------

    def test_dataset_metadata_vertical_axis(self, client: TestClient):
        """Dataset metadata exposes Humidity variable and bounding box."""
        response = client.get(f"/datasets/{DATASET_MIXED}/metadata")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == DATASET_MIXED
        assert "vertical_axis" in data
        assert "height" in data["vertical_axis"]
        assert data["vertical_axis"]["height"]["min"] == NR_LEVEL_START
        assert (
            data["vertical_axis"]["height"]["max"]
            == NR_LEVEL_START + (NR_LEVELS - 1) * NR_LEVEL_STEP
        )


DATASET_MULTILEVEL = "dataset_3d_multilevel"


@pytest.mark.Dataset3D
class TestDataset3DMultiLevel:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def test_generate_dataset(self):
        description = {
            "temperature": {
                "type": "float",
                "method": "linear",
                "attributes": {"typeOfLevel": "isobaricInhPa"},
                "dimensions": [
                    {
                        "name": "time",
                        "type": "date",
                        "size": TIMES,
                        "start": "2026-01-01",
                        "freq": "D",
                    },
                    {
                        "name": "isobaricInhPa",
                        "type": "float",
                        "size": LEVELS,
                        "start": 1000.0,
                        "step": -100.0,
                    },
                    {
                        "name": "lat",
                        "type": "latitude",
                        "size": LATS,
                        "start": LAT_START,
                        "step": LAT_STEP,
                    },
                    {
                        "name": "lon",
                        "type": "longitude",
                        "size": LONS,
                        "start": LON_START,
                        "step": LON_STEP,
                    },
                ],
            },
            "wind": {
                "type": "float",
                "method": "linear",
                "attributes": {"typeOfLevel": "heightAboveGround"},
                "dimensions": [
                    {
                        "name": "time",
                        "size": TIMES,
                    },
                    {
                        "name": "heightAboveGround",
                        "type": "float",
                        "size": 2,
                        "start": 2.0,
                        "step": 8.0,
                    },
                    {
                        "name": "lat",
                        "size": LATS,
                    },
                    {
                        "name": "lon",
                        "size": LONS,
                    },
                ],
            },
        }
        dataset = utils.DatasetGenerator(description=description).generate()
        dataset.save(DATASET_MULTILEVEL, to_netcdf=True)
        assert os.path.exists(os.path.join(TMP_FOLDER, f"{DATASET_MULTILEVEL}.nc"))

    def test_convert_dataset(self, convert):
        output_path = os.path.join(TMP_FOLDER, f"{DATASET_MULTILEVEL}.zarr")
        convert(
            input_path=os.path.join(TMP_FOLDER, f"{DATASET_MULTILEVEL}.nc"),
            output_path=output_path,
            config={
                "variables": {
                    "lon": "lon",
                    "lat": "lat",
                    "time": "time",
                    "level": "ATTRS.typeOfLevel",
                },
                "pipelines": {
                    "preprocess": ["load_from_netcdf", "unify_chunks", "save"]
                },
                "version": 2,
            },
        )
        assert os.path.exists(output_path)

    # ------------------------------------------------------------------
    # Mesh — 3D volume
    # ------------------------------------------------------------------

    def test_mesh_3d_variable_specific(self, client: TestClient):
        response = client.get(
            f"/datasets/{DATASET_MULTILEVEL}/mesh?is_3d=true&variable=wind"
        )
        assert response.status_code == 200
        data = response.json()
        assert "vertices" in data
        assert data["is_3d"] is True

    def test_mesh_3d_no_variable(self, client: TestClient):
        response = client.get(f"/datasets/{DATASET_MULTILEVEL}/mesh?is_3d=true")
        # Should fail with NO_LEVEL_VARIABLE because the dataset has multiple level types
        assert response.status_code in (400, 422)

    def test_mesh_3d_level_variable_specific(self, client: TestClient):
        response = client.get(
            f"/datasets/{DATASET_MULTILEVEL}/mesh?is_3d=true&level_variable=heightAboveGround"
        )
        assert response.status_code == 200
        data = response.json()
        assert "vertices" in data
        assert data["is_3d"] is True

    # ------------------------------------------------------------------
    # Probe
    # ------------------------------------------------------------------

    def test_probe_multilevel(self, client: TestClient):
        response = client.post(
            f"/datasets/{DATASET_MULTILEVEL}/probes?time=2026-01-01&variables=temperature&variables=wind",
            json={"points": [{"lon": LON_START, "lat": LAT_START}]},
        )
        assert response.status_code == 400

    def test_probe_multilevel_geojson(self, client: TestClient):
        response = client.post(
            f"/datasets/{DATASET_MULTILEVEL}/probes?time=2026-01-01&variables=temperature&variables=wind",
            json={
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Point",
                            "coordinates": [LON_START, LAT_START],
                        },
                    }
                ],
            },
        )
        assert response.status_code == 400

    def test_probe(self, client: TestClient):
        response = client.post(
            f"/datasets/{DATASET_MULTILEVEL}/probes?time=2026-01-01&variables=temperature&isobaricInhPa=100",
            json={"points": [{"lon": LON_START, "lat": LAT_START}]},
        )
        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert "variables" in data
        assert "temperature" in data["variables"]
        values = data["values"]["temperature"]
        assert isinstance(values, list)
        assert len(values) == 1  # 1 probe points
        assert all(
            isinstance(v, list) and len(v) == 1 for v in values
        )  # 1 time steps requested

    def test_probe_geojson(self, client: TestClient):
        response = client.post(
            f"/datasets/{DATASET_MULTILEVEL}/probes?time=2026-01-01&variables=temperature&isobaricInhPa=100",
            json={
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "Point",
                            "coordinates": [LON_START, LAT_START],
                        },
                    }
                ],
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert "variables" in data
        assert "temperature" in data["variables"]
        values = data["values"]["temperature"]
        assert isinstance(values, list)
        assert len(values) == 1  # 1 probe points
        assert all(
            isinstance(v, list) and len(v) == 1 for v in values
        )  # 1 time steps requested

    # ------------------------------------------------------------------
    # Extract
    # ------------------------------------------------------------------

    def test_extract_with_spatial_dimension_fixed(self, client: TestClient):
        response = client.get(
            f"/datasets/{DATASET_MULTILEVEL}/extract?variable=wind&time=2026-01-01&is_3d=true&heightAboveGround=7.0"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert "levels" in data

    def test_extract(self, client: TestClient):
        response = client.get(
            f"/datasets/{DATASET_MULTILEVEL}/extract?variable=wind&time=2026-01-01&is_3d=true"
        )
        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert "levels" in data

    # ------------------------------------------------------------------
    # Dataset metadata
    # ------------------------------------------------------------------

    def test_dataset_metadata_vertical_axis(self, client: TestClient):
        """Dataset metadata exposes Humidity variable and bounding box."""
        response = client.get(f"/datasets/{DATASET_MULTILEVEL}/metadata")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == DATASET_MULTILEVEL
        assert "vertical_axis" in data
        assert "isobaricInhPa" in data["vertical_axis"]
        assert (
            data["vertical_axis"]["isobaricInhPa"]["min"]
            == 1000.0 + (LEVELS - 1) * -100.0
        )
        assert data["vertical_axis"]["isobaricInhPa"]["max"] == 1000.0
        assert "heightAboveGround" in data["vertical_axis"]
        assert data["vertical_axis"]["heightAboveGround"]["min"] == 2.0
        assert data["vertical_axis"]["heightAboveGround"]["max"] == 2.0 + 8.0
