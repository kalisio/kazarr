"""
test_regular_grid.py — Tests for regular grid datasets.

A "regular grid" has 1D lat and lon coordinates on independent dimensions,
e.g. dataset[lat].dims == ("lat",) and dataset[lon].dims == ("lon",).
This is the simplest and most common case (e.g. ERA5-style data).
"""

import os

import pytest
from fastapi.testclient import TestClient

import utils

# ---------------------------------------------------------------------------
# Dataset parameters — used both for generation and for assertions
# ---------------------------------------------------------------------------
TIMES = 5
LATS = 10
LONS = 15
LAT_START = 45.1
LAT_STEP = 0.1
LON_START = 10.1
LON_STEP = 0.1

DATASET_NAME = "regular_grid"
DATASET_NAME_COMPLEX = "regular_grid_complex"
TMP_FOLDER = os.environ.get("TEST_TMP_FOLDER", "test/tests_tmp")
LEVELS = 3


@pytest.mark.RegularGrid
class TestRegularGrid:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    # ------------------------------------------------------------------
    # Setup: generate + convert dataset
    # ------------------------------------------------------------------

    def test_generate_dataset(self):
        """Generate a synthetic regular-grid dataset and save as NetCDF."""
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
        dataset.save(DATASET_NAME, to_netcdf=True)

        assert os.path.exists(os.path.join(TMP_FOLDER, f"{DATASET_NAME}.nc"))

    def test_convert_dataset(self, convert):
        """Convert the NetCDF to Zarr format via conversion_tool."""
        output_path = os.path.join(TMP_FOLDER, f"{DATASET_NAME}.zarr")
        convert(
            input_path=os.path.join(TMP_FOLDER, f"{DATASET_NAME}.nc"),
            output_path=output_path,
            config={
                "variables": {"lon": "lon", "lat": "lat", "time": "time"},
                "pipelines": {
                    "preprocess": ["load_from_netcdf", "unify_chunks", "save"]
                },
                "version": 2,
            },
            mesh_type="regular",
        )

        assert os.path.exists(output_path)

    # ------------------------------------------------------------------
    # Extract — raw format
    # ------------------------------------------------------------------

    def test_extract(self, client: TestClient):
        """Basic extraction at a specific time step returns expected bounds."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-03"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["variables"]["Value"]["bounds"] == {"min": 300, "max": 449}
        assert "variables" in data
        assert "longitudes" in data
        assert "latitudes" in data
        assert "values" in data
        assert len(data["values"]["Value"]) == LATS * LONS

    def test_extract_without_time(self, client: TestClient):
        """Extraction without time returns all available timesteps."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value"
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert len(data["times"]) == TIMES
        assert "values" in data
        assert len(data["values"]["Value"]) == TIMES
        assert len(data["values"]["Value"][0]) == LATS * LONS

    def test_extract_time_range(self, client: TestClient):
        """Extraction with a time range returns multiple timesteps."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-02/2026-01-04"
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert len(data["times"]) == 3
        assert "values" in data
        assert len(data["values"]["Value"]) == 3
        assert len(data["values"]["Value"][0]) == LATS * LONS

    def test_extract_invalid_time(self, client: TestClient):
        """Extraction with an invalid time format returns a 400 error."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=invalid-date"
        )
        assert response.status_code == 400
        assert "INVALID_DATETIME_FORMAT" in response.text

    def test_extract_invalid_time_range(self, client: TestClient):
        """Extraction with an invalid time range syntax returns a 400 error."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-01/2026-01-02/2026-01-03"
        )
        assert response.status_code == 400
        assert "INVALID_TIME_RANGE" in response.text

    def test_extract_time_interpolation(self, client: TestClient):
        """Time interpolation between two steps returns midpoint values."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract"
            "?variable=Value&time=2026-01-03T12:00:00&interp_time=true&interp_vars_method=linear"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["variables"]["Value"]["bounds"] == {"min": 375, "max": 524}

    def test_extract_geojson(self, client: TestClient):
        """GeoJSON format returns a valid FeatureCollection."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-01&format=geojson"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["type"] == "FeatureCollection"
        assert "features" in data
        assert len(data["features"]) > 0
        # Each feature should have a point geometry and a value property
        feature = data["features"][0]
        assert feature["geometry"]["type"] == "Point"
        assert "Value" in feature["properties"]
        assert isinstance(feature["properties"]["Value"], (int, float))

    def test_extract_geojson_without_time(self, client: TestClient):
        """GeoJSON extraction without time returns a FeatureCollection with all timestep values."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&format=geojson"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["type"] == "FeatureCollection"
        assert "properties" in data
        assert "times" in data["properties"]
        assert len(data["properties"]["times"]) == TIMES
        assert isinstance(data["features"][0]["properties"]["Value"], list)
        assert len(data["features"][0]["properties"]["Value"]) == TIMES

    def test_extract_geojson_time_interpolation(self, client: TestClient):
        """GeoJSON format with time interpolation returns scalar values."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-03T12:00:00&interp_time=true&interp_vars_method=linear&format=geojson"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["type"] == "FeatureCollection"
        assert len(data["features"]) > 0
        feature = data["features"][0]
        assert "Value" in feature["properties"]
        assert isinstance(feature["properties"]["Value"], (int, float))

    def test_extract_cells_data_mapping(self, client: TestClient):
        """Extract endpoint with mesh_data_mapping=cells returns a list of cell values."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-01&mesh_data_mapping=cells"
        )

        assert response.status_code == 200
        data = response.json()
        assert "values" in data
        assert "Value" in data["values"]
        assert isinstance(data["values"]["Value"], list)
        assert len(data["values"]["Value"]) > 0
        assert all(isinstance(v, (int, float)) for v in data["values"]["Value"])
        assert len(data["longitudes"]) == (LATS + 1) * (LONS + 1)

    def test_extract_tile(self, client: TestClient):
        """Bounding box extraction returns only points inside the box."""
        lat_min = LAT_START + 0.25
        lat_max = LAT_START + LAT_STEP * LATS - 0.25
        lon_min = LON_START + 0.25
        lon_max = LON_START + LON_STEP * LONS - 0.25

        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-01"
            f"&lat_min={lat_min}&lat_max={lat_max}&lon_min={lon_min}&lon_max={lon_max}"
        )

        assert response.status_code == 200
        data = response.json()

        min_lat = min_lon = float("inf")
        max_lat = max_lon = float("-inf")
        for idx, value in enumerate(data["values"]["Value"]):
            if value is not None:
                current_lat = data["latitudes"][idx]
                current_lon = data["longitudes"][idx]
                min_lat = min(min_lat, current_lat)
                max_lat = max(max_lat, current_lat)
                min_lon = min(min_lon, current_lon)
                max_lon = max(max_lon, current_lon)

        assert min_lat >= lat_min
        assert max_lat <= lat_max
        assert min_lon >= lon_min
        assert max_lon <= lon_max

    def test_extract_tile_without_time(self, client: TestClient):
        """Bounding box extraction without time returns all timestep values."""
        lat_min = LAT_START + 0.25
        lat_max = LAT_START + LAT_STEP * LATS - 0.25
        lon_min = LON_START + 0.25
        lon_max = LON_START + LON_STEP * LONS - 0.25

        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&lat_min={lat_min}&lat_max={lat_max}&lon_min={lon_min}&lon_max={lon_max}"
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert len(data["times"]) == TIMES
        assert len(data["values"]["Value"]) == TIMES
        assert len(data["values"]["Value"][0]) > 0

    def test_extract_bounding_box_out_of_range(self, client: TestClient):
        """Bounding box entirely outside dataset extent should return an error."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-01"
            "&lat_min=-90&lat_max=-80&lon_min=-180&lon_max=-170"
        )

        assert response.status_code == 400

    # ------------------------------------------------------------------
    # Extract — mesh format
    # ------------------------------------------------------------------

    def test_extract_mesh(self, client: TestClient):
        """Mesh extraction with tile size returns correct vertex and index counts."""
        mesh_tile_size = 5
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-01"
            f"&format=mesh&mesh_tile_size={mesh_tile_size}"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["bounds"] == {"min": 0, "max": 149}
        assert len(data["values"]) == mesh_tile_size * mesh_tile_size
        assert "vertices" in data
        assert "indices" in data
        # Expected triangles: (N-1)*(N-1)*2, each with 3 indices
        expected_indices = (mesh_tile_size - 1) ** 2 * 6
        assert len(data["indices"]) == expected_indices

    def test_extract_mesh_interpolation(self, client: TestClient):
        """Mesh extraction with spatial interpolation returns expected edge values."""
        mesh_tile_size = 5
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-01"
            f"&format=mesh&mesh_tile_size={mesh_tile_size}&interp_spatial_method=linear"
        )

        assert response.status_code == 200
        data = response.json()
        assert data["bounds"] == {"min": 0, "max": 149}
        assert len(data["values"]) == mesh_tile_size * mesh_tile_size

        start_val = data["values"][0]
        end_val = data["values"][mesh_tile_size - 1]
        for i in range(mesh_tile_size):
            expected_val = start_val + (end_val - start_val) / (mesh_tile_size - 1) * i
            assert data["values"][i] == pytest.approx(expected_val)

    @pytest.mark.parametrize(
        "flag, method",
        [("&interp_spatial=true", "linear"), ("&interp_spatial=false", "nearest")],
    )
    def test_extract_mesh_interp_spatial(self, client: TestClient, flag, method):
        """`interp_spatial=true` resamples like `interp_spatial_method=linear`,
        `interp_spatial=false` like nearest."""
        base = (
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-01"
            "&format=mesh&mesh_tile_size=7"
        )
        r_flag = client.get(base + flag)
        r_method = client.get(base + f"&interp_spatial_method={method}")

        assert r_flag.status_code == 200
        assert r_flag.json()["values"] == r_method.json()["values"]

    def test_extract_mesh_method_overrides_interp_spatial(self, client: TestClient):
        """An explicit `interp_spatial_method` wins over `interp_spatial`."""
        base = (
            f"/datasets/{DATASET_NAME}/extract?variable=Value&time=2026-01-01"
            "&format=mesh&mesh_tile_size=7"
        )
        r_both = client.get(base + "&interp_spatial=true&interp_spatial_method=nearest")
        r_nearest = client.get(base + "&interp_spatial_method=nearest")
        r_linear = client.get(base + "&interp_spatial_method=linear")

        assert r_both.json()["values"] == r_nearest.json()["values"]
        assert r_both.json()["values"] != r_linear.json()["values"]

    # ------------------------------------------------------------------
    # Probe
    # ------------------------------------------------------------------

    def test_probe_nearest(self, client: TestClient):
        """Probe at a known grid point returns a single scalar value."""
        lon = LON_START
        lat = LAT_START
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&lon={lon}&lat={lat}"
        )

        assert response.status_code == 200
        data = response.json()
        assert "variables" in data
        assert "Value" in data["variables"]
        values = data["values"]["Value"]
        assert isinstance(values, list)
        assert len(values) > 0

    @pytest.mark.parametrize(
        "lon, lat",
        [
            (LON_START - 1, LAT_START + LAT_STEP),  # west of the grid
            (LON_START + LON_STEP * LONS + 1, LAT_START),  # east of the grid
            (LON_START, LAT_START - 1),  # south of the grid
            (LON_START, LAT_START + LAT_STEP * LATS + 1),  # north of the grid
        ],
    )
    def test_probe_outside_grid(self, client: TestClient, lon, lat):
        """Without spatial interpolation, a probe outside the grid must not
        return the value of the closest edge node: a single probe fails with
        LOCATION_OUT_OF_BOUNDS, reporting the probe and the grid extent."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&lon={lon}&lat={lat}"
        )

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert detail["error_code"] == "LOCATION_OUT_OF_BOUNDS"
        assert detail["payload"]["lon"] == pytest.approx(lon)
        assert detail["payload"]["lat"] == pytest.approx(lat)
        assert detail["payload"]["grid_bounds"] == pytest.approx(
            {
                "lon_min": LON_START,
                "lon_max": LON_START + LON_STEP * (LONS - 1),
                "lat_min": LAT_START,
                "lat_max": LAT_START + LAT_STEP * (LATS - 1),
            }
        )

    def test_probe_just_outside_grid(self, client: TestClient):
        """A probe a fraction of a cell beyond the last node is outside the
        grid (data on vertices)."""
        lon = LON_START + LON_STEP * (LONS - 1) + LON_STEP / 4
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&lon={lon}&lat={LAT_START}"
        )

        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "LOCATION_OUT_OF_BOUNDS"

    def test_probe_on_grid_edge(self, client: TestClient):
        """A probe exactly on the last node is inside the grid."""
        lon = LON_START + LON_STEP * (LONS - 1)
        lat = LAT_START + LAT_STEP * (LATS - 1)
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&lon={lon}&lat={lat}"
        )

        assert response.status_code == 200
        assert all(v is not None for v in response.json()["values"]["Value"])

    # ------------------------------------------------------------------
    # Single probe — out-of-bounds errors
    # ------------------------------------------------------------------
    # A single probe that can only return null values fails with the reason
    # why. The dataset spans 2026-01-01 → 2026-01-05.

    def test_probe_outside_grid_with_interpolation(self, client: TestClient):
        """With spatial interpolation too, a single probe outside the grid
        fails with LOCATION_OUT_OF_BOUNDS (not NO_DATA_IN_SELECTION)."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value"
            f"&lon={LON_START - 1}&lat={LAT_START}&time=2026-01-02"
            "&interp_spatial_method=linear"
        )

        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "LOCATION_OUT_OF_BOUNDS"

    def test_probe_outside_grid_and_time(self, client: TestClient):
        """Outside the grid and every time out of bounds:
        TIME_AND_LOCATION_OUT_OF_BOUNDS, with both payloads."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value"
            f"&lon={LON_START - 1}&lat={LAT_START}&time=2030-01-01"
        )

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert detail["error_code"] == "TIME_AND_LOCATION_OUT_OF_BOUNDS"
        payload = detail["payload"]
        assert payload["lon"] == pytest.approx(LON_START - 1)
        assert payload["time"].startswith("2030-01-01")
        assert payload["min_time"].startswith("2026-01-01")
        assert payload["max_time"].startswith("2026-01-05")
        assert "grid_bounds" in payload

    def test_probe_outside_grid_some_times_in_bounds(self, client: TestClient):
        """Outside the grid with only some times out of bounds: the location
        is what empties every sample, so LOCATION_OUT_OF_BOUNDS."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value"
            f"&lon={LON_START - 1}&lat={LAT_START}"
            "&times=2026-01-02&times=2030-01-01"
        )

        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "LOCATION_OUT_OF_BOUNDS"

    def test_probe_inside_grid_time_out_of_bounds(self, client: TestClient):
        """Inside the grid with every time out of bounds: TIME_OUT_OF_BOUNDS."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value"
            f"&lon={LON_START}&lat={LAT_START}&time=2030-01-01"
        )

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert detail["error_code"] == "TIME_OUT_OF_BOUNDS"
        assert detail["payload"]["max_time"].startswith("2026-01-05")

    def test_probe_inside_grid_some_times_out_of_bounds(self, client: TestClient):
        """Inside the grid with some times out of bounds: the request
        succeeds, those times get null values and a TIME_OUT_OF_BOUNDS
        entry in "errors"."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value"
            f"&lon={LON_START}&lat={LAT_START}"
            "&times=2026-01-02&times=2030-01-01"
        )

        assert response.status_code == 200
        data = response.json()
        values = data["values"]["Value"]
        assert values[0] is not None
        assert values[1] is None
        assert "TIME_OUT_OF_BOUNDS" in str(data.get("errors"))

    def test_probes_mixed_inside_outside(self, client: TestClient):
        """In a batch, only the probes outside the grid get a null value and
        a LOCATION_OUT_OF_BOUNDS error."""
        payload = {
            "points": [
                {"lon": LON_START, "lat": LAT_START},
                {"lon": LON_START - 1, "lat": LAT_START},
            ]
        }
        response = client.post(
            f"/datasets/{DATASET_NAME}/probes?variables=Value&time=2026-01-02",
            json=payload,
        )

        assert response.status_code == 200
        data = response.json()
        inside_value, outside_value = data["values"]["Value"][0]
        assert inside_value is not None
        assert outside_value is None
        assert "LOCATION_OUT_OF_BOUNDS" in str(data.get("errors"))

    def test_probe_time_interpolation(self, client: TestClient):
        """Probe with time interpolation returns midpoint value."""
        lon = LON_START
        lat = LAT_START
        # Get value at t=day2 and t=day3
        r1 = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&lon={lon}&lat={lat}&time=2026-01-02"
        )
        r2 = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&lon={lon}&lat={lat}&time=2026-01-03"
        )
        r_interp = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&lon={lon}&lat={lat}"
            "&time=2026-01-02T12:00:00&interp_time=true&interp_vars_method=linear"
        )

        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r_interp.status_code == 200

        v1 = r1.json()["values"]["Value"]
        v2 = r2.json()["values"]["Value"]
        v_interp = r_interp.json()["values"]["Value"]

        v1 = v1[0] if isinstance(v1, list) else v1
        v2 = v2[0] if isinstance(v2, list) else v2
        v_interp = v_interp[0] if isinstance(v_interp, list) else v_interp

        assert v_interp == pytest.approx((v1 + v2) / 2)

    def test_probe_time_interpolation_without_method(self, client: TestClient):
        """`interp_time=true` alone interpolates linearly (same result as with
        `interp_vars_method=linear`) and reports the requested time."""
        base = (
            f"/datasets/{DATASET_NAME}/probe?variables=Value"
            f"&lon={LON_START}&lat={LAT_START}&time=2026-01-02T12:00:00"
        )
        r_default = client.get(base + "&interp_time=true")
        r_linear = client.get(base + "&interp_time=true&interp_vars_method=linear")
        r1 = client.get(base.replace("2026-01-02T12:00:00", "2026-01-02"))
        r2 = client.get(base.replace("2026-01-02T12:00:00", "2026-01-03"))

        assert r_default.status_code == 200
        v_default = r_default.json()["values"]["Value"][0]
        assert v_default == r_linear.json()["values"]["Value"][0]
        v1 = r1.json()["values"]["Value"][0]
        v2 = r2.json()["values"]["Value"][0]
        assert v_default == pytest.approx((v1 + v2) / 2)
        assert r_default.json()["times"][0].startswith("2026-01-02T12:00")

    def test_probe_time_interpolation_explicit_nearest(self, client: TestClient):
        """An explicit `interp_vars_method=nearest` wins over `interp_time`:
        the closest time step is used, and reported."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value"
            f"&lon={LON_START}&lat={LAT_START}&time=2026-01-02T11:00:00"
            "&interp_time=true&interp_vars_method=nearest"
        )
        exact = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value"
            f"&lon={LON_START}&lat={LAT_START}&time=2026-01-02"
        )

        assert response.status_code == 200
        assert response.json()["values"] == exact.json()["values"]
        assert response.json()["times"][0].startswith("2026-01-02T00:00")

    def test_probe_interp_spatial(self, client: TestClient):
        """`interp_spatial=true` interpolates like `interp_spatial_method=linear`;
        without it (or with `false`), the nearest node is used."""
        base = (
            f"/datasets/{DATASET_NAME}/probe?variables=Value&time=2026-01-02"
            f"&lon={LON_START + LON_STEP / 2}&lat={LAT_START}"
        )
        r_flag = client.get(base + "&interp_spatial=true")
        r_linear = client.get(base + "&interp_spatial_method=linear")
        r_default = client.get(base)
        r_false = client.get(base + "&interp_spatial=false")

        assert r_flag.status_code == 200
        assert r_flag.json()["values"] == r_linear.json()["values"]
        assert r_false.json()["values"] == r_default.json()["values"]
        assert r_flag.json()["values"] != r_default.json()["values"]

    def test_probe_barycentric_is_rejected(self, client: TestClient):
        """Barycentric interpolation (in the triangles of the grid) is only
        available for structured irregular grids."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&time=2026-01-02"
            f"&lon={LON_START + LON_STEP / 3}&lat={LAT_START + LAT_STEP / 4}"
            "&interp_spatial_method=barycentric"
        )

        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "BAD_SELECTION"

    def test_probe_time_range(self, client: TestClient):
        """Probe with a time range returns a time series over the requested interval."""
        lon = LON_START
        lat = LAT_START
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&lon={lon}&lat={lat}&time=2026-01-02/2026-01-04"
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert len(data["times"]) == 3
        assert "values" in data
        assert len(data["values"]["Value"]) == 3
        assert data["values"]["Value"][0] == 150
        assert data["values"]["Value"][2] == 450

    def test_probe_time_ranges_overlap(self, client: TestClient):
        """Probe with overlapping time ranges returns unique timesteps."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe"
            "?variable=Value&times=2026-01-01/2026-01-03"
            f"&times=2026-01-02/2026-01-04&lon={LON_START}&lat={LAT_START}"
        )
        assert response.status_code == 200
        data = response.json()
        # Should return from 01 to 04
        assert len(data["values"]["Value"]) == 4

    def test_probe_multiple_times(self, client: TestClient):
        """Probe with multiple times returns a time series over the requested timesteps."""
        lon = LON_START
        lat = LAT_START
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&lon={lon}&lat={lat}&times=2026-01-01/2026-01-03&times=2026-01-05"
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert len(data["times"]) == 4
        assert "values" in data
        assert len(data["values"]["Value"]) == 4
        assert data["values"]["Value"] == [0, 150, 300, 600]

    def test_probe_multiple_times_interpolation(self, client: TestClient):
        """Probe with multiple times and interpolation returns interpolated values."""
        lon = LON_START
        lat = LAT_START
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?variables=Value&lon={lon}&lat={lat}"
            "&times=2026-01-01T09:30:00&times=2026-01-04T13:45:00"
            "&interp_time=true&interp_vars_method=linear"
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert len(data["times"]) == 2
        assert "values" in data
        assert len(data["values"]["Value"]) == 2

    def test_probes_multiple_points(self, client: TestClient):
        """Probe multiple points returns a list of probe results."""
        payload = {
            "points": [
                {"lon": LON_START, "lat": LAT_START},
                {"lon": LON_START + LON_STEP, "lat": LAT_START + LAT_STEP},
            ]
        }
        response = client.post(
            f"/datasets/{DATASET_NAME}/probes?variables=Value", json=payload
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert "variables" in data
        assert "Value" in data["variables"]
        values = data["values"]["Value"]
        assert isinstance(values, list)
        assert len(values) == TIMES  # 5 time steps in the dataset
        assert all(
            isinstance(v, list) and len(v) == 2 for v in values
        )  # 2 points

    def test_probes_multiple_points_time_range(self, client: TestClient):
        """Batch probe with a time range returns a matrix of values for each timestep and point."""
        payload = {
            "points": [
                {"lon": LON_START, "lat": LAT_START},
                {"lon": LON_START + LON_STEP, "lat": LAT_START + LAT_STEP},
            ]
        }
        response = client.post(
            f"/datasets/{DATASET_NAME}/probes?variables=Value&time=2026-01-02/2026-01-04",
            json=payload,
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert len(data["times"]) == 3
        assert "values" in data
        assert len(data["values"]["Value"]) == 3
        assert len(data["values"]["Value"][0]) == 2
        assert data["values"]["Value"][0][0] == 150
        assert data["values"]["Value"][2][1] == 466

    def test_probes_multiple_points_single_time_url(self, client: TestClient):
        """Probe multiple points with a single time specified in the URL returns a list of values for that time."""
        payload = {
            "points": [
                {"lon": LON_START, "lat": LAT_START},
                {"lon": LON_START + LON_STEP, "lat": LAT_START + LAT_STEP},
            ]
        }
        response = client.post(
            f"/datasets/{DATASET_NAME}/probes?variables=Value&time=2026-01-03",
            json=payload,
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert len(data["times"]) == 1
        assert "values" in data
        assert len(data["values"]["Value"]) == 1
        assert len(data["values"]["Value"][0]) == 2
        assert data["values"]["Value"][0][0] == 300

    def test_probes_multiple_points_geojson(self, client: TestClient):
        """Probe multiple points with GeoJSON FeatureCollection body."""
        payload = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [LON_START, LAT_START]},
                },
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [LON_START + LON_STEP, LAT_START + LAT_STEP]},
                },
            ],
        }
        response = client.post(
            f"/datasets/{DATASET_NAME}/probes?variables=Value", json=payload
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert "variables" in data
        assert "Value" in data["variables"]
        values = data["values"]["Value"]
        assert isinstance(values, list)
        assert len(values) == TIMES
        assert all(
            isinstance(v, list) and len(v) == 2 for v in values
        )

    def test_probes_multiple_points_multiple_times_geojson(self, client: TestClient):
        """Probe multiple points with multiple times in GeoJSON format."""
        payload = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [LON_START, LAT_START]},
                },
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [LON_START + LON_STEP, LAT_START + LAT_STEP]},
                },
            ],
            "times": ["2026-01-01/2026-01-02", "2026-01-04"],
        }
        response = client.post(
            f"/datasets/{DATASET_NAME}/probes?variables=Value", json=payload
        )

        assert response.status_code == 200
        data = response.json()
        assert "times" in data
        assert len(data["times"]) == 3
        assert "values" in data
        assert len(data["values"]["Value"]) == 3
        assert len(data["values"]["Value"][0]) == 2

    def test_probes_multiple_points_multiple_times_per_point(self, client: TestClient):
            """Probe multiple points with multiple times per point."""
            payload = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [LON_START, LAT_START]},
                        "properties": {"times": ["2026-01-01", "2026-01-02"]},
                    },
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [LON_START + LON_STEP, LAT_START + LAT_STEP]},
                        "properties": {"times": ["2026-01-04"]},
                    },
                ],
            }
            response = client.post(
                f"/datasets/{DATASET_NAME}/probes?variables=Value&format=geojson", json=payload
            )
    
            assert response.status_code == 200
            data = response.json()
            assert "features" in data
            assert len(data["features"]) == 2
            assert "properties" in data["features"][0]
            assert "times" in data["features"][0]["properties"]
            assert "Value" in data["features"][0]["properties"]
            assert len(data["features"][0]["properties"]["Value"]) == 2

    # ------------------------------------------------------------------
    # Select
    # ------------------------------------------------------------------

    def test_select(self, client: TestClient):
        """Free selection endpoint returns data array for given dimensions."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/select?variable=Value&time=2026-01-01"
        )

        assert response.status_code == 200
        data = response.json()
        assert "data" in data
        assert isinstance(data["data"], list)

    def test_select_unknown_variable(self, client: TestClient):
        """Selecting an unknown variable returns 400."""
        response = client.get(
            f"/datasets/{DATASET_NAME}/select?variable=NonExistentVar&time=2026-01-01"
        )

        assert response.status_code == 400

    # ------------------------------------------------------------------
    # Dataset metadata
    # ------------------------------------------------------------------

    def test_dataset_metadata(self, client: TestClient):
        """Dataset metadata endpoint returns expected structure."""
        response = client.get(f"/datasets/{DATASET_NAME}/metadata")

        assert response.status_code == 200
        data = response.json()
        assert data["id"] == DATASET_NAME
        assert "variables" in data
        assert "coordinates" in data
        assert "Value" in data["variables"]
        assert data["bounding_box"] is not None
        assert data["time_bounds"] is not None

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_extract_level_interpolation(self):
        """Level interpolation is not applicable to regular 2D grids."""
        pytest.skip("Level interpolation not applicable to regular 2D grids")


@pytest.mark.RegularGrid
class TestRegularGridComplex:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    # ------------------------------------------------------------------
    # Setup: generate + convert dataset
    # ------------------------------------------------------------------

    def test_generate_dataset(self):
        """Generate a complex regular-grid dataset with heterogeneous variables."""
        description = {
            "Value1": {
                "type": "float",
                "method": "linear",
                "bounds": {"min": 0, "max": 100},
                "dimensions": [
                    {
                        "name": "time",
                        "type": "date",
                        "size": TIMES,
                        "start": "2026-01-01",
                        "freq": "D",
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
            "Value2": {
                "type": "float",
                "method": "linear",
                "bounds": {"min": 200, "max": 300},
                "dimensions": [
                    {
                        "name": "time",
                        "type": "date",
                        "size": TIMES,
                        "start": "2026-01-01",
                        "freq": "D",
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
            "Value3": {
                "type": "float",
                "method": "linear",
                "bounds": {"min": 500, "max": 600},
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
                        "method": "linear",
                        "size": LEVELS,
                        "start": 0,
                        "step": 1,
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
        }
        dataset = utils.DatasetGenerator(description=description).generate()
        dataset.save(DATASET_NAME_COMPLEX, to_netcdf=True)

        assert os.path.exists(os.path.join(TMP_FOLDER, f"{DATASET_NAME_COMPLEX}.nc"))

    def test_convert_dataset(self, convert):
        """Convert the complex NetCDF to Zarr format."""
        output_path = os.path.join(TMP_FOLDER, f"{DATASET_NAME_COMPLEX}.zarr")
        convert(
            input_path=os.path.join(TMP_FOLDER, f"{DATASET_NAME_COMPLEX}.nc"),
            output_path=output_path,
            config={
                "variables": {"lon": "lon", "lat": "lat", "time": "time"},
                "pipelines": {
                    "preprocess": ["load_from_netcdf", "unify_chunks", "save"]
                },
                "version": 2,
            },
        )

        assert os.path.exists(output_path)

    # ------------------------------------------------------------------
    # Probe
    # ------------------------------------------------------------------

    def test_probe_multi_variable_with_extra_dim(self, client: TestClient):
        """
        Probe multiple variables where one has an extra dimension.
        Verify that specifying the extra dimension doesn't impact other variables.
        """
        lon = LON_START
        lat = LAT_START
        level = 1
        time = "2026-01-01"

        response = client.get(
            f"/datasets/{DATASET_NAME_COMPLEX}/probe"
            f"?variables=Value1&variables=Value2&variables=Value3&lon={lon}&lat={lat}&time={time}&height={level}"
        )

        assert response.status_code == 200
        data = response.json()
        assert "variables" in data

        assert "Value1" in data["variables"]
        assert "Value2" in data["variables"]
        assert "Value3" in data["variables"]

        value1 = data["values"]["Value1"]
        value2 = data["values"]["Value2"]
        value3 = data["values"]["Value3"]
        assert (
            isinstance(value1, list)
            and len(data["values"]["Value1"]) == 1
            or isinstance(value1, (int, float))
        )
        assert (
            isinstance(value2, list)
            and len(data["values"]["Value2"]) == 1
            or isinstance(value2, (int, float))
        )
        assert (
            isinstance(value3, list)
            and len(data["values"]["Value3"]) == 1
            or isinstance(value3, (int, float))
        )
