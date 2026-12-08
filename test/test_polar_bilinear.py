"""
test_polar_bilinear.py — Polar grid detection (conversion tool) and bilinear
interpolation in polar coordinates (`interp_spatial_method=polar_bilinear`).

The test dataset uses the nodes of the radial_grid.nc sample (145 beams every
2.5 degrees, the last one duplicating the first one, and 25 gates: every 500 m
from 500 m to 5 km, then every 1 km up to 20 km) with a field which is linear
in range and azimuth:

    F = 0.01 * range + 0.1 * beam_index = 0.01 * r + 0.1 * (az / 2.5)

so that the bilinear interpolation in polar coordinates is exact inside the
grid (but across the seam, where the beam index goes back from 144 to 0).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from fastapi.testclient import TestClient
from pyproj import Geod

import utils
from src.processing.polar import polar_bilinear_stencil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "conversion_tool"))

from kazarr.polar import detect_polar_grid

DATASET_NAME = "polar_grid"
NOT_POLAR_DATASET_NAME = "polar_grid_rectilinear"
TMP_FOLDER = os.environ.get("TEST_TMP_FOLDER", "test/tests_tmp")
SAMPLES = Path(__file__).resolve().parent / "samples"
GEOD = Geod(ellps="WGS84")
TIMES = ["2026-01-01", "2026-01-02"]
# Node set to NaN at the second time step
NAN_NODE = (20, 10)  # (beam, gate)
TIME_OFFSET = 100.0
PROBE_QUERY = "variables=F&interp_spatial_method=polar_bilinear"
# Ranges (m) of the gates of radial_grid.nc
RANGES = np.concatenate([np.arange(1, 11) * 500.0, np.arange(6, 21) * 1000.0])


def expected_value(az, r):
    return 0.01 * r + 0.1 * (az / 2.5)


def node_value(beam, gate):
    return 0.01 * RANGES[gate] + 0.1 * beam


def write_sample(sample, name, with_nan=False):
    src = xr.open_dataset(SAMPLES / sample)
    dims = src["CoordX0"].dims  # (DimK0, DimJ0, DimI0)
    shape = src["CoordX0"].shape
    beam, gate = np.meshgrid(np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    if sample == "radial_grid.nc":
        field = node_value(beam, gate)[np.newaxis]
    else:
        field = (gate + 0.1 * beam)[np.newaxis].astype(float)
    values = np.stack([field, field + TIME_OFFSET])
    if with_nan:
        values[1, 0, NAN_NODE[0], NAN_NODE[1]] = np.nan
    ds = xr.Dataset(
        {
            "F": (("time", *dims), values),
            "lon": (dims, src["CoordX0"].values),
            "lat": (dims, src["CoordY0"].values),
        },
        coords={"time": np.array(TIMES, dtype="datetime64[ns]")},
    )
    ds.to_netcdf(os.path.join(TMP_FOLDER, f"{name}.nc"))


def convert_sample(convert, name):
    output_path = os.path.join(TMP_FOLDER, f"{name}.zarr")
    convert(
        input_path=os.path.join(TMP_FOLDER, f"{name}.nc"),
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


def polar_metadata(name=DATASET_NAME):
    ds = xr.open_zarr(os.path.join(TMP_FOLDER, f"{name}.zarr"))
    return ds.attrs["kazarr"]


def lonlat(center, az, r):
    lon, lat, _ = GEOD.fwd(center["lon"], center["lat"], az, r)
    return float(lon), float(lat)


@pytest.fixture(scope="module")
def center():
    return polar_metadata()["polar_grid"]["center"]


@pytest.mark.RadialGrid
class TestPolarBilinear:
    @pytest.fixture(scope="class", autouse=True)
    def cleanup(self):
        yield
        utils.cleanup_test_files()

    def probe(self, client, points, time=TIMES[0], extra=""):
        response = client.post(
            f"/datasets/{DATASET_NAME}/probes?{PROBE_QUERY}&time={time}{extra}",
            json={"points": [{"lon": lon, "lat": lat} for lon, lat in points]},
        )
        return response

    # ------------------------------------------------------------------
    # Setup and detection
    # ------------------------------------------------------------------

    def test_convert_datasets(self, convert):
        write_sample("radial_grid.nc", DATASET_NAME, with_nan=True)
        write_sample("rectilinear_grid.nc", NOT_POLAR_DATASET_NAME)
        assert os.path.exists(convert_sample(convert, DATASET_NAME))
        assert os.path.exists(convert_sample(convert, NOT_POLAR_DATASET_NAME))

    def test_polar_grid_detected(self):
        """With the default "auto" mesh type, the polar grid is detected."""
        metadata = polar_metadata()
        assert metadata["mesh_type"] == "radial"
        polar = metadata["polar_grid"]
        assert polar["center"]["lon"] == pytest.approx(5.2711, abs=1e-6)
        assert polar["center"]["lat"] == pytest.approx(45.797, abs=1e-6)
        assert polar["azimuth_dim"] == "DimJ0"
        assert polar["range_dim"] == "DimI0"
        assert polar["leading_dims"] == {"DimK0": 1}
        assert polar["closure"] == "duplicated"
        assert polar["azimuth_direction"] == 1
        assert len(polar["azimuths"]) == 145
        assert np.diff(np.unwrap(np.radians(polar["azimuths"]))) == pytest.approx(
            np.radians(2.5), abs=1e-5
        )
        assert np.asarray(polar["ranges"]) == pytest.approx(RANGES, abs=0.1)

    def test_rectilinear_grid_not_detected(self):
        metadata = polar_metadata(NOT_POLAR_DATASET_NAME)
        assert "polar_grid" not in metadata
        assert metadata["mesh_type"] == "auto"

    # ------------------------------------------------------------------
    # Probe
    # ------------------------------------------------------------------

    def test_probe_at_node(self, client: TestClient, center):
        lon, lat = lonlat(center, 2.5 * 7, RANGES[12])
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?{PROBE_QUERY}&time={TIMES[0]}&lon={lon}&lat={lat}"
        )
        assert response.status_code == 200
        assert response.json()["values"]["F"][0] == pytest.approx(node_value(7, 12), abs=1e-3)

    def test_probes_exact_on_linear_field(self, client: TestClient, center):
        rng = np.random.default_rng(42)
        azimuths = rng.uniform(0, 357.5, 50)
        ranges = rng.uniform(500, 20000, 50)
        points = [lonlat(center, az, r) for az, r in zip(azimuths, ranges)]

        response = self.probe(client, points)

        assert response.status_code == 200
        values = response.json()["values"]["F"][0]
        expected = [expected_value(az, r) for az, r in zip(azimuths, ranges)]
        assert values == pytest.approx(expected, abs=1e-3)

    def test_probe_across_seam(self, client: TestClient, center):
        """Between the last distinct beam (357.5 deg, index 143) and the first
        one (0 deg, index 0)."""
        response = self.probe(client, [lonlat(center, 358.75, 5250)])

        assert response.status_code == 200
        value = response.json()["values"]["F"][0][0]
        # Half way between beams 143 and 0
        assert value == pytest.approx(0.01 * 5250 + 0.1 * (143 + 0) / 2, abs=1e-3)

    def test_probe_closer_than_first_gate(self, client: TestClient, center):
        """Inside the first gate: interpolated between the beams at the first gate."""
        response = self.probe(client, [lonlat(center, 3.75, 200)])

        assert response.status_code == 200
        assert response.json()["values"]["F"][0][0] == pytest.approx(0.01 * RANGES[0] + 0.15, abs=1e-3)

    def test_probe_beyond_last_gate(self, client: TestClient, center):
        lon, lat = lonlat(center, 45, 20100)
        response = client.get(
            f"/datasets/{DATASET_NAME}/probe?{PROBE_QUERY}&time={TIMES[0]}&lon={lon}&lat={lat}"
        )

        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "LOCATION_OUT_OF_BOUNDS"

    def test_probes_mixed_inside_outside(self, client: TestClient, center):
        response = self.probe(client, [lonlat(center, 45, 1000), lonlat(center, 45, 25000)])

        assert response.status_code == 200
        inside, outside = response.json()["values"]["F"][0]
        assert inside == pytest.approx(expected_value(45, 1000), abs=1e-3)
        assert outside is None

    def test_probe_with_nan_node(self, client: TestClient, center):
        """A NaN node of the polar cell is ignored, the weights of the other
        nodes being renormalized."""
        beam, gate = NAN_NODE
        # Center of the cell between beams 20-21 and gates 10-11 (6-7 km)
        point = lonlat(center, 2.5 * (beam + 0.5), (RANGES[gate] + RANGES[gate + 1]) / 2)

        response = self.probe(client, [point], time=TIMES[1])

        assert response.status_code == 200
        others = [node_value(beam, gate + 1), node_value(beam + 1, gate), node_value(beam + 1, gate + 1)]
        expected = float(np.mean(others)) + TIME_OFFSET
        assert response.json()["values"]["F"][0][0] == pytest.approx(expected, abs=1e-3)

    def test_idw_with_nan_neighbor(self, client: TestClient, center):
        """IDW also ignores NaN neighbors and renormalizes the weights of the
        other ones, instead of counting the NaN neighbor as 0."""
        beam, gate = NAN_NODE
        point = lonlat(center, 2.5 * (beam + 0.5), (RANGES[gate] + RANGES[gate + 1]) / 2)
        others = [node_value(beam, gate + 1), node_value(beam + 1, gate), node_value(beam + 1, gate + 1)]

        response = client.post(
            f"/datasets/{DATASET_NAME}/probes?variables=F&interp_spatial_method=idw"
            f"&interp_spatial_params=k:4&time={TIMES[1]}",
            json={"points": [{"lon": point[0], "lat": point[1]}]},
        )

        assert response.status_code == 200
        value = response.json()["values"]["F"][0][0] - TIME_OFFSET
        # A weighted mean of the 3 valid nodes (counting the NaN node as 0
        # would remove about a quarter of the value)
        assert min(others) - 1e-6 <= value <= max(others) + 1e-6

    # ------------------------------------------------------------------
    # Errors
    # ------------------------------------------------------------------

    def test_not_polar_dataset(self, client: TestClient):
        response = client.get(
            f"/datasets/{NOT_POLAR_DATASET_NAME}/probe?{PROBE_QUERY}&lon=3.0&lat=45.0"
        )

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert detail["error_code"] == "BAD_SELECTION"
        assert "needs polar grid metadata" in detail["message"]

    def test_extract_not_supported(self, client: TestClient):
        response = client.get(
            f"/datasets/{DATASET_NAME}/extract?variable=F&time={TIMES[0]}"
            "&interp_spatial_method=polar_bilinear"
        )

        assert response.status_code == 400
        assert response.json()["detail"]["error_code"] == "BAD_SELECTION"


# ----------------------------------------------------------------------
# Unit tests
# ----------------------------------------------------------------------


def sector_grid(direction=1):
    """Polar grid metadata of a 90 deg sector (beams every 10 deg from 40 deg)."""
    azimuths = 40 + direction * 10.0 * np.arange(10)
    return {
        "center": {"lon": 2.0, "lat": 45.0},
        "azimuth_dim": "y",
        "range_dim": "x",
        "leading_dims": {},
        "azimuths": list(((azimuths + 180) % 360) - 180),
        "ranges": [1000.0, 2000.0, 3000.0],
        "closure": "open",
        "azimuth_direction": direction,
    }


@pytest.mark.parametrize("direction", [1, -1])
def test_stencil_sector(direction):
    grid = sector_grid(direction)
    center = grid["center"]
    # 25% from beam 2 to beam 3, half way between gates 0 and 1
    az = 40 + direction * 22.5
    points = [lonlat(center, az, 1500), lonlat(center, 40 - direction * 5, 1500)]
    stencil = polar_bilinear_stencil(grid, *zip(*points))

    assert stencil.outside.tolist() == [False, True]
    assert stencil.azimuth_indices[0].tolist() == [2, 2, 3, 3]
    assert stencil.range_indices[0].tolist() == [0, 1, 0, 1]
    assert stencil.weights[0] == pytest.approx([0.375, 0.375, 0.125, 0.125], abs=1e-6)


def test_stencil_closed_grid_seam():
    """Full circle without duplicated beam: the last cell joins the last beam
    and the first one."""
    grid = {
        **sector_grid(),
        "azimuths": list(((10.0 * np.arange(36) + 180) % 360) - 180),
        "closure": "closed",
    }
    stencil = polar_bilinear_stencil(grid, *zip(lonlat(grid["center"], 355, 1000)))

    assert not stencil.outside[0]
    assert stencil.azimuth_indices[0].tolist() == [35, 35, 0, 0]
    assert stencil.weights[0] == pytest.approx([0.5, 0, 0.5, 0], abs=1e-6)


def test_detect_polar_grid_sector_and_transposed():
    center = (2.0, 45.0)
    azimuths = 40 + 10.0 * np.arange(10)
    ranges = 1000.0 * np.arange(1, 6)
    az, r = np.meshgrid(azimuths, ranges, indexing="ij")
    lons, lats, _ = GEOD.fwd(np.full(az.size, center[0]), np.full(az.size, center[1]), az.ravel(), r.ravel())
    lons, lats = np.reshape(lons, az.shape), np.reshape(lats, az.shape)

    metadata, reason = detect_polar_grid(lons, lats, ("beam", "gate"))
    assert reason is None
    assert metadata["closure"] == "open"
    assert metadata["center"]["lon"] == pytest.approx(center[0], abs=1e-6)
    assert metadata["center"]["lat"] == pytest.approx(center[1], abs=1e-6)
    assert np.asarray(metadata["ranges"]) == pytest.approx(ranges, abs=1e-3)

    # Range axis first: not detected (the azimuth axis is the second to last one)
    metadata, reason = detect_polar_grid(lons.T, lats.T, ("gate", "beam"))
    assert metadata is None
    assert reason


def test_detect_polar_grid_regular_lonlat_grid():
    lons, lats = np.meshgrid(np.linspace(0, 10, 50), np.linspace(40, 50, 40))
    metadata, _ = detect_polar_grid(lons, lats, ("lat", "lon"))
    assert metadata is None


def sector_dataset():
    azimuths = 40 + 10.0 * np.arange(10)
    ranges = 1000.0 * np.arange(1, 6)
    az, r = np.meshgrid(azimuths, ranges, indexing="ij")
    lons, lats, _ = GEOD.fwd(np.full(az.size, 2.0), np.full(az.size, 45.0), az.ravel(), r.ravel())
    dims = ("beam", "gate")
    return xr.Dataset(
        {
            "F": (dims, np.zeros(az.shape)),
            "lon": (dims, np.reshape(lons, az.shape)),
            "lat": (dims, np.reshape(lats, az.shape)),
        }
    )


@pytest.fixture
def detection_calls(monkeypatch):
    """Count the polar grid detections run by the conversion tool processes."""
    from kazarr import polar

    calls = []

    def counting_detect(*args, **kwargs):
        calls.append(1)
        return detect_polar_grid(*args, **kwargs)

    monkeypatch.setattr(polar, "detect_polar_grid", counting_detect)
    return calls


def test_polar_grid_detection_reused_on_same_coordinates(detection_calls):
    from kazarr import polar, processes

    dataset = sector_dataset()
    config = {"variables": {"lon": "lon", "lat": "lat"}}
    dataset, config = processes.detect_polar_grid_structure(dataset, config)
    assert len(detection_calls) == 1
    assert config["mesh_type"] == "radial"

    # As done by `save`: same coordinates, the detection is reused
    config.pop("polar_grid")
    dataset, config = polar.ensure_polar_grid_structure(dataset, config)
    assert len(detection_calls) == 1
    assert config["polar_grid"]["closure"] == "open"

    # Coordinates changed by a later process: the detection is run again
    dataset["lon"] = dataset["lon"] + 1.0
    dataset, config = polar.ensure_polar_grid_structure(dataset, config)
    assert len(detection_calls) == 2
    assert config["polar_grid"]["center"]["lon"] == pytest.approx(3.0, abs=1e-6)


def test_polar_grid_detection_propagated_out_of_sub_pipeline(detection_calls):
    from kazarr import pipelines, polar

    config = {
        "variables": {"lon": "lon", "lat": "lat"},
        "pipelines": {
            "main": [{"type": "pipeline", "name": "sub"}],
            "sub": ["detect_polar_grid_structure"],
        },
    }
    dataset, config = pipelines.pipeline(config, "main", sector_dataset())
    assert len(detection_calls) == 1

    dataset, config = polar.ensure_polar_grid_structure(dataset, config)
    assert len(detection_calls) == 1
    assert config["mesh_type"] == "radial"
    assert config["polar_grid"]["closure"] == "open"
