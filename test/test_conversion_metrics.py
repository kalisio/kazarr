"""Duration and peak memory of the conversion, stored in the dataset history."""

import sys
from pathlib import Path

import numpy as np
import xarray as xr
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "conversion_tool"))

from kazarr.pipelines import pipeline
from kazarr.utils import CONVERSION_START_TIME_KEY, get_conversion_metrics


def test_save_stores_conversion_metrics(tmp_path):
    dataset = xr.Dataset(
        {"temperature": (("latitude", "longitude"), np.zeros((10, 20), "float32"))},
        coords={"latitude": np.arange(10.0), "longitude": np.arange(20.0)},
    )
    save_path = str(tmp_path / "out.zarr")
    config = {
        "variables": {"lon": "longitude", "lat": "latitude"},
        "save_path": save_path,
        "chunk_size": "16MiB",
        "pipelines": {"preprocess": ["save"]},
    }

    pipeline(config, "preprocess", dataset)

    history = zarr.open_group(save_path, mode="r").attrs["kazarr"]["history"]
    entry = history[-1]
    assert entry["type"] == "CREATE"
    assert "end_date" in entry
    assert entry["chunk_size_mib"] == 16
    assert entry["duration_s"] >= entry["save_duration_s"] >= 0
    if sys.platform != "win32":
        assert entry["peak_memory_mib"] > 0
    # The start time is internal, it is not saved with the other config keys
    assert CONVERSION_START_TIME_KEY not in zarr.open_group(save_path, mode="r").attrs["kazarr"]


def test_duration_runs_from_the_pipeline_start(monkeypatch):
    monkeypatch.setattr("kazarr.utils.time.time", lambda: 130.0)
    metrics = get_conversion_metrics({CONVERSION_START_TIME_KEY: 100.0}, 120.0)
    assert metrics["duration_s"] == 30.0
    assert metrics["save_duration_s"] == 10.0
    # Without a pipeline start, the duration is the one of the save
    assert get_conversion_metrics({}, 120.0)["duration_s"] == 10.0
