"""Coordinates loaded in memory when a dataset is opened (preload_coordinates)."""

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr

from src.utils.file import preload_coordinates


def make_dataset():
    """Dataset as opened by xr.open_zarr: the time coordinate (datetimes) is not
    an index, it depends on the 'step' dimension, as in the GRIB datasets."""
    steps = 4
    times = pd.date_range("2026-12-01", periods=steps, freq="h").values
    dataset = xr.Dataset(
        {"temperature2m": (("step", "latitude", "longitude"), da.zeros((steps, 3, 5), chunks=1))},
        coords={
            "step": np.arange(steps),
            "latitude": np.linspace(40, 42, 3),
            "longitude": np.linspace(0, 4, 5),
            "datetimes": ("step", da.from_array(times, chunks=steps)),
        },
    )
    dataset.attrs["kazarr"] = {
        "variables": {"lon": "longitude", "lat": "latitude", "time": "datetimes"}
    }
    return dataset


def is_lazy(variable):
    return isinstance(variable.variable._data, da.Array)


def test_time_coordinate_is_preloaded():
    dataset = make_dataset()
    assert is_lazy(dataset["datetimes"])

    preloaded = preload_coordinates(dataset)

    assert not is_lazy(preloaded["datetimes"])
    assert "datetimes" in preloaded.coords
    np.testing.assert_array_equal(preloaded["datetimes"].values, dataset["datetimes"].values)
    # Data variables stay lazy
    assert is_lazy(preloaded["temperature2m"])


def test_preload_disabled(monkeypatch):
    monkeypatch.setenv("COORDS_PRELOAD_MAX_SIZE", "0")
    preloaded = preload_coordinates(make_dataset())
    assert is_lazy(preloaded["datetimes"])
