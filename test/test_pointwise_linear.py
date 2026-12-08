"""Pointwise linear interpolation of sel() (e.g. multiple probes over time series).

The vectorized path (_sel_pointwise_linear) must give the same values as the
generic path (selection of the nearest values, then xarray interp()).
"""

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import src.utils.data as data_utils
from src.processing.contexts import TimeRange, _parse_and_strip_tz
from src.utils.data import sel

STEPS, NY, NX = 8, 9, 11


@pytest.fixture
def dataset():
    """Structure of the GRIB datasets: decreasing latitudes, and times given
    by a coordinate ('datetimes') of the 'step' dimension."""
    rng = np.random.default_rng(0)
    values = rng.standard_normal((STEPS, NY, NX)).astype("float32")
    values[2, 3, 4] = np.nan
    return xr.Dataset(
        {"v": (("step", "latitude", "longitude"), da.from_array(values, chunks=(3, NY, NX)))},
        coords={
            "step": np.arange(STEPS),
            "latitude": np.linspace(50, 40, NY),
            "longitude": np.linspace(0, 10, NX),
            "datetimes": (
                "step",
                pd.date_range("2026-12-01", periods=STEPS, freq="h").values.astype("datetime64[ns]"),
            ),
        },
    )


def samples(dataset, n=300, interpolated_time=False):
    rng = np.random.default_rng(1)
    lat = rng.uniform(39, 51, n)
    lon = rng.uniform(-1, 11, n)
    # Grid nodes, edges and the cell around the NaN value
    lat[:6] = [50, 40, 45, 48.75, 46.0, 46.5]
    lon[:6] = [0, 10, 5, 3.0, 4.0, 4.5]
    times = dataset["datetimes"].values
    if interpolated_time:
        hours = rng.uniform(0, STEPS - 1, n)
        t = times[0] + (hours * 3600e9).astype("timedelta64[ns]")
    else:
        t = times[rng.integers(0, STEPS, n)]

    def point(a):
        return xr.DataArray(a, dims=["point"])

    return {"latitude": point(lat), "longitude": point(lon), "datetimes": point(t)}


def generic_sel(monkeypatch, *args, **kwargs):
    with monkeypatch.context() as m:
        m.setattr(data_utils, "_sel_pointwise_linear", lambda *a, **k: None)
        return sel(*args, **kwargs)


@pytest.mark.parametrize(
    "interp_vars, interp_method, interp_methods, interpolated_time",
    [
        # Spatial interpolation of probes, nearest time steps
        (["longitude", "latitude"], "nearest", {"longitude": "linear", "latitude": "linear"}, False),
        # Spatial and time interpolation
        (["longitude", "latitude", "datetimes"], "linear",
         {"longitude": "linear", "latitude": "linear"}, True),
        # Time interpolation only
        (["datetimes"], "linear", {}, True),
    ],
)
def test_same_values_as_generic_path(
    monkeypatch, dataset, interp_vars, interp_method, interp_methods, interpolated_time
):
    fixed_coords = samples(dataset, interpolated_time=interpolated_time)
    args = (dataset, "v", fixed_coords, {})
    kwargs = {
        "interp_vars": interp_vars,
        "interp_method": interp_method,
        "interp_methods": interp_methods,
    }

    assert data_utils._sel_pointwise_linear(
        dataset, "v", fixed_coords, {}, interp_vars, interp_method, interp_methods, {}
    ) is not None, "the vectorized path should apply"

    fast = sel(*args, **kwargs)
    generic = generic_sel(monkeypatch, *args, **kwargs)

    assert fast.dims == generic.dims == ("point",)
    assert fast.dtype == generic.dtype
    np.testing.assert_array_equal(np.isnan(fast.values), np.isnan(generic.values))
    np.testing.assert_allclose(fast.values, generic.values, rtol=0, atol=1e-6, equal_nan=True)
    # Outside the grid and next to the NaN value: NaN
    assert np.isnan(fast.values).any()


def test_not_used_for_nearest_or_other_methods(dataset):
    fixed_coords = samples(dataset)
    assert data_utils._sel_pointwise_linear(
        dataset, "v", fixed_coords, {}, [], "nearest", {}, {}
    ) is None
    assert data_utils._sel_pointwise_linear(
        dataset, "v", fixed_coords, {}, ["longitude", "latitude"], "nearest",
        {"longitude": "cubic", "latitude": "cubic"}, {},
    ) is None


def test_time_parsing_is_cached():
    TimeRange.from_string("2026-12-01T12:00:00Z")
    hits = _parse_and_strip_tz.cache_info().hits
    assert TimeRange.from_string("2026-12-01T12:00:00Z").start == "2026-12-01T12:00:00"
    assert _parse_and_strip_tz.cache_info().hits > hits
