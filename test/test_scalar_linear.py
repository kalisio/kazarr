"""Linear interpolation of sel() on scalar targets (e.g. the level of an extract).

Only the grid nodes the interpolation needs must be read (1 on a node, 2
between nodes), with the same result as the generic path (xarray interp() on
the window it selects).
"""

import threading

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import src.utils.data as data_utils
from src.utils.data import sel

LEVELS = np.array([1000, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 200], dtype=float)
STEPS, NY, NX = 6, 9, 11


class Reads:
    """Dataset whose chunks (one per level and per 3 steps) record their reads."""

    def __init__(self, levels=LEVELS):
        self.levels = levels
        self.reads = []
        self._lock = threading.Lock()

    def dataset(self):
        def block(block_info=None):
            location = block_info[None]["array-location"]
            with self._lock:
                self.reads.append((location[0][0], location[1][0]))
            shape = block_info[None]["chunk-shape"]
            rng = np.random.default_rng(location[0][0] * 100 + location[1][0])
            values = rng.standard_normal(shape).astype("float32")
            if location[1][0] == 3:
                values[..., 2, 3] = np.nan
            return values

        values = da.map_blocks(
            block,
            dtype="float32",
            chunks=((3, 3), (1,) * len(self.levels), (NY,), (NX,)),
        )
        return xr.Dataset(
            {"v": (("step", "isobaricInhPa", "latitude", "longitude"), values)},
            coords={
                "step": np.arange(STEPS),
                "isobaricInhPa": self.levels,
                "latitude": np.linspace(50, 40, NY),
                "longitude": np.linspace(0, 10, NX),
                "datetimes": (
                    "step",
                    pd.date_range("2026-12-01", periods=STEPS, freq="h").values.astype(
                        "datetime64[ns]"
                    ),
                ),
            },
        )

    def levels_read(self):
        return sorted({float(self.levels[level]) for _, level in self.reads}, reverse=True)


def select(dataset, level, time=None, generic=False, monkeypatch=None):
    fixed = {"isobaricInhPa": level, "latitude": slice(48, 42), "longitude": slice(1, 6)}
    interp_vars = ["isobaricInhPa"]
    if time is None:
        fixed["step"] = 1
    else:
        fixed["datetimes"] = np.datetime64(time, "ns")
        interp_vars.append("datetimes")
    if generic:
        monkeypatch.setattr(
            data_utils,
            "_narrow_scalar_linear",
            lambda dataset, variable, fixed_coords, interp_vars, *args: (
                dataset,
                fixed_coords,
                interp_vars,
            ),
        )
    out = sel(
        dataset,
        "v",
        fixed,
        {},
        interp_vars=interp_vars,
        interp_methods=dict.fromkeys(interp_vars, "linear"),
    )
    out.load()
    if generic:
        monkeypatch.undo()
    return out


@pytest.mark.parametrize("levels", [LEVELS, LEVELS[::-1]], ids=["decreasing", "increasing"])
@pytest.mark.parametrize(
    "level, expected_levels",
    [
        (850.0, [850.0]),  # On a node: only this level
        (875.0, [900.0, 850.0]),  # Between two nodes: only the two neighbors
        (1000.0, [1000.0]),  # First and last nodes
        (200.0, [200.0]),
        (912.5, [925.0, 900.0]),  # Around the level holding a NaN value
    ],
)
def test_reads_only_needed_levels_and_same_values(levels, level, expected_levels, monkeypatch):
    fast = Reads(levels)
    result = select(fast.dataset(), level)
    assert fast.levels_read() == expected_levels

    generic = Reads(levels)
    expected = select(generic.dataset(), level, generic=True, monkeypatch=monkeypatch)
    assert len(generic.levels_read()) > len(expected_levels)

    xr.testing.assert_identical(result, expected)
    assert result.dtype == np.float32


@pytest.mark.parametrize("level", [1100.0, 100.0])
def test_outside_levels_unchanged(level, monkeypatch):
    result = select(Reads().dataset(), level)
    expected = select(Reads().dataset(), level, generic=True, monkeypatch=monkeypatch)
    xr.testing.assert_identical(result, expected)
    assert np.isnan(result.values).all()


@pytest.mark.parametrize(
    "level, time",
    [
        (850.0, "2026-12-01T02:00"),  # Both on a node
        (850.0, "2026-12-01T02:30"),  # Time between two steps
        (875.0, "2026-12-01T02:00"),  # Level between two levels
        (875.0, "2026-12-01T02:30"),  # Both between nodes
    ],
)
def test_level_and_time(level, time, monkeypatch):
    result = select(Reads().dataset(), level, time)
    expected = select(Reads().dataset(), level, time, generic=True, monkeypatch=monkeypatch)
    xr.testing.assert_identical(result, expected)


def test_not_used_for_other_methods():
    reads = Reads()
    dataset = reads.dataset()
    fixed = {"isobaricInhPa": 875.0, "step": 1, "latitude": slice(48, 42), "longitude": slice(1, 6)}
    sel(
        dataset,
        "v",
        fixed,
        {},
        interp_vars=["isobaricInhPa"],
        interp_methods={"isobaricInhPa": "cubic"},
    ).load()
    # Cubic interpolation needs more than the two neighbors: left to xarray
    assert len(reads.levels_read()) > 2


def test_time_close_to_a_step_is_interpolated(monkeypatch):
    """1 ns after a step is not that step: as float64 nanoseconds both would be
    equal (256 ns precision), so the exact match is made on datetimes."""
    dataset = Reads().dataset().swap_dims({"step": "datetimes"})
    target = np.datetime64("2026-12-01T02:00:00.000000001", "ns")
    narrowed, fixed, interp_vars = data_utils._narrow_scalar_linear(
        dataset, "v", {"datetimes": target}, ["datetimes"], "linear", {}, {}
    )
    assert interp_vars == ["datetimes"]
    assert "datetimes" in fixed
    assert narrowed.sizes["datetimes"] == 2

    time = "2026-12-01T02:00:00.000000001"
    result = select(Reads().dataset(), 850.0, time)
    expected = select(Reads().dataset(), 850.0, time, generic=True, monkeypatch=monkeypatch)
    xr.testing.assert_identical(result, expected)
