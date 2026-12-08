"""Splitting of GRIB variables mixing overlapping time ranges (e.g. ptype over 1h and 3h)."""

import sys
from pathlib import Path

import numpy as np
import pytest

eccodes = pytest.importorskip("eccodes")
pytest.importorskip("cfgrib")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "conversion_tool"))

from kazarr.grib import grib_time_range_suffix, open_grib_file
from kazarr.grib_inspect import inspect_grib
from kazarr.utils import merge_grib

AVG, ACCUM = 0, 1  # typeOfStatisticalProcessing
HOUR = 1  # indicatorOfUnitForTimeRange


def write_message(f, category, number, start, length, statistical_processing, value):
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(gid, "discipline", 0)
        eccodes.codes_set(gid, "productDefinitionTemplateNumber", 8)
        eccodes.codes_set(gid, "typeOfStatisticalProcessing", statistical_processing)
        eccodes.codes_set(gid, "indicatorOfUnitOfTimeRange", HOUR)
        eccodes.codes_set(gid, "forecastTime", start)
        eccodes.codes_set(gid, "indicatorOfUnitForTimeRange", HOUR)
        eccodes.codes_set(gid, "lengthOfTimeRange", length)
        eccodes.codes_set(gid, "parameterCategory", category)
        eccodes.codes_set(gid, "parameterNumber", number)
        eccodes.codes_set_values(
            gid, np.full(eccodes.codes_get(gid, "numberOfValues"), float(value))
        )
        eccodes.codes_write(gid, f)
    finally:
        eccodes.codes_release(gid)


def write_grib(path):
    """ptype averaged over 1h (0-1 ... 5-6) and over 3h (0-3, 3-6), and t
    accumulated since the start of the forecast (0-1 ... 0-6)."""
    with open(path, "wb") as f:
        for end in range(1, 7):
            write_message(f, 1, 19, end - 1, 1, AVG, 10 + end)  # ptype 1h
            if end % 3 == 0:
                write_message(f, 1, 19, end - 3, 3, AVG, 30 + end)  # ptype 3h
            write_message(f, 0, 0, 0, end, ACCUM, end)  # t since start
    return str(path)


def values_by_step(data_var):
    steps = data_var["step"].values.astype("timedelta64[h]").astype(int)
    values = data_var.isel(latitude=0, longitude=0).values
    return {
        int(step): float(value)
        for step, value in zip(steps, values, strict=True)
        if not np.isnan(value)
    }


def test_splits_overlapping_time_ranges(tmp_path):
    path = write_grib(tmp_path / "test.grib2")

    ds = open_grib_file(path)

    assert "ptype" not in ds.data_vars
    assert values_by_step(ds["ptype_1h"]) == {s: 10.0 + s for s in range(1, 7)}
    assert values_by_step(ds["ptype_3h"]) == {3: 33.0, 6: 36.0}
    assert ds["ptype_3h"].attrs["GRIB_lengthOfTimeRange"] == 3
    assert ds["ptype_3h"].attrs["GRIB_indicatorOfUnitForTimeRange"] == HOUR


def test_keeps_accumulations_since_start(tmp_path):
    path = write_grib(tmp_path / "test.grib2")

    ds = open_grib_file(path)

    # 0-1, 0-2... have different lengths but never end at the same step
    assert values_by_step(ds["t"]) == {s: float(s) for s in range(1, 7)}
    assert "GRIB_lengthOfTimeRange" not in ds["t"].attrs


def test_does_not_split_a_single_time_range(tmp_path):
    path = write_grib(tmp_path / "test.grib2")

    ds = open_grib_file(
        path,
        {"filter_by_keys": {"shortName": "ptype", "lengthOfTimeRange": 3}},
    )

    assert list(ds.data_vars) == ["ptype"]
    assert values_by_step(ds["ptype"]) == {3: 33.0, 6: 36.0}
    assert ds["ptype"].attrs["GRIB_lengthOfTimeRange"] == 3


def test_inspect_counts_messages_per_time_range(tmp_path):
    path = write_grib(tmp_path / "test.grib2")

    rows = {r["variable"]: r for r in inspect_grib(path)}

    assert rows["ptype_1h"]["timeRange"] == "1h"
    assert rows["ptype_1h"]["messages"] == 6
    assert rows["ptype_3h"]["timeRange"] == "3h"
    assert rows["ptype_3h"]["messages"] == 2
    assert rows["t"]["timeRange"] is None
    assert rows["t"]["messages"] == 6


@pytest.mark.parametrize(
    ("length", "unit", "suffix"),
    [(1, 1, "1h"), (15, 0, "15min"), (2, 10, "6h"), (1, 2, "1d"), (4, 99, "4unit99")],
)
def test_time_range_suffix(length, unit, suffix):
    assert grib_time_range_suffix(length, unit) == suffix


def test_merge_grib_skips_concatenated_files(tmp_path):
    (tmp_path / "000H024HSP3.grib2").write_bytes(b"a")
    (tmp_path / "025H048HSP3.grib2").write_bytes(b"b")
    (tmp_path / "concatenated_SP3_0.grib2").write_bytes(b"old")

    merge_grib(str(tmp_path), "concatenated_SP3_1.grib2", {}, "*SP3*.grib2")

    assert (tmp_path / "concatenated_SP3_1.grib2").read_bytes() == b"ab"
