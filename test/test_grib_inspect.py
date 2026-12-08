"""`kazarr inspect`: mapping between GRIB message groups and Xarray variable names."""

import sys
from pathlib import Path

import numpy as np
import pytest

eccodes = pytest.importorskip("eccodes")
pytest.importorskip("cfgrib")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "conversion_tool"))

from kazarr.grib_inspect import (
    NOTE_RENAMED,
    NOTE_UNKNOWN,
    format_inspection,
    inspect_grib,
)

AVG, MAX = 0, 2  # typeOfStatisticalProcessing


def write_message(f, category, number, step, statistical_processing=None):
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(gid, "discipline", 0)
        if statistical_processing is None:
            eccodes.codes_set(gid, "forecastTime", step)
        else:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", 8)
            eccodes.codes_set(
                gid, "typeOfStatisticalProcessing", statistical_processing
            )
            eccodes.codes_set(gid, "forecastTime", 0)
            eccodes.codes_set(gid, "lengthOfTimeRange", step)
        eccodes.codes_set(gid, "parameterCategory", category)
        eccodes.codes_set(gid, "parameterNumber", number)
        eccodes.codes_set_values(
            gid, np.zeros(eccodes.codes_get(gid, "numberOfValues"))
        )
        eccodes.codes_write(gid, f)
    finally:
        eccodes.codes_release(gid)


def write_grib(path, ptype_order=(AVG, MAX)):
    with open(path, "wb") as f:
        for step in (1, 2):
            write_message(f, 0, 0, step)  # t
            for statistical_processing in ptype_order:
                write_message(f, 1, 19, step, statistical_processing)  # ptype
            write_message(f, 3, 250, step)  # Not defined in ecCodes tables
    return str(path)


def rows_by_group(rows):
    return {(r["shortName"], r["stepType"]): r for r in rows}


@pytest.mark.parametrize("ptype_order", [(AVG, MAX), (MAX, AVG)])
def test_maps_message_groups_to_variables(tmp_path, ptype_order):
    path = write_grib(tmp_path / "test.grib2", ptype_order)

    rows = rows_by_group(inspect_grib(path))

    assert set(rows) == {
        ("t", "instant"),
        ("ptype", "avg"),
        ("ptype", "max"),
        ("unknown", "instant"),
    }
    assert rows[("t", "instant")]["variable"] == "t"
    assert rows[("t", "instant")]["messages"] == 2
    assert rows[("t", "instant")]["notes"] == []
    # Whatever the order of the messages, each variant keeps the same name
    assert rows[("ptype", "avg")]["variable"] == "ptype_avg"
    assert rows[("ptype", "max")]["variable"] == "ptype_max"
    assert rows[("ptype", "max")]["notes"] == [NOTE_RENAMED]
    assert rows[("unknown", "instant")]["paramId"] == 0
    assert NOTE_UNKNOWN in rows[("unknown", "instant")]["notes"]


def test_applies_backend_kwargs(tmp_path):
    path = write_grib(tmp_path / "test.grib2")

    rows = inspect_grib(path, backend_kwargs={"filter_by_keys": {"stepType": "max"}})

    loaded = {r["variable"] for r in rows if r["variable"]}
    # Only one ptype is loaded, so it is not renamed
    assert loaded == {"ptype"}
    not_loaded = {(r["shortName"], r["stepType"]) for r in rows if not r["variable"]}
    assert not_loaded == {("t", "instant"), ("ptype", "avg"), ("unknown", "instant")}


def test_format_inspection(tmp_path):
    path = write_grib(tmp_path / "test.grib2")

    lines = format_inspection(inspect_grib(path)).splitlines()

    assert lines[0].split() == [
        "shortName",
        "stepType",
        "typeOfLevel",
        "timeRange",
        "paramId",
        "messages",
        "variable",
        "dims",
        "notes",
    ]
    assert len(lines) == 5
    assert any("ptype_max" in line and NOTE_RENAMED in line for line in lines)


def test_rejects_directories(tmp_path):
    with pytest.raises(ValueError, match="single GRIB file"):
        inspect_grib(str(tmp_path))
