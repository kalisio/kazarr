"""Renaming of variables sharing the same name across the datasets of a GRIB file."""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "conversion_tool"))

from kazarr.grib import disambiguate_grib_variables


def make_dataset(
    var, step_type="instant", type_of_level="surface", value=0.0, **extra_attrs
):
    attrs = {
        "GRIB_stepType": step_type,
        "GRIB_typeOfLevel": type_of_level,
        **extra_attrs,
    }
    return xr.Dataset(
        {var: (("latitude", "longitude"), np.full((2, 2), value), attrs)},
        coords={"latitude": [0.0, 1.0], "longitude": [0.0, 1.0]},
    )


def names_by_value(datasets):
    """Map the value stored in each variable to its final name."""
    return {float(ds[var].values[0, 0]): var for ds in datasets for var in ds.data_vars}


@pytest.mark.parametrize("reverse", [False, True])
def test_suffix_by_step_type_does_not_depend_on_order(reverse):
    datasets = [
        make_dataset("ptype", step_type="avg", value=1.0),
        make_dataset("ptype", step_type="max", value=2.0),
        make_dataset("t2m", value=3.0),
    ]
    if reverse:
        datasets.reverse()

    result = disambiguate_grib_variables(datasets)

    assert names_by_value(result) == {1.0: "ptype_avg", 2.0: "ptype_max", 3.0: "t2m"}
    merged = xr.merge(result, compat="minimal", join="outer")
    assert sorted(merged.data_vars) == ["ptype_avg", "ptype_max", "t2m"]


def test_falls_back_to_type_of_level():
    datasets = [
        make_dataset("RESERVE_GLAC", type_of_level="surface", value=1.0),
        make_dataset("RESERVE_GLAC", type_of_level="depthBelowLand", value=2.0),
    ]

    result = disambiguate_grib_variables(datasets)

    assert names_by_value(result) == {
        1.0: "RESERVE_GLAC_surface",
        2.0: "RESERVE_GLAC_depthBelowLand",
    }


@pytest.mark.parametrize(
    "step_types",
    [
        ("avg", "avg"),  # Same value, does not tell apart the occurrences
        ("(Code table 4.201)", "max"),  # Not usable as a variable name suffix
        ("3.4028234663852886e+38", "max"),
    ],
)
def test_falls_back_to_counter(step_types, caplog):
    datasets = [
        make_dataset("ptype", step_type=step_types[0], value=1.0),
        make_dataset("ptype", step_type=step_types[1], value=2.0),
    ]

    result = disambiguate_grib_variables(datasets)

    assert names_by_value(result) == {1.0: "ptype", 2.0: "ptype_2"}
    assert "falling back to numbered names" in caplog.text


def test_does_not_collide_with_existing_variable():
    datasets = [
        make_dataset("ptype", step_type="avg", value=1.0),
        make_dataset("ptype", step_type="max", value=2.0),
        make_dataset("ptype_max", value=3.0),
        make_dataset("x_2", value=4.0),
        make_dataset("x", step_type="avg", value=5.0),
        make_dataset("x", step_type="avg", value=6.0),
    ]

    result = disambiguate_grib_variables(datasets)

    assert names_by_value(result) == {
        1.0: "ptype",
        2.0: "ptype_2",
        3.0: "ptype_max",
        4.0: "x_2",
        5.0: "x",
        6.0: "x_3",
    }


def test_leaves_unique_variables_untouched():
    datasets = [make_dataset("t2m", value=1.0), make_dataset("r2", value=2.0)]

    result = disambiguate_grib_variables(datasets)

    assert result[0] is datasets[0]
    assert result[1] is datasets[1]
