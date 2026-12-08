"""
test_pipeline_processes.py — Lookup of the processes named in the pipelines:
only the public functions defined in kazarr/processes.py can be called, not
its private helpers nor what it imports.
"""

import json
import sys
from pathlib import Path

import pytest

CONVERSION_TOOL = Path(__file__).resolve().parent.parent / "conversion_tool"
sys.path.insert(0, str(CONVERSION_TOOL))

from kazarr import processes
from kazarr.exceptions import PipelineError
from kazarr.pipelines import get_process, pipeline


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("save", processes.save),
        ("simplify_grid", processes.simplify_grid),
        ("simplifyGrid", processes.simplify_grid),
        ("detectPolarGridStructure", processes.detect_polar_grid_structure),
    ],
)
def test_get_process(name, expected):
    assert get_process(name) is expected


@pytest.mark.parametrize(
    "name",
    [
        "unknown_process",
        # Imported from kazarr.utils, a module, a constant, the logger
        "merge",
        "dget",
        "grib",
        "polar",
        "ZARR_EXTENSION",
        "logger",
        # Private names
        "_is_process",
        "__name__",
    ],
)
def test_get_process_rejects_non_processes(name):
    with pytest.raises(PipelineError, match="Process not found") as error:
        get_process(name)
    assert "save" in str(error.value)


def test_pipeline_with_unknown_process():
    config = {"pipelines": {"main": ["merge"]}}
    with pytest.raises(PipelineError, match='Process not found: "merge"'):
        pipeline(config, "main")


def test_attribute_error_in_process_is_not_hidden(monkeypatch):
    """An AttributeError raised by a process is raised as is, the process
    being run once."""
    calls = []

    def failing(dataset, config):
        calls.append(1)
        raise AttributeError("raised by the process")

    failing.__module__ = processes.__name__
    monkeypatch.setattr(processes, "failing_process", failing, raising=False)

    with pytest.raises(AttributeError, match="raised by the process"):
        pipeline({"pipelines": {"main": ["failing_process"]}}, "main")
    assert len(calls) == 1


def test_template_processes_exist():
    templates = json.loads((CONVERSION_TOOL / "templates.json").read_text())
    for template in templates.values():
        for steps in template.get("pipelines", {}).values():
            for step in steps:
                if isinstance(step, str):
                    get_process(step)
                elif step.get("type") == "process":
                    get_process(step["name"])
