#!/usr/bin/python3

import os
from pathlib import Path

import astropy.units as u
import pytest
from astropy.tests.helper import assert_quantity_allclose

from simtools.io.output_paths import OutputPaths
from simtools.model.array_model import ArrayModel
from simtools.model_repository.repository import ModelRepository
from simtools.runtime.context import RunContext

MODEL_PATH_ENV = "SIMTOOLS_SIMULATION_MODELS_PATH"


@pytest.fixture
def model_version():
    return "8.0.0"


@pytest.fixture
def model_repository():
    path = os.environ.get(MODEL_PATH_ENV)
    if not path:
        pytest.skip(f"requires {MODEL_PATH_ENV}")
    return ModelRepository.from_files(path)


@pytest.fixture
def run_context(tmp_test_directory, model_repository):
    return RunContext.from_arguments(
        {},
        model_reader=model_repository,
        paths=OutputPaths(
            output_path=Path(tmp_test_directory) / "output",
            model_path=Path(tmp_test_directory) / "model",
        ),
    )


@pytest.fixture
def array_model_layout(model_version, run_context, model_repository):
    """Array model of the South layout 1mst (one MST, MSTS-01)."""
    return ArrayModel(
        model_version=model_version,
        label="test-array",
        site="South",
        layout_name="1mst",
        model_reader=model_repository,
        context=run_context,
    )


def test_array_model_from_layout(array_model_layout):
    assert array_model_layout.site == "South"
    assert array_model_layout.layout_name == "1mst"
    assert list(array_model_layout.telescope_models) == ["MSTS-01"]
    assert array_model_layout.number_of_telescopes == 1
    assert array_model_layout.site_model.site == "South"


def test_array_model_multiple_layout_names(model_version, run_context, model_repository):
    array_model = ArrayModel(
        model_version=model_version,
        site="South",
        layout_name=["1mst", "1sst"],
        model_reader=model_repository,
        context=run_context,
    )
    assert sorted(array_model.telescope_models) == ["MSTS-01", "SSTS-01"]
    assert array_model.layout_name == "1mst_1sst"


def test_array_model_duplicate_element_in_layout_names_raises(
    model_version, run_context, model_repository
):
    with pytest.raises(ValueError, match=r"Duplicate array element 'MSTS-01'"):
        ArrayModel(
            model_version=model_version,
            site="South",
            layout_name=["1mst", "1mst"],
            model_reader=model_repository,
            context=run_context,
        )


def test_array_model_type_expansion(model_version, run_context, model_repository):
    array_model = ArrayModel(
        model_version=model_version,
        site="South",
        array_elements=["MSTS", "SSTS"],
        model_reader=model_repository,
        context=run_context,
    )
    names = sorted(array_model.telescope_models)
    assert {"MSTS-01", "SSTS-01"} <= set(names)
    assert {name[:4] for name in names} == {"MSTS", "SSTS"}


def test_export_array_elements_as_table(array_model_layout):
    table = array_model_layout.export_array_elements_as_table(coordinate_system="ground")
    assert list(table["telescope_name"]) == ["MSTS-01"]
    assert table.meta["site"] == "South"
    assert_quantity_allclose(
        [table["position_x"][0], table["position_y"][0], table["position_z"][0]],
        array_model_layout.telescope_models["MSTS-01"].position("ground"),
    )
    assert table["sphere_radius"][0].unit == u.m


def test_export_array_elements_as_table_utm(array_model_layout):
    table = array_model_layout.export_array_elements_as_table(coordinate_system="utm")
    assert "utm_east" in table.colnames
    assert "utm_north" in table.colnames
    assert "altitude" in table.colnames


def test_export_array_elements_with_calibration_elements(
    model_version, run_context, model_repository
):
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        calibration_device_types=["flat_fielding"],
        model_reader=model_repository,
        context=run_context,
    )
    table = array_model.export_array_elements_as_table(include_calibration_array_elements=True)
    assert "LSTN-01" in list(table["telescope_name"])


def test_to_simulation_metadata_dict(array_model_layout):
    metadata = array_model_layout.to_simulation_metadata_dict()
    assert metadata["model_version"] == array_model_layout.model_version
    assert metadata["site_name"] == "South"
    assert metadata["array_layout"] == "1mst"
    telescope = metadata["telescopes"]["MSTS-01"]
    assert "design_model" in telescope
    assert "telescope.position" in telescope["parameters"]
    assert "value" in telescope["parameters"]["telescope.position"]


def test_run_seeds_unset(array_model_layout):
    assert array_model_layout.sim_telarray_seed is None
    assert array_model_layout.run_seeds is None
