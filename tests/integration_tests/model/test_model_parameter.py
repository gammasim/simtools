"""Integration tests of the sim_telarray export of a resolved simulation model."""

import os
from pathlib import Path

import pytest

from simtools.io.output_paths import OutputPaths
from simtools.model.model_parameter import ModelParameter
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
def lst_model(model_version, run_context):
    """Model of LSTN-01 (North) resolved from the configured simulation model."""
    return ModelParameter(
        model_version=model_version,
        array_element_name="LSTN-01",
        context=run_context,
        label="lst-model",
    )


@pytest.fixture
def site_model(model_version, run_context):
    """Site model of North."""
    return ModelParameter(model_version=model_version, site="North", context=run_context)


def test_sim_telarray_parameters_of_telescope(lst_model):
    parameters, tables = lst_model.sim_telarray_parameters()

    assert parameters["camera_body_diameter"]["instrument"] == "LSTN-design"
    assert parameters["telescope_axis_height"]["unit"] == "m"
    assert parameters["camera_body_diameter"]["unit"] == "cm"
    assert parameters["camera_body_diameter"]["value"] == pytest.approx(348.0)
    assert any(name.endswith(".ecsv") for name in tables)
    assert all(text.startswith("# %ECSV") for text in tables.values())


def test_sim_telarray_parameters_of_site(site_model):
    parameters, tables = site_model.sim_telarray_parameters()

    assert "reference_point_altitude" in parameters
    assert "camera_body_diameter" not in parameters
    assert isinstance(tables, dict)
