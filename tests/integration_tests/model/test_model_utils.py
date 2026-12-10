#!/usr/bin/python3

import os
from pathlib import Path

import pytest

from simtools.io.output_paths import OutputPaths
from simtools.model.model_utils import (
    export_model_files,
    get_array_elements_for_layout,
    initialize_simulation_models,
)
from simtools.model.telescope_model import TelescopeModel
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
def telescope_model_mst(model_version, run_context):
    return TelescopeModel(
        site="South",
        telescope_name="MSTx-FlashCam",
        model_version=model_version,
        label="test-telescope-model-mst",
        context=run_context,
    )


def test_export_model_files_writes_sim_telarray_tables(telescope_model_mst, tmp_test_directory):
    destination = Path(tmp_test_directory) / "export"
    export_model_files(telescope_model_mst, destination=destination)
    _, tables = telescope_model_mst.sim_telarray_parameters()
    assert tables
    for file_name in tables:
        assert (destination / file_name).is_file()
    assert telescope_model_mst.model_files_exported


def test_initialize_simulation_models(
    run_context, model_repository, model_version, tmp_test_directory
):
    tel_model, site_model, calibration_model = initialize_simulation_models(
        label="test",
        model_version=model_version,
        site="North",
        telescope_name="LSTN-01",
        model_reader=model_repository,
        model_directory=Path(tmp_test_directory) / "config",
        context=run_context,
    )
    assert tel_model.name == "LSTN-01"
    assert site_model.site == "North"
    assert calibration_model is None
    assert tel_model.model_files_exported
    assert (Path(tmp_test_directory) / "config").is_dir()


def test_initialize_simulation_models_with_calibration_device(
    run_context, model_repository, model_version, tmp_test_directory
):
    _, _, calibration_model = initialize_simulation_models(
        label="test",
        model_version=model_version,
        site="North",
        telescope_name="LSTN-01",
        calibration_device_name="ILLN-01",
        model_reader=model_repository,
        model_directory=Path(tmp_test_directory) / "config",
        context=run_context,
    )
    assert calibration_model.name == "ILLN-01"


def test_get_array_elements_for_layout(run_context, model_repository, model_version):
    kwargs = {
        "site": "North",
        "model_version": model_version,
        "model_reader": model_repository,
        "context": run_context,
    }
    assert get_array_elements_for_layout("test_layout", **kwargs) == ["LSTN-01"]
    assert get_array_elements_for_layout(["test_layout"], **kwargs) == ["LSTN-01"]
    assert get_array_elements_for_layout("LSTN-01", **kwargs) == ["LSTN-01"]
    with pytest.raises(ValueError, match=r"Single array layout name must be provided."):
        get_array_elements_for_layout(["test_layout", "LSTN-01"], **kwargs)
    with pytest.raises(ValueError, match=r"Single array layout name must be provided."):
        get_array_elements_for_layout("", **kwargs)
