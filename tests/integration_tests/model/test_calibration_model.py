#!/usr/bin/python3

import logging
import math
import os
from pathlib import Path

import pytest

from simtools.io.output_paths import OutputPaths
from simtools.model.calibration_model import CalibrationModel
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


def test_calibration_model_init(caplog, run_context, model_repository, model_version):
    with caplog.at_level(logging.DEBUG):
        model = CalibrationModel(
            site="North",
            calibration_device_model_name="ILLN-01",
            model_version=model_version,
            model_reader=model_repository,
            context=run_context,
        )

    assert model.site == "North"
    assert model.name == "ILLN-01"
    assert math.isclose(model.quantity("light_source.position", "ground.z").value, 137.0)
