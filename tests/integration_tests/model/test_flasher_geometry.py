#!/usr/bin/python3

import os
from pathlib import Path

import pytest

from simtools.io.output_paths import OutputPaths
from simtools.model.calibration_model import CalibrationModel
from simtools.model.flasher_geometry import (
    flasher_distance_m,
    flasher_z_m,
    focal_plane_height_m,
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
def telescope_model_lst(model_version, run_context):
    return TelescopeModel(
        site="North",
        telescope_name="LSTN-01",
        model_version=model_version,
        label="test-telescope-model-lst",
        context=run_context,
    )


@pytest.fixture
def telescope_model_sst(model_version, run_context):
    return TelescopeModel(
        site="South",
        telescope_name="SSTS-design",
        model_version=model_version,
        label="test-telescope-model-sst",
        context=run_context,
    )


@pytest.fixture
def flasher_primary_frame(model_version, run_context, model_repository):
    """Calibration model with its position in the primary-mirror frame (LSFN-design)."""
    return CalibrationModel(
        site="North",
        calibration_device_model_name="LSFN-design",
        model_version=model_version,
        model_reader=model_repository,
        context=run_context,
    )


@pytest.fixture
def flasher_ground_frame(model_version, run_context, model_repository):
    """Calibration model with its position in ground and UTM coordinates (ILLN-01)."""
    return CalibrationModel(
        site="North",
        calibration_device_model_name="ILLN-01",
        model_version=model_version,
        model_reader=model_repository,
        context=run_context,
    )


def test_focal_plane_height_single_mirror(telescope_model_lst):
    # Focal length 28 m plus the axial focus offset of 0.0655 m.
    assert focal_plane_height_m(telescope_model_lst) == pytest.approx(28.0655)


def test_focal_plane_height_dual_mirror(telescope_model_sst):
    # Vertex of the focal surface: p0 times its reference radius (0.01 m).
    assert focal_plane_height_m(telescope_model_sst) == pytest.approx(2.5888)


def test_flasher_z_primary_frame(flasher_primary_frame):
    assert flasher_z_m(flasher_primary_frame) == pytest.approx(0.0)


def test_flasher_z_requires_primary_frame_coordinates(flasher_ground_frame):
    with pytest.raises(ValueError, match=r"Flasher position must contain a z coordinate"):
        flasher_z_m(flasher_ground_frame)


def test_flasher_distance_is_signed_for_single_mirror(flasher_primary_frame, telescope_model_lst):
    assert flasher_distance_m(flasher_primary_frame, telescope_model_lst) == pytest.approx(28.0655)


def test_flasher_distance_is_absolute_for_dual_mirror(flasher_primary_frame, telescope_model_sst):
    assert flasher_distance_m(flasher_primary_frame, telescope_model_sst) == pytest.approx(2.5888)
