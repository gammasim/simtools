#!/usr/bin/python3

import logging
import os
from pathlib import Path

import astropy.units as u
import pytest
from astropy.tests.helper import assert_quantity_allclose

from simtools.io.output_paths import OutputPaths
from simtools.model.camera import Camera
from simtools.model.mirrors import Mirrors
from simtools.model.model_parameter import InvalidModelParameterError
from simtools.model.telescope_model import TelescopeModel
from simtools.model_repository.repository import ModelRepository
from simtools.runtime.context import RunContext

MODEL_PATH_ENV = "SIMTOOLS_SIMULATION_MODELS_PATH"
logger = logging.getLogger()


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
def telescope_model_mst(model_version, run_context):
    return TelescopeModel(
        site="South",
        telescope_name="MSTx-FlashCam",
        model_version=model_version,
        label="test-telescope-model-mst",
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


def test_position(telescope_model_lst):
    tel_model = telescope_model_lst
    xyz = tel_model.position(coordinate_system="ground")
    assert_quantity_allclose(xyz, [-70.91, -52.35, 45.0] * u.m)
    utm_xyz = tel_model.position(coordinate_system="utm")
    assert_quantity_allclose(utm_xyz, [217659.6, 3184995.1, 2185.0] * u.m)
    with pytest.raises(InvalidModelParameterError, match=r"Coordinate system invalid not found."):
        tel_model.position(coordinate_system="invalid")


def test_mirrors_property_loads_once(telescope_model_mst, monkeypatch):
    tel_model = telescope_model_mst
    tel_model._mirrors = None
    mirrors = tel_model.mirrors
    assert isinstance(mirrors, Mirrors)
    assert mirrors.number_of_mirrors == 86
    assert tel_model.mirrors is mirrors


def test_camera_property_loads_once(telescope_model_lst):
    tel_model = telescope_model_lst
    camera = tel_model.camera
    assert isinstance(camera, Camera)
    assert camera.get_number_of_pixels() == len(tel_model.table("telescope.camera.pixels.layout"))
    assert tel_model.camera is camera


def test_camera_pixel_shape_from_model(telescope_model_mst):
    camera = telescope_model_mst.camera
    # Hexagonal pixels with flat sides parallel to y (rotation 0 deg).
    assert camera.get_pixel_shape() == 3
    assert camera.get_pixel_diameter() == pytest.approx(4.9)


def test_effective_focal_length(telescope_model_sst):
    tel_model = telescope_model_sst
    assert tel_model.get_telescope_effective_focal_length("m") == pytest.approx(2.15191)
    assert tel_model.get_telescope_effective_focal_length("cm") == pytest.approx(215.191)


def test_effective_focal_length_zero_falls_back_to_focal_length(telescope_model_sst):
    tel_model = telescope_model_sst
    tel_model.override(
        "telescope.optics.effective_focal_length",
        {
            "mean": {"value": 0.0, "unit": "m"},
            "x_z_plane": {"value": 0.0, "unit": "m"},
            "y_z_plane": {"value": 0.0, "unit": "m"},
            "x_offset": {"value": 0.0, "unit": "m"},
            "y_offset": {"value": 0.0, "unit": "m"},
        },
    )
    assert tel_model.get_telescope_effective_focal_length("m") == pytest.approx(0.0)
    assert tel_model.get_telescope_effective_focal_length(
        "m", return_focal_length_if_zero=True
    ) == pytest.approx(2.15)


def test_get_on_axis_eff_optical_area(telescope_model_sst):
    tel_model = telescope_model_sst
    table = tel_model.table("telescope.optics.properties")
    assert table["off_axis_angle"][0] == pytest.approx(0.0)
    assert tel_model.get_on_axis_eff_optical_area().to_value(
        table["eff_area"].unit
    ) == pytest.approx(table["eff_area"][0])


def test_get_calibration_device_name(telescope_model_mst, telescope_model_sst):
    assert telescope_model_mst.get_calibration_device_name("flat_fielding") == "MSFx-FlashCam"
    assert telescope_model_mst.get_calibration_device_name("nonexistent_device") is None
    assert telescope_model_sst.get_calibration_device_name("flat_fielding") == "SSFS-design"
