import json

import pytest

from simtools.camera.backends.interface import CameraModelRequest
from simtools.camera.backends.obdeect.backend import ObdeectCameraBackend
from tests.unit_tests.builders.obdeect_camera import (
    camera_parameters,
    camera_tables,
    read_table_stub,
    trace_length_for,
)


def _request(settings=None, parameters=None):
    params = camera_parameters() if parameters is None else parameters
    base = {
        "analog_step_ns": 0.1,
        "trace_start_ns": 0.0,
        "trace_length_ns": trace_length_for(params),
    }
    return CameraModelRequest(
        parameters=params,
        read_table=read_table_stub(camera_tables()),
        telescope_name="LSTN-01",
        model_version="7.0.0",
        settings=base if settings is None else settings,
    )


def test_write_creates_obdeect_camera_model(tmp_test_directory):
    output = tmp_test_directory / "camera-model.json"

    written = ObdeectCameraBackend().write(_request(), output)

    assert written == output
    model = json.loads(output.read_text(encoding="utf-8"))
    assert model["schema"] == "obdeect.camera.model"
    assert model["schema_version"] == "0.1.0"


def test_export_returns_model_without_writing():
    model = ObdeectCameraBackend().export(_request())
    assert model["schema"] == "obdeect.camera.model"
    assert model["name"] == "LSTN-01"


def test_write_requires_simulation_settings(tmp_test_directory):
    with pytest.raises(ValueError, match="Obdeect camera-model settings are missing"):
        ObdeectCameraBackend().write(
            _request(settings={"analog_step_ns": 0.1}), tmp_test_directory / "model.json"
        )
