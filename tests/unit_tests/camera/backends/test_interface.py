import pytest

from simtools.camera.backends.interface import CameraModelRequest, get_backend
from simtools.camera.backends.obdeect.backend import ObdeectCameraBackend
from simtools.camera.backends.sim_telarray import SimtelCameraBackend


def test_get_backend_returns_registered_classes():
    assert get_backend("obdeect") is ObdeectCameraBackend
    assert get_backend("sim_telarray") is SimtelCameraBackend


def test_get_backend_unknown_name_lists_choices():
    with pytest.raises(ValueError, match="Unknown camera-model backend 'unknown'"):
        get_backend("unknown")


def test_request_settings_default_to_empty():
    request = CameraModelRequest(
        parameters={}, read_table=None, telescope_name="LSTN-01", model_version="7.0.0"
    )
    assert dict(request.settings) == {}
