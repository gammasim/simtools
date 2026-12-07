import pytest

from simtools.camera.backends.interface import CameraModelRequest
from simtools.camera.backends.sim_telarray import SimtelCameraBackend
from tests.unit_tests.builders.obdeect_camera import (
    PIXEL_IDS,
    camera_parameters,
    camera_tables,
    read_table_stub,
)

LIGHTGUIDE_PARAMETER = "lightguide_efficiency_vs_incidence_angle"


def _contiguous_camera_tables():
    """Return the synthetic tables in the sim_telarray convention.

    Pixel IDs are 0..n-1 in layout order and module IDs are numeric (sim_telarray requires both).
    """
    tables = camera_tables()
    renumber = {old: new for new, old in enumerate(PIXEL_IDS)}
    layout = tables["camera_pixel_layout.ecsv"]
    layout["pixel_id"] = [renumber[pixel_id] for pixel_id in layout["pixel_id"]]
    layout["module_id"] = [str(module) for module in range(1, len(layout) + 1)]
    members = tables["camera_trigger_members.ecsv"]
    members["pixel_id"] = [renumber[pixel_id] for pixel_id in members["pixel_id"]]
    return tables


def _parameters_with_model_lightguide():
    """Synthetic camera parameters whose light guide has the name of the model parameter."""
    parameters = camera_parameters()
    parameters[LIGHTGUIDE_PARAMETER] = parameters.pop("lightguide")
    for pixel_type in parameters["camera_pixel_types"]["value"]:
        pixel_type["lightguide_angle_parameter"] = LIGHTGUIDE_PARAMETER
    return parameters


def _request(parameters, tables=None):
    return CameraModelRequest(
        parameters=parameters,
        read_table=read_table_stub(_contiguous_camera_tables() if tables is None else tables),
        telescope_name="LSTN-01",
        model_version="7.0.0",
    )


def test_write_creates_sim_telarray_camera_file(tmp_test_directory):
    written = SimtelCameraBackend().write(
        _request(_parameters_with_model_lightguide()), tmp_test_directory / "camera-model.json"
    )

    assert written == tmp_test_directory / "camera-LSTN-01.dat"
    assert written.is_file()
    assert "LSTN-01" in written.name


def test_write_without_camera_parameters_raises(tmp_test_directory):
    with pytest.raises(ValueError, match="No camera parameters for telescope LSTN-01"):
        SimtelCameraBackend().write(_request({}), tmp_test_directory / "camera-model.json")
