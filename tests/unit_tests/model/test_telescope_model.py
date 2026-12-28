#!/usr/bin/python3

import logging
from pathlib import Path
from unittest.mock import Mock

import astropy.table
import pytest

from simtools.model.model_parameter import InvalidModelParameterError

logger = logging.getLogger()


def test_position(telescope_model_lst, caplog):
    tel_model = telescope_model_lst
    xyz = tel_model.position(coordinate_system="ground")
    assert xyz[0].value == pytest.approx(-70.91)
    assert xyz[1].value == pytest.approx(-52.35)
    assert xyz[2].value == pytest.approx(45.0)
    utm_xyz = tel_model.position(coordinate_system="utm")
    assert utm_xyz[0].value == pytest.approx(217659.6)
    assert utm_xyz[1].value == pytest.approx(3184995.1)
    assert utm_xyz[2].value == pytest.approx(2185.0)
    with pytest.raises(InvalidModelParameterError, match=r"Coordinate system invalid not found."):
        tel_model.position(coordinate_system="invalid")


def test_camera(telescope_model_lst, monkeypatch):
    tel_model = telescope_model_lst
    load_camera_mock = Mock()
    monkeypatch.setattr(tel_model, "_load_camera", load_camera_mock)

    # First call should load the camera
    _ = tel_model.camera
    assert load_camera_mock.call_count == 1

    # Call count should not increase, at it returns the loaded camera if camera is set
    tel_model._camera = "camera"
    _ = tel_model.camera
    assert load_camera_mock.call_count == 1


def test_load_mirrors(telescope_model_lst, monkeypatch, caplog, tmp_test_directory):
    tel_model = telescope_model_lst
    mirror_list_file_name = "mirror_list.dat"
    tel_model.get_parameter_value = Mock(return_value=mirror_list_file_name)
    mirrors_mock = Mock()
    monkeypatch.setattr("simtools.model.telescope_model.Mirrors", mirrors_mock)
    config_directory = Path(tmp_test_directory) / "config"
    model_path = Path(tmp_test_directory) / "model_path"
    working_directory = Path(tmp_test_directory) / "working"
    for directory in (config_directory, model_path, working_directory):
        directory.mkdir()
    tel_model._config_file_directory = config_directory
    tel_model.io_handler.model_path = model_path
    (working_directory / mirror_list_file_name).write_text("stale", encoding="utf-8")
    monkeypatch.chdir(working_directory)

    # model_path is searched before the working directory
    (model_path / mirror_list_file_name).write_text("model", encoding="utf-8")
    monkeypatch.setattr(tel_model, "_mirrors", None)
    with caplog.at_level(logging.WARNING):
        tel_model._load_mirrors()
    assert "Mirror_list_file was not found in the config directory" in caplog.text
    mirrors_mock.assert_called_with(
        model_path / mirror_list_file_name, parameters=tel_model.parameters
    )

    # config directory is searched first
    (config_directory / mirror_list_file_name).write_text("config", encoding="utf-8")
    monkeypatch.setattr(tel_model, "_mirrors", None)
    tel_model._load_mirrors()
    mirrors_mock.assert_called_with(
        config_directory / mirror_list_file_name, parameters=tel_model.parameters
    )
    assert tel_model._mirrors == mirrors_mock.return_value

    monkeypatch.setattr(tel_model, "_mirrors", None)
    tel_model.get_parameter_value = Mock(return_value=None)
    with pytest.raises(TypeError, match="Undefined mirror list"):
        tel_model._load_mirrors()


def test_load_camera(telescope_model_lst, monkeypatch):
    tel_model = telescope_model_lst
    focal_length = 100
    configuration = {"rotate": 0.0, "pixel_types": [], "pixels": []}

    resolve_mock = Mock(return_value=configuration)
    monkeypatch.setattr(tel_model, "_resolve_camera_components", resolve_mock)
    tel_model.get_telescope_effective_focal_length = Mock(return_value=focal_length)
    camera_mock = Mock()
    monkeypatch.setattr("simtools.model.telescope_model.Camera", camera_mock)

    tel_model._load_camera()

    resolve_mock.assert_called_once_with()
    camera_mock.from_configuration.assert_called_once_with(
        tel_model.name, configuration, focal_length
    )
    assert tel_model._camera == camera_mock.from_configuration.return_value


def _stub_camera_tables(monkeypatch, telescope_model):
    """Stub camera table records and their parameter entries."""
    monkeypatch.setattr(
        telescope_model.model_reader, "get_parameter_table_records", lambda _data: []
    )
    for name in ("camera_pixel_layout", "camera_trigger_groups", "camera_trigger_members"):
        monkeypatch.setitem(telescope_model.parameters, name, {"value": None})


def test_resolve_camera_components_uses_explicit_lightguide(telescope_model_lst, monkeypatch):
    telescope_model_lst.parameters["camera_pixel_types"] = {
        "value": [
            {
                "type_id": 1,
                "pmt_type": 0,
                "cathode_shape": 0,
                "cathode_diameter_cm": 1.0,
                "funnel_shape": 1,
                "funnel_diameter_cm": 1.0,
                "funnel_depth_cm": 0.0,
                "lightguide_angle_parameter": "lightguide_efficiency_vs_incidence_angle",
            }
        ]
    }
    telescope_model_lst.parameters["camera_rotate"] = {"value": 0.0}
    _stub_camera_tables(monkeypatch, telescope_model_lst)

    result = telescope_model_lst._resolve_camera_components()

    assert result["pixel_types"][0]["lightguide_angle_file"] == (
        "lightguide_efficiency_vs_incidence_angle-LSTN-01.dat"
    )


def test_get_on_axis_eff_optical_area_ok(telescope_model_lst):
    fake_table = astropy.table.Table({"off_axis_angle": [0.0], "eff_area": [123.4]})
    telescope_model_lst.get_parameter_table = Mock(return_value=fake_table)
    assert telescope_model_lst.get_on_axis_eff_optical_area() == pytest.approx(123.4)


def test_get_on_axis_eff_optical_area_wrong_angle(telescope_model_lst):
    fake_table = astropy.table.Table({"off_axis_angle": [1.0], "eff_area": [123.4]})
    telescope_model_lst.get_parameter_table = Mock(return_value=fake_table)
    with pytest.raises(ValueError, match=r"^No value for the on-axis"):
        telescope_model_lst.get_on_axis_eff_optical_area()


def test_get_calibration_device_name(telescope_model_lst):
    tel_model = telescope_model_lst

    # Test case 1: Parameter exists and device type found
    mock_devices = {"flasher": "my_flasher_device", "illuminator": "my_illuminator_device"}
    tel_model.get_parameter_value = Mock(return_value=mock_devices)
    assert tel_model.get_calibration_device_name("flasher") == "my_flasher_device"

    # Test case 2: Device type not found
    assert tel_model.get_calibration_device_name("nonexistent_device") is None

    # Test case 3: Parameter is None
    tel_model.get_parameter_value = Mock(return_value=None)
    assert tel_model.get_calibration_device_name("flasher") is None

    # Test case 4: Parameter does not exist
    tel_model.get_parameter_value = Mock(
        side_effect=InvalidModelParameterError("Parameter not found")
    )
    assert tel_model.get_calibration_device_name("flasher") is None


def test_mirrors_property(telescope_model_lst, monkeypatch):
    tel_model = telescope_model_lst
    load_mirrors_mock = Mock()
    monkeypatch.setattr(tel_model, "_load_mirrors", load_mirrors_mock)

    # First call should load mirrors
    _ = tel_model.mirrors
    assert load_mirrors_mock.call_count == 1

    # Second call should not load again if mirrors already loaded
    tel_model._mirrors = "mock_mirrors"
    result = tel_model.mirrors
    assert result == "mock_mirrors"
    assert load_mirrors_mock.call_count == 1


def test_get_telescope_effective_focal_length(telescope_model_lst):
    import astropy.units as u

    tel_model = telescope_model_lst

    # Test case 1: Normal case with effective_focal_length
    mock_value = 2.15 * u.m
    tel_model.get_parameter_value_with_unit = Mock(return_value=mock_value)
    result = tel_model.get_telescope_effective_focal_length(unit="m")
    assert result == pytest.approx(2.15)

    # Test case 2: effective_focal_length returns tuple
    tel_model.get_parameter_value_with_unit = Mock(return_value=(mock_value,))
    result = tel_model.get_telescope_effective_focal_length(unit="cm")
    assert result == pytest.approx(215.0)

    # Test case 3: effective_focal_length is None (AttributeError)
    tel_model.get_parameter_value_with_unit = Mock(return_value=None)
    result = tel_model.get_telescope_effective_focal_length(unit="m")
    assert result == pytest.approx(0.0)

    # Test case 4: return_focal_length_if_zero=True with 0 value
    tel_model.get_parameter_value_with_unit = Mock(
        side_effect=[
            0.0 * u.m,  # effective_focal_length
            1600.0 * u.cm,  # focal_length fallback
        ]
    )
    result = tel_model.get_telescope_effective_focal_length(
        unit="m", return_focal_length_if_zero=True
    )
    assert result == pytest.approx(16.0)


def test_trigger_threshold_parameter():
    from simtools.model.telescope_model import trigger_threshold_parameter

    assert trigger_threshold_parameter("ANALOGSUM") == "asum_threshold"
    assert trigger_threshold_parameter("digitalsum") == "dsum_threshold"
    assert trigger_threshold_parameter("Majority") == "discriminator_threshold"
    assert trigger_threshold_parameter(None) is None
    assert trigger_threshold_parameter("unknown") is None
