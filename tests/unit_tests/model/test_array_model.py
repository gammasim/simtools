#!/usr/bin/python3

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
from astropy import units as u
from astropy.table import QTable
from astropy.tests.helper import assert_quantity_allclose

from simtools.model.array_model import ArrayModel

logger = logging.getLogger()


@pytest.fixture
def array_model_north_from_list(model_version, run_context):
    return ArrayModel(
        context=run_context,
        label="test",
        site="North",
        model_version=model_version,
        array_elements=["LSTN-01", "MSTN-01"],
    )


def test_array_model_north_from_file(model_version, tmp_test_directory, run_context):
    position_table = QTable()
    position_table["telescope_name"] = ["LSTN-01", "MSTN-01"]
    position_table["position_x"] = [0, 2500] * u.cm
    position_table["position_y"] = [2, 4] * u.m
    position_table["position_z"] = [100, 300] * u.cm
    position_file = tmp_test_directory / "north-positions.ecsv"
    position_table.write(position_file, format="ascii.ecsv", overwrite=True)

    am = ArrayModel(
        context=run_context,
        label="test",
        site="North",
        model_version=model_version,
        array_elements=Path(position_file),
    )
    assert am.number_of_telescopes == 2
    assert list(am.telescope_models) == ["LSTN-01", "MSTN-01"]
    for name, expected in {
        "LSTN-01": [0, 2, 1],
        "MSTN-01": [25, 4, 3],
    }.items():
        position = am.array_elements[name]
        assert position["site"] == "North"
        assert position["instrument"] == name
        assert_quantity_allclose(position["value"] * u.Unit(position["unit"]), expected * u.m)
        assert_quantity_allclose(am.telescope_models[name].position("ground"), expected * u.m)


def test_array_model_run_specific_config_directory(model_version, io_handler, run_context):
    am = ArrayModel(
        context=run_context,
        site="North",
        model_version=model_version,
        array_elements=["LSTN-01"],
        model_directory_subdir="run000010",
    )

    expected = io_handler.get_model_configuration_directory(model_version, "run000010")
    assert am.get_config_directory() == expected
    assert am.site_model.config_file_directory == expected
    assert am.telescope_models["LSTN-01"].config_file_directory == expected
    assert am.telescope_models["LSTN-01"].config_file_path.parent == expected


def test_array_model_multiple_layout_names(model_version, run_context):
    am = ArrayModel(
        context=run_context,
        label="test",
        site="North",
        model_version=model_version,
        layout_name=["LSTN-01", "MSTN-01"],
    )
    assert am.layout_name == "LSTN-01_MSTN-01"
    assert list(am.telescope_models) == ["LSTN-01", "MSTN-01"]


def test_array_model_duplicate_element_in_layout_names_raises(model_version, run_context):
    with pytest.raises(ValueError, match=r"Duplicate array element 'LSTN-01'"):
        ArrayModel(
            context=run_context,
            label="test",
            site="North",
            model_version=model_version,
            layout_name=["LSTN-01", "LSTN-01"],
        )


def test_array_model_north_init_without_layout_or_telescope_list(model_version, run_context):
    with pytest.raises(ValueError, match=r"No array elements found."):
        ArrayModel(context=run_context, label="test", site="North", model_version=model_version)


def test_input_validation(array_model_north, run_context):
    am = array_model_north
    am.print_telescope_list()
    assert am.number_of_telescopes == 13


def test_get_config_file(array_model_north, run_context):
    am = array_model_north
    assert am.config_file_path.name == "CTAO-North-test_layout.cfg"


def test_export_array_elements_as_table(array_model_north, run_context):
    am = array_model_north
    table_ground = am.export_array_elements_as_table(coordinate_system="ground")
    assert isinstance(table_ground, QTable)
    assert "position_z" in table_ground.colnames
    assert len(table_ground) > 0

    table_utm = am.export_array_elements_as_table(coordinate_system="utm")
    assert isinstance(table_utm, QTable)
    assert "altitude" in table_utm.colnames
    assert len(table_utm) > 0


def test_export_array_elements_as_table_with_calibration_elements_flag(run_context):
    array_model = Mock(spec=ArrayModel)
    array_model.context = None
    array_model.layout_name = "test_layout"
    array_model.site_model = Mock()
    array_model.site_model.site = "South"
    array_model.model_version = "6.0.2"
    array_model.label = "test"
    array_model.overwrite_model_parameter_dict = None
    array_model.model_reader = Mock()
    array_model.array_elements = {"LSTS-01": None, "ILLS": None}

    telescope_model = Mock()
    telescope_model.position.return_value = [1.0 * u.m, 2.0 * u.m, 3.0 * u.m]
    telescope_model.get_parameter_value_with_unit.return_value = 10.0 * u.m
    array_model.telescope_models = {"LSTS-01": telescope_model}

    with (
        patch(
            "simtools.model.array_model.names.get_collection_name_from_array_element_name"
        ) as mock_collection,
        patch("simtools.model.array_model.CalibrationModel") as mock_calibration_model,
    ):
        mock_collection.side_effect = lambda name: (
            "calibration_devices" if name == "ILLS" else "telescopes"
        )

        calibration_model = Mock()

        def _mock_calibration_parameter(parameter):
            if parameter == "array_element_position_ground":
                return [100.0 * u.m, 200.0 * u.m, 300.0 * u.m]
            if parameter == "array_element_sphere_radius":
                raise KeyError("array_element_sphere_radius")
            raise KeyError(parameter)

        calibration_model.get_parameter_value_with_unit.side_effect = _mock_calibration_parameter
        mock_calibration_model.return_value = calibration_model

        table_default = ArrayModel.export_array_elements_as_table(array_model)
        assert "ILLS" not in table_default["telescope_name"]

        table_with_calibration = ArrayModel.export_array_elements_as_table(
            array_model, include_calibration_array_elements=True
        )
        assert "ILLS" in table_with_calibration["telescope_name"]
        assert np.isnan(
            table_with_calibration["sphere_radius"][
                table_with_calibration["telescope_name"] == "ILLS"
            ][0].to_value("m")
        )


def test_pack_model_files(array_model_north, model_version, run_context):
    mock_tarfile = MagicMock()
    mock_tarfile_open = MagicMock()
    # Create a context manager wrapper so `with tarfile.open(...) as tar:` yields mock_tarfile
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_tarfile
    # ensure exiting the context calls close() on the mock tarfile to match real behavior
    mock_cm.__exit__.side_effect = lambda *args: mock_tarfile.close()
    mock_tarfile_open.return_value = mock_cm
    # Return files under the mocked config directory so relative_to(base) works
    mock_output_dir = array_model_north.get_config_directory()
    mock_rglob = MagicMock(return_value=[mock_output_dir / "file1", mock_output_dir / "file2"])

    with (
        patch("tarfile.open", mock_tarfile_open),  # NOSONAR
        patch("pathlib.Path.rglob", mock_rglob),
        patch("pathlib.Path.is_file", return_value=True),
    ):
        archive_path = array_model_north.pack_model_files()

        assert archive_path == mock_output_dir.joinpath(f"model_files_{model_version}.tar.gz")
        mock_tarfile_open.assert_called_once_with(archive_path, "w:gz", compresslevel=1)
        assert mock_tarfile.add.call_count == 2

    mock_rglob = MagicMock(return_value=[])
    with (
        patch("tarfile.open", mock_tarfile_open),  # NOSONAR
        patch("pathlib.Path.rglob", mock_rglob),
    ):
        assert array_model_north.pack_model_files() is None


def test_build_calibration_models(run_context):

    array_model_north = Mock(spec=ArrayModel)
    array_model_north.context = None
    array_model_north._build_calibration_models = ArrayModel._build_calibration_models
    telescope_model = Mock()
    telescope_model.get_calibration_device_name = Mock()

    site_model = Mock()
    site_model.site = "North"

    # Test case 1: No calibration device types provided
    result = array_model_north._build_calibration_models(
        array_model_north, telescope_model, site_model, None
    )
    assert result == {}

    # Test case 2: Empty calibration device types list
    result = array_model_north._build_calibration_models(
        array_model_north, telescope_model, site_model, []
    )
    assert result == {}

    # Test case 3: Calibration device types provided but device name not found
    telescope_model.get_calibration_device_name.return_value = None
    result = array_model_north._build_calibration_models(
        array_model_north, telescope_model, site_model, ["flasher"]
    )
    assert result == {}
    telescope_model.get_calibration_device_name.assert_called_with("flasher")

    # Test case 4: Calibration device types provided and device names found
    def mock_device_name(device_type):
        return f"device_{device_type}" if device_type in ["flasher", "illuminator"] else None

    telescope_model.get_calibration_device_name.side_effect = mock_device_name

    with patch("simtools.model.array_model.CalibrationModel") as mock_calibration_model:
        mock_calibration_instance = Mock()
        mock_calibration_model.return_value = mock_calibration_instance

        array_model_north.model_version = "6.0.0"
        array_model_north.label = "test_label"
        array_model_north.overwrite_model_parameter_dict = None
        array_model_north.model_reader = Mock()

        result = array_model_north._build_calibration_models(
            array_model_north,
            telescope_model,
            site_model,
            ["flasher", "illuminator", "nonexistent"],
        )

        assert len(result) == 2
        assert "device_flasher" in result
        assert "device_illuminator" in result
        assert result["device_flasher"] == mock_calibration_instance
        assert result["device_illuminator"] == mock_calibration_instance

        # Check that CalibrationModel was called twice with correct parameters
        assert mock_calibration_model.call_count == 2


def test_run_seeds_track_configured_seed(array_model_north_from_list):
    model = array_model_north_from_list
    assert model.run_seeds is None
    model.sim_telarray_seed = SimpleNamespace(seed_string="11,22")
    assert (model.run_seeds.instrument, model.run_seeds.simulation) == (11, 22)
    model.sim_telarray_seed = SimpleNamespace(seed_string="33,44")
    assert (model.run_seeds.instrument, model.run_seeds.simulation) == (33, 44)


def test_array_model_rejects_override_element_not_in_array(model_version, run_context):
    with pytest.raises(ValueError, match="LSTN-02"):
        ArrayModel(
            context=run_context,
            label="test",
            site="North",
            model_version=model_version,
            array_elements=["LSTN-01"],
            overwrite_model_parameters={
                "LSTN-02": {"mirror_reflection_random_angle": {"value": "0.01 0 0"}}
            },
        )


def test_array_model_accepts_global_and_design_override_elements(model_version, run_context):
    am = ArrayModel(
        context=run_context,
        label="test",
        site="North",
        model_version=model_version,
        array_elements=["LSTN-01"],
        overwrite_model_parameters={
            "global": {"mirror_reflection_random_angle": {"value": "0.01 0 0"}},
            "LSTN-design": {"mirror_reflection_random_angle": {"value": "0.02 0 0"}},
        },
    )
    assert am.telescope_models["LSTN-01"].get_parameter_value("mirror_reflection_random_angle")[
        0
    ] == pytest.approx(0.02)


def test_array_model_accepts_fallback_design_override_element(
    model_version, run_context, mock_model_reader
):
    mock_model_reader.get_design_model.side_effect = (
        lambda _model_version, array_element_name, collection="telescopes": array_element_name
    )
    context = run_context.replace(args={**run_context.args, "ignore_missing_design_model": True})
    am = ArrayModel(
        context=context,
        label="test",
        site="North",
        model_version=model_version,
        array_elements=["LSTN-01"],
        overwrite_model_parameters={
            "LSTN-design": {"mirror_reflection_random_angle": {"value": "0.02 0 0"}},
        },
    )
    assert am.telescope_models["LSTN-01"].get_parameter_value("mirror_reflection_random_angle")[
        0
    ] == pytest.approx(0.02)


@pytest.mark.parametrize("array_elements", [["LSTN-01", "MSTN-1x"], ["LSTX"]])
def test_array_model_rejects_unknown_array_element_names(
    model_version, run_context, array_elements
):
    invalid_name = array_elements[-1]
    with pytest.raises(ValueError, match=invalid_name):
        ArrayModel(
            context=run_context,
            label="test",
            site="North",
            model_version=model_version,
            array_elements=array_elements,
        )
