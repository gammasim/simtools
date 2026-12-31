"""Test native configuration writing without modifying resolved models."""

import copy
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import astropy.units as u
import pytest
from astropy.table import Table

from simtools.model.array_model import ArrayModel
from simtools.model.mirrors import Mirrors
from simtools.model.nsb import NsbSettings
from simtools.simtel.model_writer import SimtelModelWriter, get_model_writer
from simtools.utils.primary_particle import PrimaryParticle

_NORTH = "North"
_NSB_FLUX = "get_nsb_integrated_flux"
_ARGS = "_args"
_ZENITH_ANGLE = "zenith_angle"
_AZIMUTH_ANGLE = "azimuth_angle"
_PROTON = "proton"
_PRIMARY = "primary"
_PDGID = "PDGID"
GLOBAL_FILE_PARAMETER = "iobuf_maximum"


def test_write_sim_telarray_config_file(telescope_model_lst, mocker):
    telescope_copy = copy.deepcopy(telescope_model_lst)
    exporter = get_model_writer(telescope_copy)

    mock_writer = mocker.Mock()
    mock_writer.write_telescope_config_file = mocker.Mock()

    mock_export = mocker.patch.object(telescope_copy.model_reader, "export_model_files")
    mock_load_writer = mocker.patch.object(
        exporter,
        "_load_simtel_config_writer",
        side_effect=lambda *args, **kwargs: setattr(exporter, "config_writer", mock_writer),
    )

    exporter.write_sim_telarray_config_file()
    mock_export.assert_any_call(
        parameters=telescope_copy.parameters, dest=telescope_copy.config_file_directory
    )
    mock_load_writer.assert_called_once_with(label="test-telescope-model-lst")
    mock_writer.write_telescope_config_file.assert_called_once()

    mock_export.reset_mock()
    mock_load_writer.reset_mock()
    mock_writer.write_telescope_config_file.reset_mock()

    add_model = copy.deepcopy(telescope_model_lst)
    add_model.parameters = {"test_param": "test_value"}
    mocker.patch.object(add_model.model_reader, "export_model_files")

    exporter.write_sim_telarray_config_file(additional_models=add_model)
    mock_load_writer.assert_called_once_with(label="test-telescope-model-lst")
    assert "test_param" not in telescope_copy.parameters
    assert (
        mock_writer.write_telescope_config_file.call_args.kwargs["parameters"]["test_param"]
        == "test_value"
    )
    mock_writer.write_telescope_config_file.assert_called_once()


def test_write_sim_telarray_config_file_exports_software_parameter_assets(
    telescope_model_lst, mocker
):
    telescope_copy = copy.deepcopy(telescope_model_lst)
    parameter_name = "software_parameter_file"
    parameter = {"value": "software-file.dat", "file": True}
    software_parameters = {parameter_name: parameter}
    mocker.patch.object(
        telescope_copy,
        "get_simulation_software_parameters",
        return_value=software_parameters,
    )
    mock_export = mocker.patch.object(telescope_copy.model_reader, "export_model_files")
    mock_writer = mocker.Mock()
    exporter = get_model_writer(telescope_copy)
    mocker.patch.object(
        exporter,
        "_load_simtel_config_writer",
        side_effect=lambda *args, **kwargs: setattr(exporter, "config_writer", mock_writer),
    )

    exporter.write_sim_telarray_config_file()

    mock_export.assert_any_call(
        parameters={parameter_name: parameter}, dest=telescope_copy.config_file_directory
    )


def test_write_sim_telarray_config_file_exports_nsb_correction_file(telescope_model_lst, mocker):
    telescope_copy = copy.deepcopy(telescope_model_lst)
    exporter = get_model_writer(telescope_copy)
    telescope_copy._simulation_config_parameters["sim_telarray"][
        "correct_nsb_spectrum_to_telescope_altitude"
    ] = {"value": "correction.ecsv"}

    mock_export_nsb = mocker.patch.object(
        exporter, "export_nsb_spectrum_to_telescope_altitude_correction_file"
    )
    mock_writer = mocker.Mock()
    mocker.patch.object(
        exporter,
        "_load_simtel_config_writer",
        side_effect=lambda *args, **kwargs: setattr(exporter, "config_writer", mock_writer),
    )

    exporter.write_sim_telarray_config_file()

    mock_export_nsb.assert_called_once_with(model_directory=telescope_copy.config_file_directory)


def test_export_nsb_correction_file_preserves_parameter_metadata(telescope_model_lst, mocker):
    telescope_copy = copy.deepcopy(telescope_model_lst)
    parameter_name = "correct_nsb_spectrum_to_telescope_altitude"
    parameter = {
        "value": "correction-1.0.0.ecsv",
        "parameter_version": "1.0.0",
        "instrument": "LSTS-design",
        "site": _NORTH,
    }
    telescope_copy._simulation_config_parameters["sim_telarray"][parameter_name] = parameter
    mock_export = mocker.patch.object(telescope_copy.model_reader, "export_model_files")
    mock_table = mocker.patch.object(
        telescope_copy.model_reader, "get_parameter_table", return_value=mocker.Mock()
    )
    mock_write_table = mocker.patch(
        "simtools.simtel.model_writer.table_serializers.write_simtel_table"
    )

    get_model_writer(telescope_copy).export_nsb_spectrum_to_telescope_altitude_correction_file(
        model_directory=telescope_copy.config_file_directory
    )

    exported = mock_export.call_args.kwargs["parameters"][parameter_name]
    assert exported["parameter"] == parameter_name
    assert exported["parameter_version"] == "1.0.0"
    assert exported["instrument"] == "LSTS-design"
    assert exported["site"] == _NORTH
    assert exported["file"] is True
    mock_table.assert_called_once_with(exported)
    mock_write_table.assert_called_once()
    assert mock_write_table.call_args.args[:2] == (
        mock_table.return_value,
        telescope_copy.config_file_directory,
    )
    assert mock_write_table.call_args.kwargs["contract"]["table_format"] == (
        "atmospheric_transmission"
    )


def test_add_additional_models(telescope_model_lst, mocker):
    telescope_copy = copy.deepcopy(telescope_model_lst)
    exporter = get_model_writer(telescope_copy)

    # Test case 1: None input
    parameters = telescope_copy.parameters.copy()
    exporter._add_additional_models(None, parameters)
    # Should not change anything

    # Test case 2: Single model
    mock_model = mocker.Mock()
    mock_model.parameters = {"new_param": "new_value"}
    global_parameter = {"value": "random-generator.dat", "file": True}
    mock_model.get_simulation_software_parameters.return_value = {
        GLOBAL_FILE_PARAMETER: global_parameter,
        "min_photons": {"value": 3},
    }

    exporter._add_additional_models(mock_model, parameters)
    assert "new_param" in parameters
    assert parameters["new_param"] == "new_value"
    assert parameters[GLOBAL_FILE_PARAMETER] == global_parameter
    assert "min_photons" not in parameters
    mock_model.model_reader.export_model_files.assert_any_call(
        parameters={GLOBAL_FILE_PARAMETER: global_parameter},
        dest=telescope_copy.config_file_directory,
    )

    # Test case 3: Dictionary of models
    mock_model2 = mocker.Mock()
    mock_model2.parameters = {"param2": "value2"}
    mock_model2.get_simulation_software_parameters.return_value = {}
    mock_model2.export_model_files = mocker.Mock()

    models_dict = {"model1": mock_model, "model2": mock_model2}
    exporter._add_additional_models(models_dict, parameters)
    assert parameters["param2"] == "value2"


def test_get_additional_simtel_metadata(array_model_north, mocker, run_context):
    array_model_north_cp = copy.deepcopy(array_model_north)
    mocker.patch.object(array_model_north_cp.site_model, _NSB_FLUX, return_value=42.0)
    array_model_north_cp.context = run_context.replace(
        args={
            "site": _NORTH,
            _PRIMARY: "gamma",
            _AZIMUTH_ANGLE: 180.0 * u.deg,
            _ZENITH_ANGLE: 20.0 * u.deg,
            "ha": 0.0 * u.deg,
            "dec": 30.0 * u.deg,
        }
    )

    metadata = get_model_writer(array_model_north_cp)._get_additional_simtel_metadata()

    assert metadata["nsb_integrated_flux"] == pytest.approx(42.0)
    assert metadata[_PRIMARY] == "gamma"
    assert metadata[_AZIMUTH_ANGLE] == pytest.approx(180.0)
    assert metadata[_ZENITH_ANGLE] == pytest.approx(20.0)
    assert metadata["ha_angle"] == pytest.approx(0.0)
    assert metadata["dec_angle"] == pytest.approx(30.0)
    assert "nsb_autoscaling" not in metadata
    assert metadata["INSTRUME"] == "CTAO-North"
    assert metadata[_PDGID] == 22


@pytest.mark.parametrize(
    ("run_args", "expected"),
    [
        (
            {_PRIMARY: "gamma", _ZENITH_ANGLE: 20.0 * u.deg, _AZIMUTH_ANGLE: 0.0 * u.deg},
            {"DATATYPE": "AirShowerSim", "CORSIKAVER": "78010"},
        ),
        (
            {"run_mode": "direct_injection", "application_label": "simulate_flasher"},
            {
                "DATATYPE": "CalibrationSim",
                "ACTIVITY": "simulate_flasher",
                "INSTRUME": "CTAO-North",
            },
        ),
    ],
)
def test_get_additional_simtel_metadata_ctao_block(
    array_model_north, mocker, run_context, run_args, expected
):
    """Air-shower and calibration runs carry CTAO metadata with the software versions."""
    model = copy.deepcopy(array_model_north)
    mocker.patch.object(model.site_model, _NSB_FLUX, return_value=42.0)
    model.context = run_context.replace(args={"site": _NORTH, **run_args})
    mocker.patch(
        "simtools.simtel.sim_telarray_metadata.get_software_versions",
        return_value={"simtel_version": "v2025-11-30-rc", "corsika_version": "78010"},
    )

    metadata = get_model_writer(model)._get_additional_simtel_metadata()

    assert {key: metadata[key] for key in expected} == expected
    assert metadata["SIMTELVER"] == "v2025-11-30-rc"
    assert (_PDGID in metadata) == (_PRIMARY in run_args)


def test_get_additional_simtel_metadata_records_nsb_autoscaling(array_model_north, mocker):
    array_model = copy.deepcopy(array_model_north)
    mocker.patch.object(array_model.site_model, _NSB_FLUX, return_value=42.0)
    writer = get_model_writer(array_model)
    writer.nsb_settings = NsbSettings(zenith_angle=20.0, manual_factor=None, autoscale=False)

    assert writer._get_additional_simtel_metadata()["nsb_autoscaling"] == 0


def test_metadata_from_corsika_input_uses_shower_parameters(array_model_north, mocker, run_context):
    model = copy.deepcopy(array_model_north)
    mocker.patch.object(model.site_model, _NSB_FLUX, return_value=42.0)
    model.context = run_context.replace(
        args={
            "site": _NORTH,
            "corsika_file": "showers.iact",
            _PRIMARY: None,
            _ZENITH_ANGLE: 5 * u.deg,
            _AZIMUTH_ANGLE: 10 * u.deg,
        }
    )
    reader = mocker.patch("simtools.simtel.model_writer.get_reader").return_value
    reader.read_simulation_parameters.return_value = {
        "primary_particle": PrimaryParticle("common_name", _PROTON),
        _ZENITH_ANGLE: 30.0,
        _AZIMUTH_ANGLE: 120.0,
    }

    metadata = get_model_writer(model)._get_additional_simtel_metadata()

    assert metadata[_PDGID] == 2212
    assert metadata[_PRIMARY] == _PROTON
    assert metadata["SIMZEN"] == pytest.approx(30.0)
    assert metadata["SIMAZ"] == pytest.approx(120.0)
    assert metadata[_ZENITH_ANGLE] == pytest.approx(30.0)
    assert metadata[_AZIMUTH_ANGLE] == pytest.approx(120.0)


def test_export_all_simtel_config_files(mocker):
    exporter = SimtelModelWriter(mocker.Mock())
    telescopes = mocker.patch.object(exporter, "export_simtel_telescope_config_files")
    array = mocker.patch.object(exporter, "export_sim_telarray_config_file")
    exporter.export_config_files()
    telescopes.assert_called_once()
    array.assert_called_once()
    telescopes.reset_mock()
    array.reset_mock()
    exporter.telescope_model_files_exported = True
    exporter.array_model_file_exported = True
    exporter.export_config_files()
    telescopes.assert_not_called()
    array.assert_not_called()


def test_export_simtel_telescope_config_files(array_model_north):
    am = array_model_north

    for tel_model in am.telescope_models.values():
        tel_model.configuration_writers = {"sim_telarray": Mock()}

    get_model_writer(am).export_simtel_telescope_config_files()

    for tel_model in am.telescope_models.values():
        tel_model.configuration_writers[
            "sim_telarray"
        ].write_sim_telarray_config_file.assert_called_once()

    assert get_model_writer(am).telescope_model_files_exported is True


@pytest.mark.parametrize(("model_factor", "expected_rate"), [(None, 0.4), ("3.0", 0.6)])
def test_export_simtel_telescope_configs_apply_resolved_site_nsb_factor(
    array_model_north, model_factor, expected_rate
):
    array = array_model_north
    site = array.site_model
    site.get_simulation_software_parameters("sim_telarray")["nsb_scaling_factor"] = {"value": "2.0"}
    if model_factor is None:
        site.parameters.pop("nsb_scaling_factor", None)
    else:
        site.parameters["nsb_scaling_factor"] = {"value": model_factor}
    for telescope in array.telescope_models.values():
        telescope.parameters["nsb_pixel_rate"] = {"value": 0.2}
        telescope.parameters["nsb_autoscale_airmass"] = {"value": [0.84, 0.29]}

    writer = get_model_writer(array)
    writer.nsb_settings = NsbSettings(zenith_angle=20.0, manual_factor=None, autoscale=True)
    writer.export_simtel_telescope_config_files()

    for telescope in array.telescope_models.values():
        config = telescope.config_file_path.read_text(encoding="utf-8")
        rates = re.findall(r"^nightsky_background = (.+)$", config, flags=re.MULTILINE)
        assert [float(rate) for rate in rates] == pytest.approx([expected_rate])


def test_export_simtel_telescope_config_files_skips_duplicates(mocker, run_context):
    am = Mock(spec=ArrayModel)
    am.context = run_context
    am._logger = Mock()
    am.configuration_writers = {}
    am.calibration_models = {}

    # Create two telescope objects with the same name
    tel_model_1 = Mock()
    tel_model_1.name = "LST_1"
    tel_model_1.configuration_writers = {"sim_telarray": Mock()}

    tel_model_2 = Mock()
    tel_model_2.name = "LST_1"  # Same name as tel_model_1
    tel_model_2.configuration_writers = {"sim_telarray": Mock()}

    am.telescope_models = {"LSTN-01": tel_model_1, "LSTN-02": tel_model_2}

    get_model_writer(am).export_simtel_telescope_config_files()

    # Verify write was called only once (for the first telescope with this name)
    tel_model_1.configuration_writers[
        "sim_telarray"
    ].write_sim_telarray_config_file.assert_called_once()
    tel_model_2.configuration_writers[
        "sim_telarray"
    ].write_sim_telarray_config_file.assert_not_called()

    # Verify the logger was called for the second telescope
    # Both telescope entries share one configuration file.

    assert get_model_writer(am).telescope_model_files_exported is True


def test_export_sim_telarray_config_file(array_model_north, mocker):
    am = array_model_north
    mocker.patch.object(am.site_model.model_reader, "export_model_files")

    mock_simtel_writer = mocker.MagicMock()
    mocker.patch(
        "simtools.simtel.model_writer.SimtelConfigWriter",
        return_value=mock_simtel_writer,
    )

    mock_metadata = {"nsb_integrated_flux": 42.0}
    mocker.patch.object(
        get_model_writer(am), "_get_additional_simtel_metadata", return_value=mock_metadata
    )

    get_model_writer(am).export_sim_telarray_config_file()

    # Verify site model export was called
    am.site_model.model_reader.export_model_files.assert_called_once()

    # Verify SimtelConfigWriter was instantiated with correct parameters
    mock_simtel_writer.write_array_config_file.assert_called_once()
    call_args = mock_simtel_writer.write_array_config_file.call_args
    assert call_args[1]["config_file_path"] == am.config_file_path
    assert call_args[1]["telescope_model"] == am.telescope_models
    assert call_args[1]["site_model"] == am.site_model
    assert call_args[1]["additional_metadata"] == mock_metadata

    # Verify the flag is set
    assert get_model_writer(am).array_model_file_exported is True


def test_telescope_config_writes_scaled_nsb_without_mutating_model(telescope_model_lst, mocker):
    telescope = copy.deepcopy(telescope_model_lst)
    telescope.parameters["nsb_pixel_rate"] = {"value": [0.2, 0.4]}
    telescope.parameters["nsb_autoscale_airmass"] = {"value": [0.84, 0.29]}
    writer = get_model_writer(telescope)
    writer.nsb_settings = NsbSettings(zenith_angle=20.0, manual_factor=None, autoscale=True)
    writer.nsb_site_manual = 1.0
    mocker.patch.object(telescope.model_reader, "export_model_files")
    output = mocker.Mock()
    mocker.patch.object(
        writer,
        "_load_simtel_config_writer",
        side_effect=lambda **_: setattr(writer, "config_writer", output),
    )

    writer.write_sim_telarray_config_file()

    parameters = output.write_telescope_config_file.call_args.kwargs["parameters"]
    assert parameters["nsb_pixel_rate"]["value"] == pytest.approx([0.20660017, 0.41320034])
    assert parameters["nsb_autoscale_airmass"]["value"] == [0.0, 0.29]
    assert telescope.parameters["nsb_pixel_rate"]["value"] == [0.2, 0.4]
    assert writer.written_nsb_parameters["nsb_pixel_rate"] == parameters["nsb_pixel_rate"]
    metadata = output.write_telescope_config_file.call_args.kwargs["additional_metadata"]
    assert metadata["nsb_applied_scaling_factor"] == pytest.approx(1.0330008543)


def test_single_mirror_list_file_uses_mirror_panel_ids(telescope_model_lst, tmp_test_directory):
    mirror_table = Table(
        {
            "mirror_x": [1022.49, -462.0] * u.cm,
            "mirror_y": [-462.0, 1022.49] * u.cm,
            "mirror_diameter": [151.0, 151.0] * u.cm,
            "focal_length": [2920.0, 3010.0] * u.cm,
            "shape_type": [3, 3],
            "mirror_panel_id": [1, 2],
        }
    )
    mirror_file = Path(tmp_test_directory) / "mirrors.ecsv"
    mirror_table.write(mirror_file, format="ascii.ecsv")
    telescope_model = copy.deepcopy(telescope_model_lst)
    telescope_model._mirrors = Mirrors(mirror_file, parameters=telescope_model.parameters)
    telescope_model._config_file_directory = Path(tmp_test_directory) / "model"
    telescope_model._config_file_directory.mkdir(exist_ok=True)
    writer = SimtelModelWriter(telescope_model)

    with pytest.raises(ValueError, match="Mirror panel id 0 not in the mirror list of LSTN-01"):
        writer.export_single_mirror_list_file(0, set_focal_length_to_zero=False)

    single_mirror_file = writer.get_single_mirror_list_file(2)
    assert single_mirror_file.parent == telescope_model._config_file_directory
    assert "151.0 3010.0" in single_mirror_file.read_text(encoding="utf-8")


def test_get_model_writer_is_cached_and_rejects_unknown_software():
    model = SimpleNamespace(configuration_writers={})
    writer = get_model_writer(model)
    assert isinstance(writer, SimtelModelWriter)
    assert get_model_writer(model) is writer
    with pytest.raises(ValueError, match="Unknown model configuration writer 'missing'"):
        get_model_writer(model, "missing")
