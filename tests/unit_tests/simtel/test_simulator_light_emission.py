#!/usr/bin/python3

import dataclasses
import gzip
import math
import re
import subprocess
from pathlib import Path
from unittest.mock import ANY, Mock, patch

import astropy.units as u
import numpy as np
import pytest
from astropy.tests.helper import assert_quantity_allclose

from simtools.io.output_paths import OutputPaths
from simtools.job_execution.runner_services import RunnerBase
from simtools.simtel.simtel_runner import OpticsBypass, SimtelRunner
from simtools.simtel.simulator_light_emission import (
    LIGHT_SOURCE_POSITION,
    SimulatorLightEmission,
    light_emission_seeds,
)
from simtools.simulation.configuration import get_light_source_writer
from simtools.simulation.nsb import NsbSettings
from simtools.utils.run_seeds import derive_seed

_CALIBRATION_METADATA_PATH = "simtools.simtel.simulator_light_emission.get_ctao_simtel_metadata"

MAKE_COMMAND_METHOD = "make_command"


FAILING_STAGE_PARAMETER = "failing_stage"
LIGHT_SOURCE_TYPE = "light_source_type"
FLAT_FIELDING = "flat_fielding"
PHOTON_FILE_NAME = "photons.iact"
EMISSION_STAGE = "emission"
SIMTEL_STAGE = "simtel"
FLASHER_APPLICATION = "ff-1m"
IACT_OUTPUT = "iact_output"
SIMTEL_OUTPUT = "sim_telarray_output"
TELESCOPE_POINTING_METHOD = "_get_telescope_pointing"
TEXT_ENCODING = "utf-8"


def test_simulator_light_emission_is_not_a_simtel_runner():
    assert not issubclass(SimulatorLightEmission, SimtelRunner)
    assert issubclass(SimulatorLightEmission, RunnerBase)


BASH_SCRIPT = "#!/bin/bash\n"
ATM_DAT = "atm.dat"
ATM_TRANS_DAT = "atm_trans.dat"
AXES_OFFSETS = "axes_offsets"
FLASHER_PHOTONS = "flasher_photons"
GET_ILLUMINATOR_POSITION = "get_illuminator_position"
ILLUMINATOR = "illuminator"
MAKE_RUN_COMMAND = "make_run_command"
NUMBER_OF_EVENTS = "number_of_events"
POSITION_M = "position_m"
TELESCOPE_SPHERE_RADIUS = "telescope_sphere_radius"


@pytest.fixture
def telescope_writer(simulator_instance):
    """Telescope model configuration writer; records the sim_telarray configuration writes."""
    writer = Mock()
    simulator_instance.telescope_model.configuration_writers = {"sim_telarray": writer}
    simulator_instance.site_model.parameters = {}
    simulator_instance.site_model.get_simulation_software_parameters.return_value = {}
    return writer


@pytest.mark.usefixtures("telescope_writer")
def test__make_simtel_script_bypass_optics_condition(simulator_instance):
    # Setup minimal mocks
    simulator_instance.telescope_model.config_file_directory = "/mock/config"
    simulator_instance.telescope_model.config_file_path = "/mock/config/telescope.cfg"

    mock_altitude = Mock()
    mock_altitude.to.return_value.value = 2200
    simulator_instance.site_model.get_parameter_value_with_unit.return_value = mock_altitude
    simulator_instance.site_model.get_parameter_value.return_value = ATM_TRANS_DAT

    # Mock the helper methods
    with (
        patch.object(simulator_instance, TELESCOPE_POINTING_METHOD, return_value=[0, 0]),
        patch.object(
            get_light_source_writer(simulator_instance),
            "get_light_emission_application_name",
            return_value=FLASHER_APPLICATION,
        ),
    ):
        # Test flat_fielding - should include Bypass_Optics
        simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}

        options = simulator_instance._make_simtel_script()
        assert "Bypass_Optics=1" in options
        assert "-I/mock/simtel/bin/sim_telarray" not in options

        # Test illuminator - should NOT include Bypass_Optics
        simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: ILLUMINATOR}

        options = simulator_instance._make_simtel_script()
        assert "Bypass_Optics=1" not in options


@pytest.mark.parametrize(("mirror_class", "expected"), [(1, 1), (2, 2)])
def test_flasher_bypasses_mirrors(simulator_instance, mirror_class, expected):
    simulator_instance.telescope_model.get_parameter_value.return_value = mirror_class
    simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}

    assert simulator_instance._bypass_optics() == expected


@pytest.mark.usefixtures("telescope_writer")
def test__make_simtel_script_uses_generated_atmospheric_transmission_file(simulator_instance):
    simulator_instance.telescope_model.config_file_path = "/mock/config/CTAO-MSTN-04.cfg"
    simulator_instance.site_model.get_parameter_value_with_unit.return_value = 2200 * u.m
    simulator_instance.site_model.get_parameter_value.return_value = (
        "atmospheric_transmission-2.0.0.ecsv"
    )
    simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: ILLUMINATOR}

    with (
        patch.object(simulator_instance, TELESCOPE_POINTING_METHOD, return_value=[0, 0]),
    ):
        script = simulator_instance._make_simtel_script()

    assert "-C atmospheric_transmission=atmospheric_transmission-CTAO-MSTN-04.dat" in script


def _focus(values):
    units = [u.cm, u.deg, u.dimensionless_unscaled, u.dimensionless_unscaled]
    return [value * unit for value, unit in zip(values, units)]


@pytest.mark.parametrize(
    ("focus_offset", "expected"),
    [
        (None, 9.8),
        (_focus([2.55, 0.0, 0.0, 0.0]), 9.8255),
        # Zenith terms only if both are non-zero (sim_config.c); zenith 0, reference 60 deg.
        (_focus([2.0, 60.0, 4.0, 0.0]), 9.82),
        (_focus([2.0, 60.0, 4.0, 1.0]), 9.82 + 0.01 * (4.0 * 0.5 - math.sin(math.pi / 3))),
    ],
)
def test_calculate_distance_focal_plane_calibration_device(
    simulator_instance, focus_offset, expected
):
    """The camera is at the focal length plus the focus offset (vertical telescope)."""
    parameters = {"focal_length": 10 * u.m, "focus_offset": focus_offset}
    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = parameters.get
    simulator_instance.calibration_model.get_parameter_value_with_unit.return_value = [
        0.0 * u.cm,
        0.0 * u.cm,
        20.0 * u.cm,
    ]

    result = simulator_instance.calculate_distance_focal_plane_calibration_device()
    assert result.unit.is_equivalent(u.m)
    assert result.to_value(u.m) == pytest.approx(expected, rel=1e-9)


def test__add_flasher_command_options_event_length_mismatch_raises(simulator_instance):

    simulator_instance.light_emission_config = {
        NUMBER_OF_EVENTS: [100, 50],
        FLASHER_PHOTONS: [1000000, 2000000, 3000000],
    }

    with pytest.raises(
        ValueError,
        match=(
            r"Invalid number_of_events list length\. "
            r"Use one value or one value per photon intensity"
        ),
    ):
        simulator_instance.build_flasher_event_and_photon_sequences()


def test_get_illuminator_position_adds_tower_height(simulator_instance):
    simulator_instance.calibration_model.get_parameter_value_with_unit.side_effect = [
        [10.0 * u.m, 20.0 * u.m, 30.0 * u.m],
        9.0 * u.m,
    ]

    position = simulator_instance.get_illuminator_position()

    assert position == (10.0 * u.m, 20.0 * u.m, 39.0 * u.m)
    assert simulator_instance.calibration_model.get_parameter_value_with_unit.call_args_list == [
        (("array_element_position_ground",),),
        (("illuminator_tower_height",),),
    ]


def test_get_illuminator_position_keeps_configured_position(simulator_instance):
    configured_position = [10.0 * u.m, 20.0 * u.m, 39.0 * u.m]
    simulator_instance.light_emission_config = {LIGHT_SOURCE_POSITION: configured_position}

    position = simulator_instance.get_illuminator_position()

    assert position == configured_position
    simulator_instance.calibration_model.get_parameter_value_with_unit.assert_not_called()


def test_write_telescope_position_file_unique_per_wavelength(
    simulator_instance, tmp_test_directory
):
    simulator_instance.io_handler = Mock()
    simulator_instance.io_handler.get_output_directory.return_value = tmp_test_directory
    simulator_instance.telescope_model.get_parameter_value_with_unit.return_value = 10 * u.cm
    illuminator_position = (0 * u.m, 0 * u.m, 1 * u.m)

    paths = []
    with patch.object(
        SimulatorLightEmission,
        "_get_telescope_position_ground_with_axis_offset",
        return_value=(1 * u.m, 2 * u.m, 3 * u.m),
    ):
        for wavelength in (405, 450) * u.nm:
            simulator_instance.light_emission_config = {
                "telescope": "LSTN-01",
                "light_source": "ff-1m",
                "wavelength": wavelength,
            }
            paths.append(simulator_instance.write_telescope_position_file(illuminator_position))

    assert paths[0] != paths[1]
    assert paths[0].read_text(encoding="utf-8") == "100.0 200.0 300.0 10.0\n"
    assert paths[1].read_text(encoding="utf-8") == "100.0 200.0 300.0 10.0\n"


def test_uses_telescope_position_file_rule(simulator_instance):
    assert simulator_instance.uses_telescope_position_file([0.0, 0.0, -1.0]) is False
    assert simulator_instance.uses_telescope_position_file([0.0, 0.0, -0.9]) is True
    assert simulator_instance.uses_telescope_position_file([1.0, 0.0, 0.0]) is True
    assert simulator_instance.uses_telescope_position_file(None) is True
    assert simulator_instance.uses_telescope_position_file(["a", "b", "c"]) is True


@pytest.mark.parametrize(
    ("position", "pointing", "at_origin"),
    [
        ([0, 0, 1000], [0, 0, -1], True),
        (None, [0, 0, -1], False),
        ([0, 0, 1000], None, False),
        ([0, 0, 1000], [1, 0, 0], False),
    ],
)
def test_illuminator_telescope_geometry(simulator_instance, position, pointing, at_origin):
    simulator_instance.light_emission_config = {
        LIGHT_SOURCE_POSITION: position,
        "light_source_pointing": pointing,
    }
    model_position = [10, 20, 30] * u.m
    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = [
        model_position,
        [0, 0] * u.m,
    ]

    result = simulator_instance._get_telescope_position_ground_with_axis_offset()

    expected = [0, 0, 0] * u.m if at_origin else model_position
    assert_quantity_allclose(result, expected)


def test_prepare_run(simulator_instance, tmp_test_directory):
    # Setup mocks
    simulator_instance.output_directory = Path(tmp_test_directory) / "output"
    simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: ILLUMINATOR}

    script_dir = Path(tmp_test_directory) / "output" / "scripts"
    script_dir.mkdir(parents=True, exist_ok=True)
    script_path = script_dir / "xyzls-light_emission.sh"

    # Mock submission_files.get_file_name to return the script path
    def job_files_get_file_name_side_effect(file_type):
        if file_type == "sub_script":
            return script_path
        return Path(tmp_test_directory) / "output" / f"{file_type}.tmp"

    simulator_instance.submission_files.get_file_name.side_effect = (
        job_files_get_file_name_side_effect
    )

    # Mock runner_service.get_file_name to return paths
    def get_file_name_side_effect(file_type):
        if file_type == SIMTEL_OUTPUT:
            return Path(tmp_test_directory) / "output" / "test_output.simtel.gz"
        if file_type == IACT_OUTPUT:
            return Path(tmp_test_directory) / "output" / "iact.dat"
        return Path(tmp_test_directory) / "output" / f"{file_type}.tmp"

    simulator_instance.runner_service.get_file_name.side_effect = get_file_name_side_effect

    # Mock the internal methods
    with (
        patch.object(
            get_light_source_writer(simulator_instance),
            MAKE_COMMAND_METHOD,
            return_value="light_emission_cmd",
        ),
        patch.object(simulator_instance, "_make_simtel_script", return_value="simtel_cmd"),
    ):
        result = simulator_instance.prepare_run()

        # Verify return value is the script path
        expected_path = Path(tmp_test_directory) / "output" / "scripts" / "xyzls-light_emission.sh"
        assert result == expected_path

        # Verify script file was created and contains expected content
        assert result.exists()
        content = result.read_text()
        assert "#!/usr/bin/env bash" in content
        assert "light_emission_cmd" in content
        assert "simtel_cmd" in content


def test_prepare_run_output_file_exists(simulator_instance, tmp_test_directory):
    simulator_instance.output_directory = Path(tmp_test_directory) / "output"
    simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: ILLUMINATOR}

    # Create the actual output file to trigger FileExistsError
    output_file_path = Path(tmp_test_directory) / "output" / "existing_output.simtel.gz"
    output_file_path.parent.mkdir(parents=True, exist_ok=True)
    output_file_path.touch()  # Create the file

    # Setup mock to return the output file that already exists
    def get_file_name_side_effect(file_type):
        if file_type == SIMTEL_OUTPUT:
            return output_file_path
        if file_type == "sub_script":
            return Path(tmp_test_directory) / "output" / "script.sh"
        if file_type == IACT_OUTPUT:
            return Path(tmp_test_directory) / "output" / "iact.dat"
        return Path(tmp_test_directory) / "output" / f"{file_type}.tmp"

    simulator_instance.runner_service.get_file_name.side_effect = get_file_name_side_effect

    # Should raise FileExistsError
    with pytest.raises(FileExistsError, match="sim_telarray output file exists"):
        simulator_instance.prepare_run()


def test_obdeect_run_checks_its_own_output(simulator_instance, tmp_test_directory):
    simulator_instance.light_emission_config = {
        "simulation_software": ["obdeect_flasher", "obdeect_optics", "obdeect_camera"]
    }
    simtel_output = Path(tmp_test_directory) / "reference.simtel"
    camera_output = Path(tmp_test_directory) / "camera.simtel"
    simtel_output.touch()
    simulator_instance.runner_service.get_file_name.side_effect = lambda file_type: {
        "sim_telarray_output": simtel_output,
        "obdeect_camera_events": camera_output,
    }[file_type]
    simulator_instance.run_script_file()
    camera_output.touch()
    with pytest.raises(FileExistsError, match="obdeect_camera output file exists"):
        simulator_instance.run_script_file()


def test_simulate(simulator_instance, tmp_test_directory):
    # Setup
    simulator_instance.output_directory = Path(tmp_test_directory) / "output"
    simulator_instance.output_directory.mkdir(parents=True, exist_ok=True)

    # Mock the methods called by simulate
    mock_script_path = Path(tmp_test_directory) / "output" / "scripts" / "test_script.sh"
    mock_script_path.parent.mkdir(parents=True, exist_ok=True)
    mock_output_file = Path(tmp_test_directory) / "output" / "test_output.simtel.gz"

    # Setup submission_files mock to return the script path
    def job_files_get_file_name_side_effect(file_type):
        if file_type == "sub_script":
            return mock_script_path
        return Path(tmp_test_directory) / "output" / f"{file_type}.tmp"

    simulator_instance.submission_files.get_file_name.side_effect = (
        job_files_get_file_name_side_effect
    )

    # Setup runner_service mock to return the output file and other paths
    def get_file_name_side_effect(file_type):
        if file_type == SIMTEL_OUTPUT:
            return mock_output_file
        if file_type == "sub_out":
            return Path(tmp_test_directory) / "output" / "logfile.log"
        if file_type == "sub_err":
            return Path(tmp_test_directory) / "output" / "logfile.err"
        if file_type == IACT_OUTPUT:
            return Path(tmp_test_directory) / "output" / "iact.dat"
        return Path(tmp_test_directory) / "output" / f"{file_type}.tmp"

    simulator_instance.runner_service.get_file_name.side_effect = get_file_name_side_effect

    with patch("simtools.job_execution.execution.run_command") as mock_job_submit:
        # Mock make_run_command to return a simple script
        with patch.object(
            simulator_instance, MAKE_RUN_COMMAND, return_value=[BASH_SCRIPT, "echo test\n"]
        ):
            simulator_instance.simulate()

        # Create the output file to simulate successful run (this happens during simulate())
        mock_output_file.parent.mkdir(parents=True, exist_ok=True)
        mock_output_file.touch()

        # Verify run_command was called correctly
        mock_job_submit.assert_called_once()
        call_args = mock_job_submit.call_args
        assert call_args[0][0] == mock_script_path  # First positional arg is the script


def test__initialize_light_emission_configuration_with_flasher_photons_override(
    simulator_instance,
):

    def mock_get_parameter_value(param_name):
        if param_name == "flasher_type":
            return FLAT_FIELDING
        if param_name == FLASHER_PHOTONS:
            return 1234567
        return None

    simulator_instance.calibration_model.get_parameter_value.side_effect = mock_get_parameter_value

    config = {FLASHER_PHOTONS: 1234567}
    result = simulator_instance._initialize_light_emission_configuration(config)

    assert result[LIGHT_SOURCE_TYPE] == FLAT_FIELDING
    assert result[FLASHER_PHOTONS] == pytest.approx(1234567)
    simulator_instance.calibration_model.overwrite_model_parameter.assert_called_once_with(
        FLASHER_PHOTONS, 1234567
    )


def test__initialize_light_emission_configuration_preserves_run_mode(simulator_instance):

    def mock_get_parameter_value(param_name):
        if param_name == "flasher_type":
            return ILLUMINATOR
        if param_name == FLASHER_PHOTONS:
            return 5e6
        return None

    simulator_instance.calibration_model.get_parameter_value.side_effect = mock_get_parameter_value

    result = simulator_instance._initialize_light_emission_configuration(
        {"run_mode": "full_simulation"}
    )

    assert result[LIGHT_SOURCE_TYPE] == ILLUMINATOR
    assert result["run_mode"] == "full_simulation"
    assert result[FLASHER_PHOTONS] == pytest.approx(5e6)


def test__initialize_light_emission_configuration_with_position(simulator_instance):

    # Mock calibration model - no flasher_type
    def mock_get_parameter_value(param_name):
        if param_name == "flasher_type":
            return None  # No flasher type
        if param_name == FLASHER_PHOTONS:
            return 1e7
        return None

    simulator_instance.calibration_model.get_parameter_value.side_effect = mock_get_parameter_value

    # Test configuration with position
    config = {LIGHT_SOURCE_POSITION: [1.5, 2.0, 3.5]}
    result = simulator_instance._initialize_light_emission_configuration(config)

    # Verify position was converted to astropy units
    assert hasattr(result[LIGHT_SOURCE_POSITION], "unit")
    assert result[LIGHT_SOURCE_POSITION].unit == u.m
    np.testing.assert_array_equal(result[LIGHT_SOURCE_POSITION].value, [1.5, 2.0, 3.5])
    assert result[FLASHER_PHOTONS] == pytest.approx(1e7)
    # No light_source_type should be set since flasher_type is None
    assert LIGHT_SOURCE_TYPE not in result


@pytest.mark.parametrize(
    ("chain", "writes_simtel"),
    [
        (None, True),
        (["obdeect_flasher", "obdeect_optics", "obdeect_camera"], False),
        (["obdeect_flasher", "obdeect_optics", "sim_telarray:bypass_optics=camera_entrance"], True),
    ],
)
def test___init__(tmp_test_directory, run_context, chain, writes_simtel):

    # Mock the dependencies
    models_path = "simtools.simtel.simulator_light_emission.initialize_simulation_models"
    output_path = Path(tmp_test_directory) / "output"
    context = run_context.replace(paths=OutputPaths(output_path, run_context.paths.model_path))

    with (
        patch(models_path) as mock_init_models,
        patch(_CALIBRATION_METADATA_PATH, return_value={}),
    ):
        mock_telescope_model = Mock()
        mock_telescope_model.configuration_writers = {"sim_telarray": Mock()}
        mock_site_model = Mock()
        mock_calibration_model = Mock()
        mock_calibration_model.get_parameter_value.return_value = None
        mock_init_models.return_value = (
            mock_telescope_model,
            mock_site_model,
            mock_calibration_model,
        )

        # Test configuration
        config = {
            "site": "North",
            "telescope": "LSTN-01",
            "light_source": "calibration_device",
            "model_version": "6.0.0",
            "simulation_software": chain,
        }

        # Create instance
        simulator_light_emission_instance = SimulatorLightEmission(
            config, label="test_label", context=context
        )

        # Verify initialization
        assert hasattr(simulator_light_emission_instance, "_logger")
        assert hasattr(simulator_light_emission_instance, "io_handler")
        assert hasattr(simulator_light_emission_instance, "telescope_model")
        assert hasattr(simulator_light_emission_instance, "site_model")
        assert hasattr(simulator_light_emission_instance, "calibration_model")
        assert hasattr(simulator_light_emission_instance, "light_emission_config")

        # Verify models were initialized correctly
        mock_init_models.assert_called_once_with(
            label="test_label_LSTN-01",
            site="North",
            telescope_name="LSTN-01",
            calibration_device_name="calibration_device",
            calibration_device_type=None,
            model_version="6.0.0",
            model_reader=simulator_light_emission_instance.model_reader,
            context=simulator_light_emission_instance.context,
        )

        # Verify telescope model config file was written
        write_config = mock_telescope_model.configuration_writers[
            "sim_telarray"
        ].write_sim_telarray_config_file
        if writes_simtel:
            write_config.assert_called_once_with(
                additional_models=mock_site_model, global_metadata={}
            )
        else:
            write_config.assert_not_called()


def test___init___passes_custom_model_directory(tmp_test_directory, run_context):
    """A configured model directory is passed to the simulation models."""
    models_path = "simtools.simtel.simulator_light_emission.initialize_simulation_models"
    model_directory = Path(tmp_test_directory) / "model" / "isolated"

    with (
        patch(models_path) as mock_init_models,
        patch(_CALIBRATION_METADATA_PATH, return_value={}),
    ):
        telescope = Mock(configuration_writers={"sim_telarray": Mock()})
        mock_init_models.return_value = (telescope, Mock(), Mock())
        SimulatorLightEmission(
            {
                "site": "North",
                "telescope": "LSTN-01",
                "light_source": "calibration_device",
                "model_version": "6.0.0",
                "model_directory": model_directory,
            },
            label="test_label",
            context=run_context,
        )

    assert mock_init_models.call_args.kwargs["model_directory"] == model_directory


def test___init___writes_calibration_metadata_to_telescope_config(tmp_test_directory, run_context):
    """Light emission telescope configuration carries the CTAO calibration metadata."""
    models_path = "simtools.simtel.simulator_light_emission.initialize_simulation_models"
    telescope = Mock(configuration_writers={"sim_telarray": Mock()})
    telescope.name = "LSTN-01"
    site_model = Mock()
    site_model.site = "North"
    calibration_model = Mock()
    calibration_model.get_parameter_value.return_value = None
    metadata = {"CTAOMETA": "2.2.0", "DATATYPE": "CalibrationSim"}
    with (
        patch(models_path) as mock_init_models,
        patch(_CALIBRATION_METADATA_PATH, return_value=metadata) as mock_metadata,
        patch("simtools.simtel.simulator_light_emission.get_model_writer") as mock_writer,
    ):
        mock_init_models.return_value = (telescope, site_model, calibration_model)
        SimulatorLightEmission(
            {
                "site": "North",
                "telescope": "LSTN-01",
                "light_source": "calibration_device",
                "model_version": "6.0.0",
            },
            label="test_label",
            context=run_context,
        )

    assert mock_metadata.call_args.args[0]["telescope"] == "LSTN-01"
    assert mock_metadata.call_args.args[1] is site_model
    assert (
        mock_writer.return_value.write_sim_telarray_config_file.call_args.kwargs["global_metadata"]
        == metadata
    )


def test___init___with_wavelength(tmp_test_directory, run_context):

    # Mock the dependencies
    models_path = "simtools.simtel.simulator_light_emission.initialize_simulation_models"
    output_path = Path(tmp_test_directory) / "output"
    context = run_context.replace(paths=OutputPaths(output_path, run_context.paths.model_path))

    with (
        patch(models_path) as mock_init_models,
        patch(_CALIBRATION_METADATA_PATH, return_value={}),
    ):
        mock_telescope_model = Mock()
        mock_telescope_model.configuration_writers = {"sim_telarray": Mock()}
        mock_site_model = Mock()
        mock_calibration_model = Mock()
        mock_calibration_model.get_parameter_value.return_value = None
        # Mock wavelength validation to return allowed wavelengths
        mock_calibration_model.get_parameter_value_with_unit.return_value = [
            355 * u.nm,
            473 * u.nm,
        ]
        mock_init_models.return_value = (
            mock_telescope_model,
            mock_site_model,
            mock_calibration_model,
        )

        # Test configuration with wavelength
        config = {
            "site": "North",
            "telescope": "LSTN-01",
            "light_source": "calibration_device",
            "model_version": "6.0.0",
            "wavelength": 355 * u.nm,
        }

        # Create instance
        _ = SimulatorLightEmission(config, label="test_label", context=context)

        # Verify models were initialized with label including telescope and wavelength
        mock_init_models.assert_called_once_with(
            label="test_label_LSTN-01_355nm",
            site="North",
            telescope_name="LSTN-01",
            calibration_device_name="calibration_device",
            calibration_device_type=None,
            model_version="6.0.0",
            model_reader=ANY,
            context=context,
        )


def test__get_telescope_pointing(simulator_instance):
    # Test flat_fielding type returns (0.0, 0.0)
    simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}
    result = simulator_instance._get_telescope_pointing()
    assert result == (0.0, 0.0)

    # Test with light_source_position keeps fixed vertical-up telescope pointing
    simulator_instance.light_emission_config = {
        LIGHT_SOURCE_TYPE: ILLUMINATOR,
        LIGHT_SOURCE_POSITION: [1.0 * u.m, 2.0 * u.m, 3.0 * u.m],
    }
    with patch.object(
        simulator_instance, "_calibration_pointing_direction"
    ) as mock_pointing_for_pos:
        result = simulator_instance._get_telescope_pointing()
        assert result == (0.0, 0.0)
        mock_pointing_for_pos.assert_not_called()
        simulator_instance._logger.info.assert_called_with(
            "Using fixed (vertical up) telescope pointing."
        )

    # Test default case uses _calibration_pointing_direction
    simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: ILLUMINATOR}
    simulator_instance._logger.reset_mock()

    with (
        patch.object(
            simulator_instance,
            "_calibration_pointing_direction",
            return_value=(None, [45.0, 180.0, 90.0, 0.0]),
        ) as mock_pointing,
        patch.object(
            simulator_instance,
            GET_ILLUMINATOR_POSITION,
            return_value=[10.0 * u.m, 20.0 * u.m, 39.0 * u.m],
        ) as mock_position,
    ):
        result = simulator_instance._get_telescope_pointing()

        # Should return tel_theta, tel_phi (first two angles)
        assert result == (45.0, 180.0)
        mock_pointing.assert_called_once_with(10.0 * u.m, 20.0 * u.m, 39.0 * u.m)
        mock_position.assert_called_once_with()
        simulator_instance._logger.info.assert_not_called()


def test_write_telescope_position_file_unique_per_position(simulator_instance, tmp_test_directory):
    simulator_instance.context.paths.output_path["default"] = Path(tmp_test_directory)
    simulator_instance.light_emission_config = {"telescope": "MSTS-04", "light_source": "ILLS-02"}
    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = {
        "array_element_position_ground": [0.0, 0.0, 0.0] * u.m,
        AXES_OFFSETS: [1.0, 0.0] * u.m,
        TELESCOPE_SPHERE_RADIUS: 10.0 * u.m,
    }.get

    # positions that differ by less than 1 cm
    paths = [
        simulator_instance.write_telescope_position_file([x, 500.0, 0.0] * u.cm)
        for x in (100.1, 100.4)
    ]

    assert paths[0] != paths[1]
    contents = [path.read_text(encoding=TEXT_ENCODING) for path in paths]
    assert contents[0] != contents[1]


def test_write_telescope_position_file(simulator_instance, tmp_test_directory):
    simulator_instance.output_directory = Path("/output")

    # Mock telescope model parameters
    mock_x = Mock()
    mock_x.to.return_value.value = 100.0
    mock_y = Mock()
    mock_y.to.return_value.value = 200.0
    mock_z = Mock()
    mock_z.to.return_value.value = 300.0

    mock_radius = Mock()
    mock_radius.to.return_value.value = 1500.0

    def mock_get_param_with_unit(name):
        if name == "array_element_position_ground":
            return [mock_x, mock_y, mock_z]
        if name == AXES_OFFSETS:
            return [0.0 * u.m, 0.0 * u.m]
        if name == TELESCOPE_SPHERE_RADIUS:
            return mock_radius
        return None

    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = (
        mock_get_param_with_unit
    )

    # Use real temporary directory for file writing
    mock_output_dir = Path(tmp_test_directory)
    mock_output_dir.mkdir(parents=True, exist_ok=True)
    simulator_instance.context.paths.output_path["default"] = mock_output_dir
    simulator_instance.light_emission_config = {
        "telescope": "MSTS-04",
        "light_source": "ILLS-02",
    }
    # Call the method
    result = simulator_instance.write_telescope_position_file(
        illuminator_position=[0.0 * u.m, 0.0 * u.m, 1000.0 * u.m]
    )

    # Should return the telescope position file path
    assert result.parent == mock_output_dir / "light_emission"
    assert re.fullmatch(
        r"telescope_position_MSTS-04_ILLS-02_nowavelength_[0-9a-f]{16}\.dat", result.name
    )

    # Verify file was created with correct content
    assert result.exists()
    content = result.read_text(encoding=TEXT_ENCODING)
    expected_content = "100.0 200.0 300.0 1500.0\n"
    assert content == expected_content

    # Verify unit conversions were called
    mock_x.to.assert_called_once_with(u.cm)
    mock_y.to.assert_called_once_with(u.cm)
    mock_z.to.assert_called_once_with(u.cm)
    mock_radius.to.assert_called_once_with(u.cm)


def test__get_telescope_position_ground_with_axis_offset_rotates_with_azimuth(simulator_instance):

    def mock_get_param_with_unit(name):
        if name == "array_element_position_ground":
            return [0.0 * u.m, 0.0 * u.m, 0.0 * u.m]
        if name == AXES_OFFSETS:
            return [1.0 * u.m, 0.0 * u.m]
        return None

    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = (
        mock_get_param_with_unit
    )

    x_tel, y_tel, _ = simulator_instance._get_telescope_position_ground_with_axis_offset(
        x_cal=100.0 * u.m,
        y_cal=0.0 * u.m,
        z_cal=100.0 * u.m,
    )
    assert x_tel.to(u.m).value == pytest.approx(1.0, abs=1e-6)
    assert y_tel.to(u.m).value == pytest.approx(0.0, abs=1e-6)

    x_tel, y_tel, _ = simulator_instance._get_telescope_position_ground_with_axis_offset(
        x_cal=0.0 * u.m,
        y_cal=100.0 * u.m,
        z_cal=100.0 * u.m,
    )
    assert x_tel.to(u.m).value == pytest.approx(0.0, abs=1e-6)
    assert y_tel.to(u.m).value == pytest.approx(1.0, abs=1e-6)


def test__get_telescope_position_ground_with_axis_offset_uses_second_offset_component(
    simulator_instance,
):

    def mock_get_param_with_unit(name):
        if name == "array_element_position_ground":
            return [0.0 * u.m, 0.0 * u.m, 0.0 * u.m]
        if name == AXES_OFFSETS:
            return [0.0 * u.m, 1.0 * u.m]
        return None

    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = (
        mock_get_param_with_unit
    )

    # Source on +x axis: perpendicular direction from transformation points along +z.
    x_tel, y_tel, z_tel = simulator_instance._get_telescope_position_ground_with_axis_offset(
        x_cal=100.0 * u.m,
        y_cal=0.0 * u.m,
        z_cal=0.0 * u.m,
    )

    assert x_tel.to(u.m).value == pytest.approx(0.0, abs=1e-6)
    assert y_tel.to(u.m).value == pytest.approx(0.0, abs=1e-6)
    assert z_tel.to(u.m).value == pytest.approx(1.0, abs=1e-6)


def test__calibration_pointing_direction(simulator_instance):

    # Mock calibration device position at origin
    cal_x, cal_y, cal_z = 0 * u.m, 0 * u.m, 0 * u.m
    simulator_instance.calibration_model.get_parameter_value_with_unit.return_value = [
        cal_x,
        cal_y,
        cal_z,
    ]

    # Mock telescope position at (10, 0, 10) meters and no horizontal offset
    tel_x, tel_y, tel_z = 10 * u.m, 0 * u.m, 10 * u.m

    def mock_get_telescope_param_with_unit(name):
        if name == "array_element_position_ground":
            return [tel_x, tel_y, tel_z]
        if name == AXES_OFFSETS:
            return [0.0 * u.m, 0.0 * u.m]
        return None

    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = (
        mock_get_telescope_param_with_unit
    )

    pointing_vector, angles = simulator_instance._calibration_pointing_direction()

    # Verify calculations - direction vector is [10, 0, 10]
    expected_direction = np.array([10.0, 0.0, 10.0])
    expected_norm = np.linalg.norm(expected_direction)  # sqrt(200) roughly 14.142
    expected_pointing = np.round(expected_direction / expected_norm, 6).tolist()

    assert pointing_vector == expected_pointing
    assert len(angles) == 4  # tel_theta, tel_phi, source_theta, source_phi

    # Verify the angles are calculated correctly
    tel_theta, tel_phi, source_theta, source_phi = angles
    assert abs(tel_theta - 135.0) < 0.1
    assert abs(tel_phi - 180.0) < 0.1
    assert abs(source_theta - 135.0) < 0.1
    assert abs(source_phi + 180.0) < 0.1

    # Verify model calls
    simulator_instance.calibration_model.get_parameter_value_with_unit.assert_called_with(
        "array_element_position_ground"
    )
    telescope_calls = [
        call.args[0]
        for call in simulator_instance.telescope_model.get_parameter_value_with_unit.call_args_list
    ]
    assert "array_element_position_ground" in telescope_calls
    assert AXES_OFFSETS in telescope_calls


def test__initialize_light_emission_configuration_with_invalid_wavelength(simulator_instance):

    # Mock calibration model responses
    def mock_get_parameter_value(param_name):
        if param_name == "flasher_type":
            return ILLUMINATOR
        if param_name == FLASHER_PHOTONS:
            return 5e6
        return None

    simulator_instance.calibration_model.get_parameter_value.side_effect = mock_get_parameter_value

    # Mock the get_parameter_value_with_unit to return allowed wavelengths
    allowed_wavelengths = [266 * u.nm, 355 * u.nm, 473 * u.nm, 532 * u.nm]
    simulator_instance.calibration_model.get_parameter_value_with_unit.return_value = (
        allowed_wavelengths
    )

    # Test with an invalid wavelength (400 nm - not in the allowed list)
    config = {"wavelength": 400.0 * u.nm}

    with pytest.raises(
        ValueError,
        match=r"Wavelength 400\.0 nm is not supported.*Allowed wavelengths are.*",
    ):
        simulator_instance._initialize_light_emission_configuration(config)


def test_get_available_wavelengths_from_config():
    # Setup mock calibration model
    mock_calibration_model = Mock()
    mock_calibration_model.get_parameter_value_with_unit.return_value = [
        266 * u.nm,
        355 * u.nm,
        473 * u.nm,
        532 * u.nm,
    ]

    # Config
    config = {
        "site": "North",
        "light_source": "ILLN-01",
        "model_version": "7.0.0",
    }

    # Patch both imports that happen inside the static method
    with (
        patch(
            "simtools.simtel.simulator_light_emission.CalibrationModel",
            return_value=mock_calibration_model,
        ) as mock_calibration_class,
        patch("simtools.simtel.simulator_light_emission.read_overwrite_model_parameter_dict"),
    ):
        # Call static method
        wavelengths = SimulatorLightEmission.get_available_wavelengths_from_config(config)

        # Verify it returns all 4 wavelengths
        assert len(wavelengths) == 4
        assert wavelengths[0] == 266 * u.nm
        assert wavelengths[1] == 355 * u.nm
        assert wavelengths[2] == 473 * u.nm
        assert wavelengths[3] == 532 * u.nm

        # Verify CalibrationModel was constructed correctly (no telescope/site models)
        mock_calibration_class.assert_called_once()
        call_kwargs = mock_calibration_class.call_args[1]
        assert call_kwargs["site"] == "North"
        assert call_kwargs["calibration_device_model_name"] == "ILLN-01"
        assert call_kwargs["model_version"] == "7.0.0"
        assert "temp_wavelength_query" in call_kwargs["label"]

        mock_calibration_model.get_parameter_value_with_unit.assert_called_once_with(
            "flasher_wavelength"
        )


def test_get_available_wavelengths_from_config_missing_keys():
    # Config missing required keys
    config_missing_site = {
        "light_source": "ILLN-01",
        "model_version": "7.0.0",
    }

    config_missing_light_source = {
        "site": "North",
        "model_version": "7.0.0",
    }

    config_missing_version = {
        "site": "North",
        "light_source": "ILLN-01",
    }

    # Should raise ValueError for each missing key
    with pytest.raises(ValueError, match="Missing required configuration keys"):
        SimulatorLightEmission.get_available_wavelengths_from_config(config_missing_site)

    with pytest.raises(ValueError, match="Missing required configuration keys"):
        SimulatorLightEmission.get_available_wavelengths_from_config(config_missing_light_source)

    with pytest.raises(ValueError, match="Missing required configuration keys"):
        SimulatorLightEmission.get_available_wavelengths_from_config(config_missing_version)


@pytest.mark.parametrize(FAILING_STAGE_PARAMETER, [EMISSION_STAGE, SIMTEL_STAGE])
def test_run_command_preserves_pipeline_failure(
    simulator_instance, tmp_test_directory, mocker, failing_stage
):
    iact_file = Path(tmp_test_directory) / PHOTON_FILE_NAME
    iact_file.write_bytes(b"photon stream")
    log_file = tmp_test_directory / "diagnostics.log.gz"
    simulator_instance.runner_service.get_file_name.return_value = iact_file
    failing_command = f"(echo diagnostic >&2; exit 7) 2>&1 | gzip > '{log_file}'"
    mocker.patch.object(
        get_light_source_writer(simulator_instance),
        MAKE_COMMAND_METHOD,
        return_value=failing_command if failing_stage == EMISSION_STAGE else "true",
    )
    mocker.patch.object(
        simulator_instance,
        "_make_simtel_script",
        return_value=failing_command if failing_stage == SIMTEL_STAGE else "true",
    )

    result = subprocess.run(
        ["bash", "-c", "".join(simulator_instance.make_run_command())],
        capture_output=True,
        check=False,
        timeout=10,
    )

    assert result.returncode == 7
    assert iact_file.read_bytes() == b"photon stream"
    with gzip.open(log_file, "rt", encoding=TEXT_ENCODING) as handle:
        assert handle.read() == "diagnostic\n"


@pytest.mark.parametrize("write_hdata", [False, True])
@pytest.mark.parametrize(FAILING_STAGE_PARAMETER, [None, EMISSION_STAGE, SIMTEL_STAGE])
@pytest.mark.usefixtures("telescope_writer")
def test_run_script_separates_diagnostics(
    simulator_instance, tmp_test_directory, mocker, failing_stage, write_hdata
):
    root = Path(tmp_test_directory) / "simulation with spaces"
    source = root / "LightEmission" / FLASHER_APPLICATION
    source.parent.mkdir(parents=True)
    simtel = root / "bin" / SIMTEL_STAGE
    simtel.parent.mkdir(parents=True)
    for stage, executable in ((EMISSION_STAGE, source), (SIMTEL_STAGE, simtel)):
        exit_code = 7 if stage == failing_stage else 0
        executable.write_text(
            f"#!/usr/bin/env bash\necho '{stage} stdout'\necho '{stage} stderr' >&2\n"
            f"exit {exit_code}\n",
            encoding=TEXT_ENCODING,
        )
        executable.chmod(0o755)

    file_names = {
        IACT_OUTPUT: root / PHOTON_FILE_NAME,
        "light_emission_log": root / "emission.log.gz",
        "light_emission_resources": root / "emission.resources.json",
        "sim_telarray_log": root / "simtel.log.gz",
        "sim_telarray_resources": root / "simtel.resources.json",
        SIMTEL_OUTPUT: root / "events.simtel.gz",
        "sim_telarray_histogram": root / "events.hdata.gz",
    }
    file_names[IACT_OUTPUT].write_bytes(b"photon stream")
    simulator_instance.runner_service.get_file_name.side_effect = lambda file_type: file_names[
        file_type
    ]
    simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}
    simulator_instance.telescope_model.config_file_directory = root
    simulator_instance.telescope_model.config_file_path = root / "telescope.cfg"
    simulator_instance.site_model.get_parameter_value_with_unit.return_value = 2200 * u.m
    simulator_instance.site_model.get_parameter_value.return_value = "transmission.dat"
    writer = get_light_source_writer(simulator_instance)
    mocker.patch.object(writer, "get_site_command", return_value=[])
    mocker.patch.object(writer, "get_light_source_command", return_value=[])
    mocker.patch.object(simulator_instance, TELESCOPE_POINTING_METHOD, return_value=(0, 0))
    simulator_instance.context = simulator_instance.context.replace(
        software=dataclasses.replace(
            simulator_instance.context.software,
            sim_telarray_root=root,
            sim_telarray_executable_name=SIMTEL_STAGE,
        )
    )
    mocker.patch(
        "simtools.simtel.simulator_light_emission.sim_telarray_env_as_string", return_value=""
    )

    simulator_instance.context = simulator_instance.context.replace(
        args={"write_hdata": write_hdata}
    )
    command = "".join(simulator_instance.make_run_command())
    histogram = file_names["sim_telarray_histogram"] if write_hdata else "/dev/null"
    assert f"histogram_file={histogram}" in command
    result = subprocess.run(
        ["bash", "-c", command],
        capture_output=True,
        check=False,
        timeout=20,
    )

    assert result.returncode == (7 if failing_stage else 0), result.stderr.decode()
    assert file_names[IACT_OUTPUT].exists() is (failing_stage is not None)
    for stage in (EMISSION_STAGE, SIMTEL_STAGE):
        stdout_file = root / f"{stage}.log.gz"
        stderr_file = root / f"{stage}.err.gz"
        if failing_stage == EMISSION_STAGE and stage == SIMTEL_STAGE:
            assert not stdout_file.exists()
            assert not stderr_file.exists()
            continue
        with gzip.open(stdout_file, "rt", encoding=TEXT_ENCODING) as handle:
            assert handle.read() == f"{stage} stdout\n"
        with gzip.open(stderr_file, "rt", encoding=TEXT_ENCODING) as handle:
            assert handle.read() == f"{stage} stderr\n"


@pytest.mark.parametrize(
    ("mirror_class", "flasher_z", "expected"),
    [
        (2, 310.84, True),  # Dual mirror, flasher above focal-surface vertex (258.88 cm).
        (2, 200.0, False),  # Dual mirror, flasher below the focal surface.
        (1, 310.84, False),  # Single mirror: side check does not apply.
    ],
)
def test_flasher_above_focal_surface(simulator_instance, mirror_class, flasher_z, expected):
    parameters = {
        "focal_length": 215.0 * u.cm,
        "focal_surface_parameters": [258.88, -0.00471698] * u.cm,
        "focus_offset": None,
    }
    simulator_instance.telescope_model.get_parameter_value.return_value = mirror_class
    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = parameters.get
    simulator_instance.calibration_model.get_parameter_value_with_unit.return_value = [
        0.0 * u.cm,
        0.0 * u.cm,
        flasher_z * u.cm,
        "primary_mirror_frame",
    ]

    assert simulator_instance.flasher_above_focal_surface() is expected


@pytest.mark.parametrize("position", [None, [0.0 * u.cm, 0.0 * u.cm]])
def test_flasher_above_focal_surface_requires_three_position_coordinates(
    simulator_instance, position
):
    simulator_instance.telescope_model.get_parameter_value.return_value = 2
    simulator_instance.calibration_model.get_parameter_value_with_unit.return_value = position

    with pytest.raises(ValueError, match="Flasher position must contain x, y, and z coordinates"):
        simulator_instance.flasher_above_focal_surface()


@pytest.fixture
def default_chain_simulator(simulator_instance, telescope_writer):
    simulator_instance.site_model.get_parameter_value_with_unit.return_value = 2156 * u.m
    simulator_instance.site_model.get_parameter_value.return_value = ATM_TRANS_DAT
    simulator_instance.telescope_model.config_file_directory = "/mock/config"
    simulator_instance.telescope_model.config_file_path = "/mock/config/telescope.cfg"
    simulator_instance.runner_service.get_file_name.side_effect = lambda file_type: Path(
        f"/out/{file_type}.dat"
    )
    return simulator_instance


def test_make_sim_telarray_command_defaults_equal_simtel_script(default_chain_simulator):
    simulator = default_chain_simulator
    simulator.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}
    assert simulator.make_sim_telarray_command() == simulator._make_simtel_script()
    assert "-C input_file=/out/iact_output.dat" in simulator.make_sim_telarray_command()


def test_make_sim_telarray_command_transmission_override(default_chain_simulator):
    simulator = default_chain_simulator
    simulator.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}
    command = simulator.make_sim_telarray_command(atmospheric_transmission="/zero/zero.dat")
    assert "-C atmospheric_transmission=/zero/zero.dat" in command


def test_make_sim_telarray_command_camera_transmission_unity(default_chain_simulator):
    simulator = default_chain_simulator
    simulator.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}
    command = simulator.make_sim_telarray_command(
        bypass=OpticsBypass(camera_transmission_unity=True)
    )
    assert "-C camera_transmission=1" in command
    assert "-C camera_transmission=1" not in simulator.make_sim_telarray_command()


def test_make_sim_telarray_command_input_and_bypass(default_chain_simulator):
    simulator = default_chain_simulator
    simulator.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}
    with patch.object(simulator, TELESCOPE_POINTING_METHOD, return_value=(20.0, 30.0)):
        command = simulator.make_sim_telarray_command(
            input_file="/in/photons.iact", bypass=OpticsBypass(level=0)
        )
        assert "-C input_file=/in/photons.iact" in command
        assert "Bypass_Optics" not in command
        assert "-C telescope_theta=20.0" in command
        command = simulator.make_sim_telarray_command(bypass=OpticsBypass(level=2))
    assert "-C Bypass_Optics=2" in command
    assert "-C telescope_theta=0.0" in command


def test_light_emission_command_and_check(default_chain_simulator):
    with patch.object(
        get_light_source_writer(default_chain_simulator), MAKE_COMMAND_METHOD, return_value="prog"
    ) as make_command:
        assert default_chain_simulator.light_emission_command() == "prog"
        make_command.assert_called_once_with(Path("/out/iact_output.dat"))
    assert default_chain_simulator.iact_file_check("/x.iact") == (
        "[ -s '/x.iact' ] || { echo 'LightEmission did not produce IACT file' >&2; exit 1; }"
    )


@pytest.mark.parametrize("write_hdata", [False, True])
def test_default_chain_script_text(default_chain_simulator, write_hdata):
    """The script of the default chain is fixed text (as written before simulation chains)."""
    default_chain_simulator.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}
    default_chain_simulator.context = default_chain_simulator.context.replace(
        args={"write_hdata": write_hdata}
    )
    with patch.object(
        get_light_source_writer(default_chain_simulator),
        MAKE_COMMAND_METHOD,
        return_value="light-emission-program",
    ):
        lines = default_chain_simulator.make_run_command()
    assert lines[:4] == [
        "#!/usr/bin/env bash\n",
        "set -e -o pipefail\n",
        "light-emission-program\n\n",
        (
            "[ -s '/out/iact_output.dat' ] || "
            "{ echo 'LightEmission did not produce IACT file' >&2; exit 1; }\n\n"
        ),
    ]
    histogram = "/out/sim_telarray_histogram.dat" if write_hdata else "/dev/null"
    assert lines[4].endswith(
        "-C telescope_theta=0.0 -C telescope_phi=0.0 -C Bypass_Optics=1 -C random_seed=11,13 "
        "-C power_law=2.68 -C input_file=/out/iact_output.dat "
        "-C output_file=/out/sim_telarray_output.dat "
        f"-C histogram_file={histogram}\n\n\n"
    )
    assert lines[5:] == ["rm -f '/out/iact_output.dat'\n\n"]


@pytest.mark.parametrize(
    ("light_config", "expected_settings"),
    [
        ({LIGHT_SOURCE_TYPE: FLAT_FIELDING}, NsbSettings(0.0, None, True)),
        (
            {
                LIGHT_SOURCE_TYPE: ILLUMINATOR,
                "nsb_scaling_factor": 2.0,
                "disable_nsb_autoscaling": True,
            },
            NsbSettings(20.0, 2.0, False),
        ),
    ],
)
def test_make_sim_telarray_command_writes_config_with_nsb_settings(
    default_chain_simulator, telescope_writer, light_config, expected_settings
):
    simulator = default_chain_simulator
    simulator.light_emission_config = light_config
    simulator.site_model.get_simulation_software_parameters.return_value = {
        "nsb_scaling_factor": {"value": 1.5}
    }
    with patch.object(simulator, TELESCOPE_POINTING_METHOD, return_value=(20.0, 30.0)):
        simulator.make_sim_telarray_command()

    assert telescope_writer.nsb_settings == expected_settings
    assert telescope_writer.nsb_site_manual == pytest.approx(1.5)
    # the rewritten configuration keeps the CTAO calibration metadata
    telescope_writer.write_sim_telarray_config_file.assert_called_once_with(
        additional_models=simulator.site_model, global_metadata=simulator.calibration_metadata
    )


@pytest.mark.parametrize(("light_source_type", "bypass"), [(FLAT_FIELDING, 1), (ILLUMINATOR, 0)])
def test_bypass_optics_follows_light_source_type(simulator_instance, light_source_type, bypass):
    simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: light_source_type}
    assert simulator_instance._bypass_optics() == bypass


@pytest.mark.parametrize("light_source_type", [FLAT_FIELDING, ILLUMINATOR])
def test_make_run_command_default_chain(default_chain_simulator, light_source_type):
    simulator = default_chain_simulator
    simulator.light_emission_config = {
        LIGHT_SOURCE_TYPE: light_source_type,
        "max_photoelectrons": 5000,
    }
    with (
        patch.object(get_light_source_writer(simulator), MAKE_COMMAND_METHOD) as make_command,
        patch.object(simulator, TELESCOPE_POINTING_METHOD, return_value=(20.0, 30.0)),
    ):
        make_command.side_effect = lambda output: f"light-emission-program {output}"
        lines = simulator.make_run_command()

    assert lines[:2] == ["#!/usr/bin/env bash\n", "set -e -o pipefail\n"]
    assert lines[2] == "light-emission-program /out/iact_output.dat\n\n"
    assert lines[3].startswith("[ -s '/out/iact_output.dat' ] || ")
    assert ("-C Bypass_Optics=1" in lines[4]) is (light_source_type == FLAT_FIELDING)
    assert lines[5] == "rm -f '/out/iact_output.dat'\n\n"


def test_prepare_run_uses_script_writer(simulator_instance, tmp_test_directory):
    script_file = tmp_test_directory / "chain.sh"
    simulator_instance.submission_files.get_file_name.return_value = script_file
    simulator_instance.runner_service.get_file_name.side_effect = lambda file_type: (
        tmp_test_directory / f"{file_type}.dat"
    )
    writer = Mock(
        side_effect=lambda simulation, path: Path(path).write_text(
            "#!/usr/bin/env bash\nstage-lines\n", encoding=TEXT_ENCODING
        )
    )
    with patch.object(simulator_instance, MAKE_RUN_COMMAND) as make_run_command:
        assert simulator_instance.prepare_run(script_writer=writer) == script_file

    writer.assert_called_once_with(simulator_instance, script_file)
    make_run_command.assert_not_called()
    assert script_file.read_text(encoding=TEXT_ENCODING) == ("#!/usr/bin/env bash\nstage-lines\n")


def test_simulate_executes_script_of_script_writer(simulator_instance, tmp_test_directory, mocker):
    script_file = tmp_test_directory / "chain.sh"
    simulator_instance.submission_files.get_file_name.side_effect = lambda file_type: (
        script_file if file_type == "sub_script" else tmp_test_directory / f"{file_type}.log"
    )
    simulator_instance.runner_service.get_file_name.side_effect = lambda file_type: (
        tmp_test_directory / f"{file_type}.dat"
    )
    writer = Mock(
        side_effect=lambda simulation, path: Path(path).write_text(
            "#!/usr/bin/env bash\n", encoding=TEXT_ENCODING
        )
    )
    run_command = mocker.patch("simtools.job_execution.execution.run_command")

    simulator_instance.simulate(script_writer=writer)

    writer.assert_called_once_with(simulator_instance, script_file)
    run_command.assert_called_once_with(
        script_file,
        stdout=tmp_test_directory / "sub_out.log",
        stderr=tmp_test_directory / "sub_err.log",
    )


def test_missing_flasher_model_reports_telescope_and_model_version():
    simulator = SimulatorLightEmission.__new__(SimulatorLightEmission)
    simulator.telescope = "SSTS-01"
    simulator.calibration_model = None
    with pytest.raises(ValueError, match=r"SSTS-01.*flat_fielding.*8\.0\.0.*calibration_devices"):
        simulator._initialize_light_emission_configuration(
            {"light_source_type": "flat_fielding", "model_version": "8.0.0"}
        )


def test_validate_light_source_camera_output(simulator_instance, tmp_test_directory):
    output = Path(tmp_test_directory) / "camera.simtel.zst"
    simulator_instance.runner_service.get_file_name.return_value = output
    output.write_bytes(b"events")
    with pytest.raises(ValueError, match="Invalid obdeect camera output"):
        simulator_instance.validate_simulations(
            ["obdeect_flasher", "obdeect_optics", "obdeect_camera:analog_step_ns=0.5"]
        )
    simulator_instance.runner_service.get_file_name.assert_called_with(
        file_type="obdeect_camera_events"
    )
    output.unlink()
    with pytest.raises(ValueError, match="produced no output file"):
        simulator_instance.validate_simulations(
            ["obdeect_flasher", "obdeect_optics", "obdeect_camera"]
        )


def test_validate_light_source_camera_output_rejects_wrong_telescope_mapping(
    simulator_instance, tmp_test_directory
):
    from obdeect.camera import _core

    from tests.unit_tests.builders.obdeect_camera import export_camera_model

    output = Path(tmp_test_directory) / "camera.simtel"
    writer = _core.EventioWriter(str(output))
    try:
        writer.write_run(
            11,
            0,
            "",
            "",
            {
                "telescopes": [{"telescope": 2, "x": 0.0, "y": 0.0, "z": 0.0}],
                "groups": [],
                "pointing_azimuth": 0.0,
                "pointing_zenith": 0.0,
            },
        )
        writer.write_telescope(export_camera_model(), 2)
    finally:
        writer.close()

    simulator_instance.runner_service.get_file_name.return_value = output
    with pytest.raises(ValueError, match=r"telescope IDs \[2\].*configured IDs \[1\]"):
        simulator_instance.validate_simulations(
            ["obdeect_flasher", "obdeect_optics", "obdeect_camera:analog_step_ns=0.5"]
        )


def test_light_emission_seeds_are_derived_from_base_seeds_and_run():
    args = {"instrument_seed": 11, "simulation_seed": 13}

    assert light_emission_seeds(args, 3) == (
        derive_seed(11, "light_emission:instrument", 3),
        derive_seed(13, "light_emission:simulation", 3),
    )


def test_light_emission_seeds_are_reproducible_for_same_base_and_run():
    args = {"instrument_seed": 11, "simulation_seed": 13}

    assert light_emission_seeds(args, 5) == light_emission_seeds(dict(args), 5)


def test_light_emission_seeds_differ_between_runs():
    args = {"instrument_seed": 11, "simulation_seed": 13}

    assert light_emission_seeds(args, 1) != light_emission_seeds(args, 2)


def test_light_emission_seeds_two_value_simulation_seed_sets_both_base_seeds():
    assert light_emission_seeds({"simulation_seed": [11, 13]}, 4) == light_emission_seeds(
        {"instrument_seed": 11, "simulation_seed": 13}, 4
    )


@pytest.mark.parametrize("simulation_seed", [[], [11, 13, 17]])
def test_light_emission_seeds_reject_seed_lists_of_other_lengths(simulation_seed):
    with pytest.raises(ValueError, match="simulation_seed must contain one value"):
        light_emission_seeds({"simulation_seed": simulation_seed}, 1)
