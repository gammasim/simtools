#!/usr/bin/python3

import math
import re
from pathlib import Path
from unittest.mock import ANY, Mock, patch

import astropy.units as u
import numpy as np
import pytest

from simtools.io.output_paths import OutputPaths
from simtools.job_execution.runner_services import RunnerBase
from simtools.simtel.simtel_runner import SimtelRunner
from simtools.simtel.simulator_light_emission import (
    LIGHT_SOURCE_POSITION,
    SimulatorLightEmission,
    light_emission_seeds,
)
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


def test_missing_flasher_model_reports_telescope_and_model_version():
    simulator = SimulatorLightEmission.__new__(SimulatorLightEmission)
    simulator.telescope = "SSTS-01"
    simulator.calibration_model = None
    with pytest.raises(ValueError, match=r"SSTS-01.*flat_fielding.*8\.0\.0.*calibration_devices"):
        simulator._initialize_light_emission_configuration(
            {"light_source_type": "flat_fielding", "model_version": "8.0.0"}
        )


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


def _telescope_at(simulator, position, offsets=(0.0, 0.0)):
    parameters = {
        "array_element_position_ground": [coord * u.m for coord in position],
        AXES_OFFSETS: [offset * u.m for offset in offsets],
    }
    simulator.telescope_model.get_parameter_value_with_unit.side_effect = parameters.get


def test_telescope_pointing(simulator_instance):
    simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}
    assert simulator_instance.telescope_pointing() == (0.0, 0.0)

    # a light source at a configured position keeps the vertical telescope pointing
    simulator_instance.light_emission_config = {
        LIGHT_SOURCE_TYPE: ILLUMINATOR,
        LIGHT_SOURCE_POSITION: [1.0 * u.m, 2.0 * u.m, 3.0 * u.m],
    }
    assert simulator_instance.telescope_pointing() == (0.0, 0.0)
    simulator_instance._logger.info.assert_called_with(
        "Using fixed (vertical up) telescope pointing."
    )

    # an illuminator of the model: the telescope points to the illuminator on a 10 m tower
    simulator_instance.light_emission_config = {LIGHT_SOURCE_TYPE: ILLUMINATOR}
    simulator_instance.calibration_model.get_parameter_value_with_unit.side_effect = [
        [0.0 * u.m, 0.0 * u.m, 0.0 * u.m],
        10.0 * u.m,
    ]
    _telescope_at(simulator_instance, (10.0, 0.0, 0.0))
    theta, phi = simulator_instance.telescope_pointing()
    assert theta == pytest.approx(45.0, abs=0.1)
    assert phi == pytest.approx(180.0, abs=0.1)


def test_get_illuminator_pointing_vector(simulator_instance):
    simulator_instance.light_emission_config = {"light_source_pointing": [0.0, 0.0, -1.0]}
    assert simulator_instance.get_illuminator_pointing_vector() == [0.0, 0.0, -1.0]

    simulator_instance.light_emission_config = {}
    _telescope_at(simulator_instance, (10.0, 0.0, 10.0))
    pointing = simulator_instance.get_illuminator_pointing_vector([0.0, 0.0, 0.0])
    assert pointing == np.round(np.array([10.0, 0.0, 10.0]) / np.hypot(10.0, 10.0), 6).tolist()


def test_write_telescope_position_file(simulator_instance, tmp_test_directory):
    parameters = {
        "array_element_position_ground": [1.0 * u.m, 2.0 * u.m, 3.0 * u.m],
        AXES_OFFSETS: [0.0 * u.m, 0.0 * u.m],
        TELESCOPE_SPHERE_RADIUS: 15.0 * u.m,
    }
    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = parameters.get
    simulator_instance.context.paths.output_path["default"] = Path(tmp_test_directory)
    simulator_instance.light_emission_config = {"telescope": "MSTS-04", "light_source": "ILLS-02"}

    result = simulator_instance.write_telescope_position_file(
        illuminator_position=[0.0, 0.0, 1000.0]
    )

    assert result.parent == Path(tmp_test_directory) / "light_emission"
    assert re.fullmatch(
        r"telescope_position_MSTS-04_ILLS-02_nowavelength_[0-9a-f]{16}\.dat", result.name
    )
    assert result.read_text(encoding=TEXT_ENCODING) == "100.0 200.0 300.0 1500.0\n"


def test_write_telescope_position_file_unique_per_wavelength(
    simulator_instance, tmp_test_directory
):
    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = {
        "array_element_position_ground": [1.0 * u.m, 2.0 * u.m, 3.0 * u.m],
        AXES_OFFSETS: [0.0 * u.m, 0.0 * u.m],
        TELESCOPE_SPHERE_RADIUS: 10.0 * u.cm,
    }.get
    simulator_instance.context.paths.output_path["default"] = Path(tmp_test_directory)

    paths = []
    for wavelength in (405, 450) * u.nm:
        simulator_instance.light_emission_config = {
            "telescope": "LSTN-01",
            "light_source": "ff-1m",
            "wavelength": wavelength,
        }
        paths.append(simulator_instance.write_telescope_position_file([0.0, 0.0, 1.0] * u.m))

    assert paths[0] != paths[1]
    assert paths[0].read_text(encoding=TEXT_ENCODING) == "100.0 200.0 300.0 10.0\n"
    assert paths[1].read_text(encoding=TEXT_ENCODING) == "100.0 200.0 300.0 10.0\n"


def test_illuminator_position_in_cm_and_m_give_same_geometry(
    simulator_instance, tmp_test_directory
):
    simulator_instance.context.paths.output_path["default"] = Path(tmp_test_directory)
    simulator_instance.light_emission_config = {"telescope": "MSTS-04", "light_source": "ILLS-02"}
    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = {
        "array_element_position_ground": [10.0, 20.0, 5.0] * u.m,
        AXES_OFFSETS: [1.0, 0.5] * u.m,
        TELESCOPE_SPHERE_RADIUS: 10.0 * u.m,
    }.get
    in_m = [300.0, 500.0, 50.0] * u.m
    in_cm = [30000.0, 50000.0, 5000.0] * u.cm

    assert simulator_instance.get_illuminator_pointing_vector(in_cm) == pytest.approx(
        simulator_instance.get_illuminator_pointing_vector(in_m)
    )
    assert simulator_instance.write_telescope_position_file(in_cm).read_text(
        encoding=TEXT_ENCODING
    ) == simulator_instance.write_telescope_position_file(in_m).read_text(encoding=TEXT_ENCODING)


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


def test_telescope_position_file_for_artificial_setup_is_at_origin(
    simulator_instance, tmp_test_directory
):
    _telescope_at(simulator_instance, (10.0, 20.0, 30.0))
    parameters = {
        "array_element_position_ground": [10.0 * u.m, 20.0 * u.m, 30.0 * u.m],
        AXES_OFFSETS: [0.0 * u.m, 0.0 * u.m],
        TELESCOPE_SPHERE_RADIUS: 15.0 * u.m,
    }
    simulator_instance.telescope_model.get_parameter_value_with_unit.side_effect = parameters.get
    simulator_instance.context.paths.output_path["default"] = Path(tmp_test_directory)
    simulator_instance.light_emission_config = {
        LIGHT_SOURCE_POSITION: [0.0 * u.m, 0.0 * u.m, 1000.0 * u.m],
        "light_source_pointing": [0.0, 0.0, -1.0],
    }

    position_file = simulator_instance.write_telescope_position_file()

    assert position_file.read_text(encoding=TEXT_ENCODING) == "0.0 0.0 0.0 1500.0\n"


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
