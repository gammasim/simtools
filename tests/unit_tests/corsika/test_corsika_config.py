#!/usr/bin/python3

import copy
import io
import logging
import math
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
from astropy import units as u

from simtools.corsika.corsika_config import CorsikaConfig
from simtools.runtime.context import RunContext
from simtools.utils.run_seeds import RunSeeds, record_derived_seeds

logger = logging.getLogger()

CORSIKA_CONFIG_MODE_PARAMETER = "simtools.corsika.corsika_config.ModelParameter"
MUON_PLUS_PARTICLE = "muon+"
PROTON_PARTICLE = "proton"
G_CM2 = "g/cm2"

_BASE_CORSIKA_ARGS = {
    "correct_for_b_field_alignment": False,
    "azimuth_angle": 0 * u.deg,
    "zenith_angle": 20 * u.deg,
    "event_number_first_shower": 1,
    "showers_per_run": 100,
    "energy_range": (10 * u.GeV, 10 * u.TeV),
    "view_cone": (0 * u.deg, 0 * u.deg),
    "core_scatter": (10, 1400 * u.m),
    "primary": "proton",
    "primary_id_type": "common_name",
    "eslope": -2,
}


def create_mock_array_model(mocker, geomag_rotation=0):
    """Helper function to create a mock array model with site model."""
    mock_array_model = mocker.MagicMock()
    mock_site_model = mocker.MagicMock()
    mock_site_model.get_parameter_value.side_effect = lambda x: {
        "geomag_rotation": geomag_rotation,
        "corsika_observation_level": 2200.0,
    }.get(x, geomag_rotation)
    mock_array_model.site_model = mock_site_model
    mock_array_model.context = RunContext.from_arguments({})
    return mock_array_model


@pytest.fixture
def get_standard_corsika_parameters():
    """Helper function to return standard CORSIKA configuration parameters."""
    return {
        "corsika_iact_max_bunches": {"value": 1000000, "unit": None},
        "corsika_cherenkov_photon_bunch_size": {"value": 5.0, "unit": None},
        "corsika_cherenkov_photon_wavelength_range": {"value": [240.0, 1000.0], "unit": "nm"},
        "corsika_first_interaction_height": {"value": 0.0, "unit": "cm"},
        "corsika_particle_kinetic_energy_cutoff": {
            "value": [0.3, 0.1, 0.020, 0.020],
            "unit": "GeV",
        },
        "corsika_longitudinal_shower_development": {"value": 20.0, "unit": G_CM2},
        "corsika_iact_split_auto": {"value": 15000000, "unit": None},
        "corsika_starting_grammage": {"value": 0.0, "unit": G_CM2},
        "corsika_iact_io_buffer": {"value": 800, "unit": "MB"},
    }


@pytest.fixture
def corsika_config_no_array_model(mocker, run_context):
    """Fixture for corsika config with no array model."""

    mock_array_model = create_mock_array_model(mocker)

    modified_data = dict(_BASE_CORSIKA_ARGS)

    return CorsikaConfig(
        array_model=mock_array_model,
        run_number=1,
        label="test-corsika-config",
        context=run_context.replace(args=modified_data),
    )


@pytest.fixture
def get_standard_corsika_parameters_muon_grammage(get_standard_corsika_parameters):
    """Fixture for CORSIKA configuration parameters with muon grammage."""
    params = get_standard_corsika_parameters.copy()
    params["corsika_starting_grammage"] = {
        "value": [
            {
                "primary_particle": MUON_PLUS_PARTICLE,
                "value": 10.0,
            },
            {
                "primary_particle": "default",
                "value": 0.0,
            },
        ],
        "unit": G_CM2,
    }
    return params


@pytest.fixture
def get_standard_corsika_parameters_teltype_grammage(get_standard_corsika_parameters):
    """Fixture for CORSIKA configuration parameters with muon grammage."""
    params = get_standard_corsika_parameters.copy()
    params["corsika_starting_grammage"] = {
        "value": [
            {
                "instrument": "LSTS-design",
                "primary_particle": MUON_PLUS_PARTICLE,
                "value": 10.0,
            },
            {
                "instrument": "LSTS-design",
                "primary_particle": "default",
                "value": 3.0,  # default values are set to non-standard values for testing
            },
            {
                "instrument": "SSTS-design",
                "primary_particle": MUON_PLUS_PARTICLE,
                "value": 50.0,
            },
            {
                "instrument": "SSTS-design",
                "primary_particle": "default",
                "value": 2.0,  # default values are set to non-standard values for testing
            },
        ],
        "unit": G_CM2,
    }
    return params


def test_fill_corsika_configuration(corsika_config_mock_array_model, mocker, run_context):
    mock_array_model = create_mock_array_model(mocker)

    args_dict = dict(_BASE_CORSIKA_ARGS)

    config_none_args = CorsikaConfig(
        array_model=mock_array_model,
        label="test-corsika-config",
        run_number=11,
        context=run_context.replace(args=args_dict),
    )
    assert isinstance(config_none_args.config, dict)
    assert "USER_INPUT" in config_none_args.config

    assert corsika_config_mock_array_model.get_config_parameter("NSHOW") == 100
    assert corsika_config_mock_array_model.get_config_parameter("THETAP") == [20, 20]
    assert corsika_config_mock_array_model.get_config_parameter("ERANGE") == pytest.approx(
        [10.0, 10000.0]
    )
    # Testing conversion between AZM (sim_telarray) and PHIP (corsika)
    assert corsika_config_mock_array_model.get_config_parameter("PHIP") == pytest.approx(
        [175.467, 175.467]
    )
    assert corsika_config_mock_array_model.get_config_parameter("CSCAT") == pytest.approx(
        [10, 140000.0, 0]
    )

    assert corsika_config_mock_array_model.get_config_parameter("CERSIZ") == pytest.approx(5.0)
    assert corsika_config_mock_array_model.get_config_parameter("MAX_BUNCHES") == 1000000
    assert corsika_config_mock_array_model.get_config_parameter("ECUTS") == "0.3 0.1 0.02 0.02"

    for key in [
        "USER_INPUT",
        "INTERACTION_FLAGS",
        "CHERENKOV_EMISSION_PARAMETERS",
        "DEBUGGING_OUTPUT_PARAMETERS",
        "IACT_PARAMETERS",
    ]:
        assert key in corsika_config_mock_array_model.config


def test_fill_corsika_configuration_model_version(
    corsika_config_mock_array_model, get_standard_corsika_parameters, run_context
):
    corsika_config_mock_array_model.context = corsika_config_mock_array_model.context.replace(
        model_reader=run_context.model_reader
    )
    corsika_config_mock_array_model.array_model.site_model.get_simulation_software_parameters.return_value = get_standard_corsika_parameters
    args_dict = {
        "model_version": ["5.0.0", "6.0.0"],
        "azimuth_angle": 0 * u.deg,
        "zenith_angle": 20 * u.deg,
        "event_number_first_shower": 1,
        "showers_per_run": 100,
        "eslope": 2.0,
        "energy_range": [10 * u.GeV, 10000 * u.GeV],
        "view_cone": [0 * u.deg, 0 * u.deg],
        "core_scatter": [10, 140000 * u.cm],
        "correct_for_b_field_alignment": True,
    }

    config = corsika_config_mock_array_model._fill_corsika_configuration(args_dict)

    corsika_config_mock_array_model.array_model.site_model.get_simulation_software_parameters.assert_called_with(
        "corsika"
    )
    assert isinstance(config, dict)
    assert "USER_INPUT" in config


def test_corsika_configuration_custom_hadronic_transition_energy(
    corsika_config_mock_array_model, get_standard_corsika_parameters, mocker
):
    corsika_config_mock_array_model.context = corsika_config_mock_array_model.context.replace(
        args={"corsika_hadronic_transition_energy": 120 * u.GeV}
    )

    parameters = corsika_config_mock_array_model._corsika_configuration_interaction_flags(
        get_standard_corsika_parameters
    )

    assert parameters["HILOW"] == [120.0]


def test_corsika_configuration_without_first_interaction_height(
    corsika_config_mock_array_model, get_standard_corsika_parameters
):
    """Test interaction flags with a model that deprecated FIXHEI."""
    parameters_from_repository = get_standard_corsika_parameters.copy()
    del parameters_from_repository["corsika_first_interaction_height"]

    interaction_flags = corsika_config_mock_array_model._corsika_configuration_interaction_flags(
        parameters_from_repository
    )

    assert "FIXHEI" not in interaction_flags
    assert interaction_flags["FIXCHI"] == ["0.0"]


def test_primary_particle(corsika_config_mock_array_model):
    assert corsika_config_mock_array_model.primary_particle.name == "proton"


def test_to_corsika_phi(corsika_config_mock_array_model):
    test_cases = [
        # input_angle, with_correction, expected_result
        (0.0, False, 180.0),
        (360.0, False, 180.0),
        (450.0, False, 90.0),
        (180.0, False, 0.0),
        (-180.0, False, 0.0),
        (45.7, False, 134.3),
        (135.3, False, 44.7),
        (225.5, False, 314.5),
        (315.8, False, 224.2),
        (0.0, True, 175.467),
        (360.0, True, 175.467),
        (450.0, True, 85.467),
        (180.0, True, 355.467),
        (-180.0, True, 355.467),
        (67.5, True, 107.967),
        (247.3, True, 288.167),
    ]

    for input_angle, with_correction, expected_result in test_cases:
        assert corsika_config_mock_array_model._to_corsika_phi(
            input_angle, correct_for_geomagnetic_field_alignment=with_correction
        ) == pytest.approx(expected_result, abs=1e-3)

    # The formula is self-inverse: applying it twice returns the original value.
    for input_angle, with_correction, expected_result in test_cases:
        # Normalise with % 360 to handle the floating-point edge case where a
        # tiny negative intermediate value maps to approx 360 instead of approx 0.
        assert corsika_config_mock_array_model._to_corsika_phi(
            expected_result,
            correct_for_geomagnetic_field_alignment=with_correction,
        ) % 360 == pytest.approx(input_angle % 360, abs=1e-3)


def test_get_config_parameter(corsika_config_mock_array_model):
    cc = corsika_config_mock_array_model
    cc.config["RUNNR"] = [42]
    assert cc.get_config_parameter("RUNNR") == 42
    assert isinstance(cc.get_config_parameter("NSHOW"), int)
    assert isinstance(cc.get_config_parameter("THETAP"), list)
    with pytest.raises(
        KeyError, match="Parameter not_really_a_parameter is not a CORSIKA config parameter"
    ):
        cc.get_config_parameter("not_really_a_parameter")


def test_get_top_level_run_parameters(corsika_config_mock_array_model):
    corsika_config_mock_array_model.config["RUNNR"] = [42]
    assert corsika_config_mock_array_model._get_top_level_run_parameters() == {
        "RUNNR": [42],
        "USER": [corsika_config_mock_array_model.context.activity.user],
        "HOST": [corsika_config_mock_array_model.context.activity.hostname],
    }


def test_get_text_single_line(corsika_config_mock_array_model):
    assert (
        corsika_config_mock_array_model._get_text_single_line({"EVTNR": [1], "RUNNR": [10]})
        == "EVTNR 1 \nRUNNR 10 \n"
    )
    assert (
        corsika_config_mock_array_model._get_text_single_line(
            {"SPLIT_AUTO": ["15M"], "IO_BUFFER": ["800MB"], "MAX_BUNCHES": ["1000000"]}, "IACT "
        )
        == "IACT SPLIT_AUTO 15M \nIACT IO_BUFFER 800MB \nIACT MAX_BUNCHES 1000000 \n"
    )


def test_generate_corsika_input_file(corsika_config_mock_array_model, tmp_path):
    logger.info("test_generate_corsika_input_file")
    input_file = tmp_path / "test_corsika.input"
    output_file = tmp_path / "test_corsika.corsika.zst"
    corsika_config_mock_array_model.config["RUNNR"] = [42]
    corsika_config_mock_array_model.generate_corsika_input_file(
        use_multipipe=False,
        input_file=input_file,
        output_file=output_file,
    )
    assert input_file.exists()
    with open(input_file) as f:
        input_file_text = f.read()
        assert "RUNNR 42 " in input_file_text
        assert f"USER {corsika_config_mock_array_model.context.activity.user} " in input_file_text
        assert (
            f"HOST {corsika_config_mock_array_model.context.activity.hostname} " in input_file_text
        )
        assert "TELFIL |" not in input_file_text


def test_generate_corsika_input_file_multipipe(corsika_config_mock_array_model, tmp_path):
    logger.info("test_generate_corsika_input_file")
    input_file = tmp_path / "test_corsika.input"
    output_file = tmp_path / "test_corsika.corsika.zst"
    corsika_config_mock_array_model.generate_corsika_input_file(
        use_multipipe=True,
        input_file=input_file,
        output_file=output_file,
    )
    assert input_file.exists()
    with open(input_file) as f:
        assert "TELFIL |" in f.read()


def test_write_seeds_use_test_seeds(corsika_config_mock_array_model):
    mock_file = Mock()
    corsika_config_mock_array_model.run_number = 10
    corsika_config_mock_array_model.config = {"USER_INPUT": {"PRMPAR": [14]}}
    expected_seeds = [534, 220, 1104, 382]
    corsika_config_mock_array_model.context = corsika_config_mock_array_model.context.replace(
        args={**dict(corsika_config_mock_array_model.context.args), "corsika_seeds": expected_seeds}
    )
    with patch("io.open", return_value=mock_file):
        corsika_config_mock_array_model._write_seeds(mock_file)
    assert mock_file.write.call_count == 4

    expected_calls = [_call.args[0] for _call in mock_file.write.call_args_list]
    for _call, seed in zip(expected_calls, expected_seeds):
        assert _call == f"SEED {seed} 0 0\n"


def test_get_corsika_telescope_list(corsika_config_mock_array_model):
    # Create mock telescopes
    mock_telescope1 = MagicMock()
    mock_telescope1.get_parameter_value_with_unit.side_effect = lambda x: {
        "array_element_position_ground": [100 * u.cm, 200 * u.cm, 0 * u.cm],
        "telescope_sphere_radius": 10 * u.cm,
    }[x]

    mock_telescope2 = MagicMock()
    mock_telescope2.get_parameter_value_with_unit.side_effect = lambda x: {
        "array_element_position_ground": [300 * u.cm, 400 * u.cm, 0 * u.cm],
        "telescope_sphere_radius": 10 * u.cm,
    }[x]

    # Mock array_model with telescope_models
    mock_array_model = MagicMock()
    mock_array_model.telescope_models = {"LSTS-01": mock_telescope1, "LSTS-02": mock_telescope2}
    corsika_config_mock_array_model.array_model = mock_array_model

    telescope_list_str = corsika_config_mock_array_model.get_corsika_telescope_list()
    assert "TELESCOPE" in telescope_list_str
    assert "LSTS-01" in telescope_list_str
    assert "LSTS-02" in telescope_list_str
    assert "100.000" in telescope_list_str  # x position of first telescope
    assert "300.000" in telescope_list_str  # x position of second telescope


def test_assert_corsika_configurations_match_failure(corsika_config_mock_array_model):
    with patch(CORSIKA_CONFIG_MODE_PARAMETER) as mock_model_parameter:
        mock_params_1 = Mock()
        mock_params_1.get_simulation_software_parameters.return_value = {
            "param1": {"value": 10},
            "param2": {"value": 20},
        }
        mock_params_2 = Mock()
        mock_params_2.get_simulation_software_parameters.return_value = {
            "param1": {"value": 10},
            "param2": {"value": 30},  # Mismatch here
        }
        mock_model_parameter.side_effect = [mock_params_1, mock_params_2]

        with pytest.raises(ValueError, match="CORSIKA parameter 'param2' differs"):
            corsika_config_mock_array_model.assert_corsika_configurations_match(
                model_versions=["5.0.0", "6.0.0"]
            )


def test_get_matching_grammage_values(corsika_config_mock_array_model):
    # Test case 1: Direct match for particle and instrument
    configs = [
        {"instrument": "LSTS-design", "primary_particle": PROTON_PARTICLE, "value": 10.0},
        {"instrument": "SSTS-design", "primary_particle": "default", "value": 5.0},
    ]
    tel_types = {"LSTS-design"}
    assert corsika_config_mock_array_model._get_matching_grammage_values(
        configs, tel_types, PROTON_PARTICLE
    ) == pytest.approx([10.0])

    # Test case 2: No direct match, fallback to default
    configs = [
        {"instrument": "LSTS-design", "primary_particle": MUON_PLUS_PARTICLE, "value": 10.0},
        {"instrument": "LSTS-design", "primary_particle": "default", "value": 5.0},
    ]
    tel_types = {"LSTS-design"}
    assert corsika_config_mock_array_model._get_matching_grammage_values(
        configs, tel_types, PROTON_PARTICLE
    ) == pytest.approx([5.0])

    # Test case 3: Multiple matching values
    configs = [
        {"instrument": "LSTS-design", "primary_particle": PROTON_PARTICLE, "value": 10.0},
        {"instrument": None, "primary_particle": PROTON_PARTICLE, "value": 15.0},
    ]
    tel_types = {"LSTS-design"}
    assert corsika_config_mock_array_model._get_matching_grammage_values(
        configs, tel_types, PROTON_PARTICLE
    ) == pytest.approx([10.0, 15.0])

    # Test case 4: Empty config list
    assert (
        corsika_config_mock_array_model._get_matching_grammage_values(
            [], {"LSTS-design"}, PROTON_PARTICLE
        )
        == []
    )

    # Test case 5: No matches and no defaults
    configs = [
        {"instrument": "LSTS-design", "primary_particle": MUON_PLUS_PARTICLE, "value": 10.0},
        {"instrument": "SSTS-design", "primary_particle": MUON_PLUS_PARTICLE, "value": 15.0},
    ]
    tel_types = {"MSTS-design"}
    assert (
        corsika_config_mock_array_model._get_matching_grammage_values(
            configs, tel_types, PROTON_PARTICLE
        )
        == []
    )


def test_use_curved_atmosphere(corsika_config_mock_array_model):
    corsika_config_mock_array_model.use_curved_atmosphere = {
        "curved_atmosphere_min_zenith_angle": 90 * u.deg,
        "zenith_angle": 95 * u.deg,
    }
    assert corsika_config_mock_array_model.use_curved_atmosphere

    corsika_config_mock_array_model.use_curved_atmosphere = {
        "curved_atmosphere_min_zenith_angle": 90 * u.deg,
        "zenith_angle": 85 * u.deg,
    }
    assert not corsika_config_mock_array_model.use_curved_atmosphere

    corsika_config_mock_array_model.use_curved_atmosphere = {
        "curved_atmosphere_min_zenith_angle": 90 * u.deg,
        "zenith_angle": 90 * u.deg,
    }
    assert corsika_config_mock_array_model.use_curved_atmosphere

    corsika_config_mock_array_model.use_curved_atmosphere = None
    assert not corsika_config_mock_array_model.use_curved_atmosphere

    corsika_config_mock_array_model.use_curved_atmosphere = False
    assert not corsika_config_mock_array_model.use_curved_atmosphere

    corsika_config_mock_array_model.use_curved_atmosphere = True
    assert corsika_config_mock_array_model.use_curved_atmosphere


def test_corsika_configuration_from_corsika_file(corsika_config_mock_array_model, mocker, tmp_path):
    # Direct dict-based headers (simpler than list->dict mapping).
    run_header_dict = {
        "n_showers": 100,
        "energy_spectrum_slope": -2.0,
        "energy_min": 10.0,
        "energy_max": 1000.0,
        "x_scatter": 1400.0,  # cm
        "y_scatter": 0.0,  # cm
        "n_observation_levels": 1,
        "observation_height": [220000.0],  # in cm (2200.0 m)
    }
    event_header_dict = {
        "event_number": None,
        "particle_id": 14,
        "theta_min": 20.0,
        "theta_max": 20.0,
        "phi_min": 180.0,
        "phi_max": 180.0,
        "angle_array_x_magnetic_north": 0.0,
        "viewcone_inner_angle": 0.0,
        "viewcone_outer_angle": 10.0,
        "n_reuse": 10,
        "reuse_x": [1400.0] * 20,  # core offsets of the reuses, not the scatter range
        "reuse_y": [0.0] * 20,
    }

    mock_get_headers = mocker.patch(
        "simtools.sim_events.file_info.get_corsika_run_and_event_headers",
        return_value=(run_header_dict, event_header_dict),
    )

    test_file = tmp_path / "test.corsika"
    test_file.touch()

    config = corsika_config_mock_array_model._corsika_configuration_from_corsika_file(test_file)

    mock_get_headers.assert_called_once_with(test_file)
    assert config["NSHOW"] == [100]
    assert config["PRMPAR"] == [14]
    assert config["ESLOPE"] == pytest.approx([-2.0])
    assert config["ERANGE"] == pytest.approx([10.0, 1000.0])
    assert config["THETAP"] == pytest.approx([20.0, 20.0])
    assert config["PHIP"] == pytest.approx([180.0, 180.0])
    assert config["VIEWCONE"] == pytest.approx([0.0, 10.0])
    assert config["CSCAT"] == pytest.approx([10, 1400.0, 0.0])


def test_corsika_configuration_for_dummy_simulations(corsika_config_no_array_model):
    args_dict = {
        "zenith_angle": 30 * u.deg,
        "azimuth_angle": 45 * u.deg,
        "correct_for_b_field_alignment": False,
    }

    config = corsika_config_no_array_model._corsika_configuration_for_dummy_simulations(args_dict)

    assert isinstance(config, dict)
    assert config["EVTNR"] == [1]
    assert config["NSHOW"] == [1]
    assert config["PRMPAR"] == [1]
    assert config["ESLOPE"] == pytest.approx([-2.0])
    assert config["ERANGE"] == pytest.approx([0.1, 0.1])
    assert config["THETAP"] == pytest.approx([30.0, 30.0])
    assert config["PHIP"] == pytest.approx([135.0, 135.0])
    assert config["VIEWCONE"] == pytest.approx([0.0, 0.0])
    assert config["CSCAT"] == pytest.approx([1, 0.0, 10.0])


def test_fill_corsika_configuration_variations(
    corsika_config_no_array_model,
    corsika_config_mock_array_model,
    mocker,
    tmp_path,
    get_standard_corsika_parameters,
):
    # Test None args_dict
    config = corsika_config_no_array_model._fill_corsika_configuration(None)
    assert config == {}

    # Test dummy simulations
    args_dict = {
        "zenith_angle": 20 * u.deg,
        "azimuth_angle": 0 * u.deg,
        "correct_for_b_field_alignment": False,
    }
    corsika_config_no_array_model.run_mode = "pedestals_dark"
    config = corsika_config_no_array_model._fill_corsika_configuration(args_dict)
    assert "USER_INPUT" in config
    assert config["USER_INPUT"]["NSHOW"] == [1]
    assert config["USER_INPUT"]["PRMPAR"] == [1]

    corsika_config_mock_array_model.array_model.site_model.get_simulation_software_parameters.return_value = get_standard_corsika_parameters
    result = corsika_config_mock_array_model._fill_corsika_configuration_from_repository(["5.0.0"])
    assert all(
        key in result
        for key in [
            "INTERACTION_FLAGS",
            "CHERENKOV_EMISSION_PARAMETERS",
            "DEBUGGING_OUTPUT_PARAMETERS",
            "IACT_PARAMETERS",
        ]
    )


def test_corsika_file_initialization(mocker, tmp_path, run_context):
    mock_array_model = create_mock_array_model(mocker)

    test_cases = [
        {
            "args": {
                "corsika_file": tmp_path / "test.corsika",
                "curved_atmosphere_min_zenith_angle": 85.0 * u.deg,
            },
            "expected": {"zenith": 30, "azimuth": 90, "curved_atm": 85.0},
        },
        {
            "args": {
                "corsika_file": str(tmp_path / "dummy.corsika"),
                "correct_for_b_field_alignment": False,
                "curved_atmosphere_min_zenith_angle": 80 * u.deg,
            },
            "expected": {"zenith": 30, "azimuth": 90, "curved_atm": 80.0},
        },
    ]

    for case in test_cases:
        with patch(
            "simtools.sim_events.file_info.get_corsika_run_and_event_headers"
        ) as mock_headers:
            run_header_dict = {
                "n_showers": 100,
                "energy_spectrum_slope": None,
                "energy_min": None,
                "energy_max": None,
                "x_scatter": 1400.0,
                "y_scatter": 0.0,
                "n_observation_levels": 1,
                "observation_height": [220000.0],  # in cm (2200.0 m)
            }
            event_header_dict = {
                "event_number": None,
                "particle_id": 14,
                "theta_min": 30.0,
                "theta_max": 30.0,
                "phi_min": 90.0,
                "phi_max": 90.0,
                "angle_array_x_magnetic_north": 0.0,
                "viewcone_inner_angle": None,
                "viewcone_outer_angle": None,
                "n_reuse": None,
                "reuse_x": None,
                "reuse_y": None,
            }
            mock_headers.return_value = (run_header_dict, event_header_dict)

            config = CorsikaConfig(
                array_model=mock_array_model,
                label="test",
                run_number=1,
                context=run_context.replace(args=case["args"]),
            )

            assert config.zenith_angle == case["expected"]["zenith"]
            assert config.azimuth_angle == case["expected"]["azimuth"]
            assert config.curved_atmosphere_min_zenith_angle == pytest.approx(
                case["expected"]["curved_atm"]
            )


def test_zenith_azimuth_float_precision(mocker, run_context):
    """Test that zenith and azimuth angles are stored with two decimal places (not as integers)."""
    mock_array_model = create_mock_array_model(mocker)

    config = CorsikaConfig(
        array_model=mock_array_model,
        label="test",
        run_number=1,
        context=run_context.replace(
            args={
                **_BASE_CORSIKA_ARGS,
                "zenith_angle": 20.567 * u.deg,
                "azimuth_angle": 45.123 * u.deg,
            },
        ),
    )
    assert config.zenith_angle == pytest.approx(20.57, abs=1e-9)
    assert config.azimuth_angle == pytest.approx(45.12, abs=1e-9)
    assert isinstance(config.zenith_angle, float)
    assert isinstance(config.azimuth_angle, float)


def test_check_altitude_and_site(corsika_config_mock_array_model):
    corsika_config_mock_array_model._check_altitude_and_site(220000.0)

    with pytest.raises(ValueError, match="Observatory altitude does not match"):
        corsika_config_mock_array_model._check_altitude_and_site(300000.0)


def test_get_starting_grammage_value_list_empty(corsika_config_mock_array_model):
    result = corsika_config_mock_array_model._get_starting_grammage_value([])
    assert result == 0


@pytest.mark.parametrize("seeds", [[1, 2, 3], [1, 2, 3, 4, 5]])
def test_write_seeds_invalid_seed_count_wrong(corsika_config_mock_array_model, seeds):
    mock_file = Mock()
    corsika_config_mock_array_model.run_number = 10
    corsika_config_mock_array_model.config = {"USER_INPUT": {"PRMPAR": [14]}}
    corsika_config_mock_array_model.context = corsika_config_mock_array_model.context.replace(
        args={**dict(corsika_config_mock_array_model.context.args), "corsika_seeds": seeds}
    )

    with patch("io.open", return_value=mock_file):
        with pytest.raises(ValueError, match="Exactly 4 CORSIKA seeds must be provided"):
            corsika_config_mock_array_model._write_seeds(mock_file)


def _seed_values(config):
    buffer = io.StringIO()
    config._write_seeds(buffer)
    return [line.split()[1] for line in buffer.getvalue().splitlines()]


def test_write_seeds_are_derived_from_base_seed_and_run_number(corsika_config_mock_array_model):
    config = corsika_config_mock_array_model
    config.array_model.run_seeds = RunSeeds(11, 22)
    config.run_number = 3
    first = _seed_values(config)

    assert len(first) == 4
    assert first == _seed_values(config)
    config.run_number = 4
    assert _seed_values(config) != first


def test_write_seeds_records_the_seeds_written_to_the_input_card(corsika_config_mock_array_model):
    config = corsika_config_mock_array_model
    config.array_model.run_seeds = RunSeeds(11, 22)
    config.run_number = 3
    with record_derived_seeds() as derived:
        written = _seed_values(config)

    assert [derived[f"corsika{index}"] for index in range(4)] == [int(seed) for seed in written]


def test_write_seeds_records_configured_corsika_seeds(corsika_config_mock_array_model):
    """Seeds given with corsika_seeds are recorded like derived seeds."""
    config = corsika_config_mock_array_model
    config.context = config.context.replace(
        args={**dict(config.context.args), "corsika_seeds": [534, 220, 1104, 382]}
    )
    with record_derived_seeds() as derived:
        written = _seed_values(config)

    assert written == ["534", "220", "1104", "382"]
    assert [derived[f"corsika{index}"] for index in range(4)] == [534, 220, 1104, 382]


def test_write_seeds_random_generation(corsika_config_mock_array_model):
    """Test that _write_seeds generates random seeds when none are provided."""
    mock_file = Mock()
    corsika_config_mock_array_model.run_number = 10
    corsika_config_mock_array_model.config = {"USER_INPUT": {"PRMPAR": [14]}}

    with patch("io.open", return_value=mock_file):
        corsika_config_mock_array_model._write_seeds(mock_file)

    assert mock_file.write.call_count == 4
    expected_calls = [_call.args[0] for _call in mock_file.write.call_args_list]
    for _call in expected_calls:
        assert _call.startswith("SEED ")
        assert _call.endswith(" 0 0\n")
        seed_value = int(_call.split()[1])
        assert 0 < seed_value < 900_000_000


def test_epos_flags(corsika_config_mock_array_model, mocker):
    """Test EPOS interaction model flags generation."""
    mocker.patch.object(
        corsika_config_mock_array_model,
        "interaction_table_path",
        "/path/to/corsika/epos",
    )

    epos_flags = corsika_config_mock_array_model._epos_flags()

    assert isinstance(epos_flags, dict)
    assert "EPOPAR fname pathnx" in epos_flags
    assert epos_flags["EPOPAR fname pathnx"] == ["/path/to/corsika/epos/"]

    for epos_file in ["inics", "iniev", "inirj", "initl"]:
        key = f"EPOPAR fname {epos_file}"
        assert key in epos_flags
        assert epos_flags[key] == [f"/path/to/corsika/epos/epos.{epos_file}"]
    assert epos_flags["EPOPAR fname hpf"] == ["/path/to/corsika/epos/tables.dat"]


def test_epos_flags_with_different_paths(corsika_config_mock_array_model, mocker):
    """Test EPOS flags with different interaction table paths."""
    mocker.patch.object(
        corsika_config_mock_array_model,
        "interaction_table_path",
        "/custom/tables",
    )

    epos_flags = corsika_config_mock_array_model._epos_flags()

    assert epos_flags["EPOPAR fname pathnx"] == ["/custom/tables/"]
    assert epos_flags["EPOPAR fname inics"] == ["/custom/tables/epos.inics"]
    assert epos_flags["EPOPAR fname check"] == ["none"]


def test_corsika_configuration_interaction_flags_with_epos(
    corsika_config_mock_array_model, get_standard_corsika_parameters, mocker
):
    """Test interaction flags generation includes EPOS parameters."""

    interaction_flags = corsika_config_mock_array_model._corsika_configuration_interaction_flags(
        get_standard_corsika_parameters
    )

    assert isinstance(interaction_flags, dict)
    assert "EPOPAR fname pathnx" in interaction_flags
    assert any("EPOPAR fname" in key for key in interaction_flags.keys())


def test_corsika_telescope_ids_start_at_zero():
    from simtools.corsika.corsika_config import corsika_telescope_ids

    assert corsika_telescope_ids({"LSTN-01": None, "LSTN-02": None, "MSTN-01": None}) == {
        "LSTN-01": 0,
        "LSTN-02": 1,
        "MSTN-01": 2,
    }


def test_corsika_card_matches_previous_parameter_formatting(
    corsika_config_mock_array_model, tmp_test_directory
):
    """Check that schema-selected formatters preserve the generated card bytes."""
    config = corsika_config_mock_array_model
    config.context.args["corsika_seeds"] = [11, 22, 33, 44]
    input_path = Path(tmp_test_directory) / "new.input"
    old_input_path = Path(tmp_test_directory) / "old.input"
    output_path = Path("events.dat")
    config.generate_corsika_input_file(False, input_path, output_path)

    previous = copy.deepcopy(config.config)
    repository = config.array_model.site_model.get_simulation_software_parameters("corsika")
    interaction = previous["INTERACTION_FLAGS"]
    first_height = repository["corsika_first_interaction_height"]
    interaction["FIXHEI"] = [
        f"{first_height['value'] * u.Unit(first_height['unit']).to('cm'):.2f}",
        "0",
    ]
    starting = repository["corsika_starting_grammage"]
    interaction["FIXCHI"] = [
        str(
            config._get_starting_grammage_value(starting["value"])
            * u.Unit(starting["unit"]).to("g/cm2")
        )
    ]
    cutoffs = repository["corsika_particle_kinetic_energy_cutoff"]
    values = cutoffs["value"]
    interaction["ECUTS"] = [
        " ".join(str(value * u.Unit(cutoffs["unit"]).to("GeV")) for value in values)
    ]
    longitudinal = repository["corsika_longitudinal_shower_development"]
    interaction["LONGI"] = [
        "T",
        f"{longitudinal['value'] * u.Unit(longitudinal['unit']).to('g/cm2')}",
        "F",
        "F",
    ]
    wavelength = repository["corsika_cherenkov_photon_wavelength_range"]
    previous["CHERENKOV_EMISSION_PARAMETERS"]["CWAVLG"] = [
        f"{value * u.Unit(wavelength['unit']).to('nm')}" for value in wavelength["value"]
    ]
    buffer = repository["corsika_iact_io_buffer"]
    buffer_value = buffer["value"] * u.Unit(buffer["unit"]).to("Mbyte")
    previous["IACT_PARAMETERS"]["IO_BUFFER"] = [
        f"{int(buffer_value)}MB"
        if buffer_value.is_integer()
        else str(int(buffer["value"] * u.Unit(buffer["unit"]).to("byte")))
    ]

    config.config = previous
    config.generate_corsika_input_file(False, old_input_path, output_path)
    assert input_path.read_bytes() == old_input_path.read_bytes()


def _off_axis_config(mocker, run_context, **kwargs):
    return CorsikaConfig(
        array_model=create_mock_array_model(mocker),
        label="test",
        run_number=1,
        context=run_context.replace(args={**_BASE_CORSIKA_ARGS, **kwargs}),
    )


def test_source_offset_zero_is_on_axis(mocker, run_context):
    reference = _off_axis_config(mocker, run_context)
    config = _off_axis_config(
        mocker, run_context, source_offset=0.0 * u.deg, source_position_angle=75.0 * u.deg
    )
    assert config.get_config_parameter("THETAP") == reference.get_config_parameter("THETAP")
    assert config.get_config_parameter("PHIP") == reference.get_config_parameter("PHIP")


def test_source_offset_moves_primary_direction_not_pointing(mocker, run_context):
    config = _off_axis_config(
        mocker,
        run_context,
        source_offset=2.0 * u.deg,
        source_position_angle=0.0 * u.deg,
        azimuth_angle=90.0 * u.deg,
    )
    # pointing (used by sim_telarray and the IACT environment) is unchanged
    assert config.zenith_angle == pytest.approx(20.0)
    assert config.azimuth_angle == pytest.approx(90.0)
    # source towards increasing altitude: zenith decreases by the offset, azimuth stays
    assert config.get_config_parameter("THETAP") == pytest.approx([18.0, 18.0])
    # CORSIKA phi for geographic azimuth 90 deg (no geomagnetic correction)
    assert config.get_config_parameter("PHIP") == pytest.approx([90.0, 90.0])


def test_source_offset_file_name_angles_follow_pointing(mocker, run_context):
    config = _off_axis_config(
        mocker,
        run_context,
        source_offset=1.5 * u.deg,
        source_position_angle=135.0 * u.deg,
        azimuth_angle=180.0 * u.deg,
    )
    parameters = config.simulation_parameters
    assert math.isclose(config.get_config_parameter("THETAP")[0], 21.086, abs_tol=0.001)
    assert math.isclose(parameters.zenith_min, 20.0, abs_tol=1e-9)
    assert math.isclose(parameters.zenith_angle, 20.0, abs_tol=1e-9)
    assert math.isclose(parameters.azimuth_angle, 180.0, abs_tol=1e-9)


def test_source_offset_towards_east(mocker, run_context):
    config = _off_axis_config(
        mocker,
        run_context,
        source_offset=1.0 * u.deg,
        source_position_angle=90.0 * u.deg,
        azimuth_angle=0.0 * u.deg,
    )
    # increasing geographic azimuth means decreasing CORSIKA phi (starting at 180 deg)
    phi = config.get_config_parameter("PHIP")[0]
    assert phi < 180.0
    assert phi == pytest.approx(180.0 - 1.0 / 0.342, abs=0.05)


@pytest.mark.parametrize(("number", "valid"), [(0, False), (1, True), (100, True), (101, False)])
def test_core_scatter_number_limits(mocker, run_context, number, valid):
    kwargs = {"core_scatter": (number, 1000 * u.m)}
    if valid:
        config = _off_axis_config(mocker, run_context, **kwargs)
        assert config.get_config_parameter("CSCAT")[0] == number
    else:
        with pytest.raises(ValueError, match=rf"between 1 and 100; got {number}\."):
            _off_axis_config(mocker, run_context, **kwargs)


def test_source_offset_with_view_cone_raises(mocker, run_context):
    with pytest.raises(ValueError, match="point-source"):
        _off_axis_config(
            mocker,
            run_context,
            source_offset=1.0 * u.deg,
            view_cone=(0 * u.deg, 5 * u.deg),
        )


def _corsika_file_config(
    mocker,
    run_context,
    theta,
    phi_min,
    phi_max,
    curved_min_angle=60 * u.deg,
    repository_parameters=None,
    theta_max=None,
    file_rotation=0.0,
    site_rotation=0.0,
):
    """Create CorsikaConfig from a CORSIKA file with given event header angles.

    With repository_parameters, the site model provides these CORSIKA parameters and the
    configuration is filled from the model repository (model version 6.0.0).
    """
    run_header = {
        "n_showers": 10,
        "energy_spectrum_slope": None,
        "energy_min": None,
        "energy_max": None,
        "x_scatter": 1400.0,
        "y_scatter": 0.0,
        "n_observation_levels": 1,
        "observation_height": [220000.0],
    }
    event_header = {
        "event_number": None,
        "particle_id": 14,
        "theta_min": theta,
        "theta_max": theta if theta_max is None else theta_max,
        "phi_min": phi_min,
        "phi_max": phi_max,
        "angle_array_x_magnetic_north": math.radians(file_rotation),
        "viewcone_inner_angle": None,
        "viewcone_outer_angle": None,
        "n_reuse": None,
        "reuse_x": None,
        "reuse_y": None,
    }
    array_model = create_mock_array_model(mocker, geomag_rotation=site_rotation)
    args = {
        "corsika_file": "test.corsika",
        "correct_for_b_field_alignment": False,
        "curved_atmosphere_min_zenith_angle": curved_min_angle,
    }
    if repository_parameters is not None:
        array_model.site_model.get_simulation_software_parameters.return_value = (
            repository_parameters
        )
        args["model_version"] = ["6.0.0"]
    with patch(
        "simtools.sim_events.file_info.get_corsika_run_and_event_headers",
        return_value=(run_header, event_header),
    ):
        return CorsikaConfig(
            array_model=array_model,
            label="test",
            run_number=1,
            context=run_context.replace(args=args),
        )


def test_corsika_file_zenith_selects_curved_atmosphere(mocker, run_context):
    """Curved-atmosphere decision uses the zenith angle of the CORSIKA file."""
    config = _corsika_file_config(mocker, run_context, theta=70.0, phi_min=90.0, phi_max=90.0)

    assert config.zenith_angle == pytest.approx(70.0)
    assert config.use_curved_atmosphere


def test_corsika_file_name_zenith_is_lower_bound_of_file_range(mocker, run_context):
    """File names of runs reading a CORSIKA file use the lower zenith bound of the file."""
    config = _corsika_file_config(
        mocker, run_context, theta=20.0, theta_max=40.0, phi_min=90.0, phi_max=90.0
    )

    assert math.isclose(config.zenith_angle, 30.0, abs_tol=1e-9)
    assert math.isclose(config.simulation_parameters.zenith_min, 20.0, abs_tol=1e-9)


def test_corsika_file_flat_atmosphere_below_threshold(mocker, run_context):
    """Zenith from CORSIKA file below the curved-atmosphere threshold gives flat atmosphere."""
    config = _corsika_file_config(mocker, run_context, theta=30.0, phi_min=90.0, phi_max=90.0)

    assert not config.use_curved_atmosphere


def test_corsika_file_azimuth_is_midpoint_of_ordered_range(mocker, run_context):
    """CORSIKA stores PHIP as (low, high); 10..350 deg is centred on 180 deg, not on 0 deg."""
    wide = _corsika_file_config(mocker, run_context, theta=20.0, phi_min=10.0, phi_max=350.0)
    centre = _corsika_file_config(mocker, run_context, theta=20.0, phi_min=180.0, phi_max=180.0)

    assert wide.azimuth_angle == pytest.approx(centre.azimuth_angle)


@pytest.mark.parametrize(
    ("file_rotation", "site_rotation", "expected_azimuth"),
    [(-4.0, -4.0, 116.0), (-4.0, -5.0, 116.0), (0.0, -5.0, 120.0)],
)
def test_corsika_file_azimuth_uses_rotation_of_file(
    mocker, run_context, file_rotation, site_rotation, expected_azimuth
):
    """The azimuth follows from the rotation stored in the file, not from the site model."""
    config = _corsika_file_config(
        mocker,
        run_context,
        theta=20.0,
        phi_min=60.0,
        phi_max=60.0,
        file_rotation=file_rotation,
        site_rotation=site_rotation,
    )

    assert config.azimuth_angle == pytest.approx(expected_azimuth)


def test_corsika_file_tstart_follows_file_zenith(
    mocker, run_context, get_standard_corsika_parameters
):
    """TSTART (flat atmosphere) is set from the zenith angle of the CORSIKA file."""
    flat = _corsika_file_config(
        mocker,
        run_context,
        theta=30.0,
        phi_min=90.0,
        phi_max=90.0,
        repository_parameters=get_standard_corsika_parameters,
    )
    curved = _corsika_file_config(
        mocker,
        run_context,
        theta=70.0,
        phi_min=90.0,
        phi_max=90.0,
        repository_parameters=get_standard_corsika_parameters,
    )

    assert flat.config["INTERACTION_FLAGS"]["TSTART"] == ["T"]
    assert "TSTART" not in curved.config["INTERACTION_FLAGS"]
    assert "ECUTS" in curved.config["INTERACTION_FLAGS"]


def test_source_offset_zenith_selects_curved_atmosphere(mocker, run_context):
    """The displaced primary zenith (66 deg), not the pointing (64 deg), selects the atmosphere."""
    config = _off_axis_config(
        mocker,
        run_context,
        zenith_angle=64.0 * u.deg,
        source_offset=2.0 * u.deg,
        source_position_angle=180.0 * u.deg,
        curved_atmosphere_min_zenith_angle=65.0 * u.deg,
    )

    assert config.get_config_parameter("THETAP") == pytest.approx([66.0, 66.0])
    assert config.zenith_angle == pytest.approx(64.0)
    assert config.use_curved_atmosphere
    assert config.simulation_parameters.use_curved_atmosphere


def test_corsika_file_with_source_offset_raises(mocker, run_context):
    with pytest.raises(ValueError, match="not supported with --corsika_file"):
        CorsikaConfig(
            array_model=create_mock_array_model(mocker),
            label="test",
            run_number=1,
            context=run_context.replace(
                args={"corsika_file": "test.corsika", "source_offset": 2.0 * u.deg}
            ),
        )
