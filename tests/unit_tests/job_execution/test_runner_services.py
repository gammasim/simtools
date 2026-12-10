#!/usr/bin/python3

import copy
import logging
import pathlib
from unittest import mock

import pytest

import simtools.job_execution.runner_services as runner_services
from simtools.utils.primary_particle import PrimaryParticle

logger = logging.getLogger()


CORSIKA = "corsika"
SIM_TELARRAY = "sim_telarray"


@pytest.fixture
def runner_service(corsika_stage_mock_array_model):
    """Runner services object for corsika."""
    _runner_service = runner_services.RunnerServices(
        config=corsika_stage_mock_array_model.corsika_config,
        label="test-corsika-runner",
        run_type=CORSIKA,
        context=corsika_stage_mock_array_model.context,
    )
    _runner_service.load_data_directory()
    return _runner_service


@pytest.fixture
def runner_service_mock_array_model(corsika_stage_mock_array_model):
    """Runner services object for corsika."""
    _runner_service = runner_services.RunnerServices(
        config=corsika_stage_mock_array_model.corsika_config,
        label="test-corsika-runner",
        run_type=CORSIKA,
        context=corsika_stage_mock_array_model.context,
    )
    _runner_service.load_data_directory()
    return _runner_service


@pytest.fixture
def runner_service_config_only(corsika_config_mock_array_model):
    """Runner services object with simplified config."""
    return runner_services.RunnerServices(
        config=corsika_config_mock_array_model,
        label="test-corsika-runner",
        run_type=CORSIKA,
        context=corsika_config_mock_array_model.context,
    )


@pytest.fixture
def runner_service_pedestals(corsika_config_mock_array_model):
    """Runner services object with simplified config."""
    corsika_config_pedestals = copy.deepcopy(corsika_config_mock_array_model)
    corsika_config_pedestals.run_mode = "pedestals"
    return runner_services.RunnerServices(
        config=corsika_config_pedestals,
        label="test-pedestals-runner",
        run_type="pedestals",
        context=corsika_config_mock_array_model.context,
    )


@pytest.fixture
def runner_service_config_only_diffuse_gamma(corsika_config_mock_array_model):
    """Runner services object with simplified config."""
    corsika_config_mock_array_model.primary_particle = {
        "primary_id_type": "common_name",
        "primary": "gamma",
    }

    return runner_services.RunnerServices(
        config=corsika_config_mock_array_model,
        label="test-corsika-runner",
        run_type=CORSIKA,
        context=corsika_config_mock_array_model.context,
    )


@pytest.fixture
def file_base_name(model_version):
    """Base name for simulation test file."""
    return (
        f"proton_run000001_za20deg_azm000deg_South_test_layout_{model_version}_test-corsika-runner"
    )


def test_get_file_basename(runner_service, file_base_name, model_version):
    assert runner_service._get_file_basename(1) == file_base_name
    _runner_service_copy = copy.deepcopy(runner_service)
    _runner_service_copy.label = ""
    assert _runner_service_copy._get_file_basename(1) == (
        f"proton_run000001_za20deg_azm000deg_South_test_layout_{model_version}"
    )

    _runner_service_copy.config.primary_particle = None
    assert _runner_service_copy._get_file_basename(1) == (
        f"run000001_za20deg_azm000deg_South_test_layout_{model_version}"
    )

    _runner_service_copy.config.primary_particle = PrimaryParticle("common_name", "gamma")
    _runner_service_copy.config.viewcone_max = 5
    assert _runner_service_copy._get_file_basename(1) == (
        f"gamma_diffuse_run000001_za20deg_azm000deg_South_test_layout_{model_version}"
    )


def test_get_file_basename_calibration_mode(runner_service_pedestals, model_version):
    basename_pedestals = runner_service_pedestals._get_file_basename(1)
    expected_basename = (
        f"pedestals_run000001_za20deg_azm000deg_South_test_layout_"
        f"{model_version}_test-pedestals-runner"
    )
    assert basename_pedestals == expected_basename

    _runner_service_copy = copy.deepcopy(runner_service_pedestals)
    _runner_service_copy.label = ""
    basename_pedestals_no_label = _runner_service_copy._get_file_basename(1)
    expected_basename_no_label = (
        f"pedestals_run000001_za20deg_azm000deg_South_test_layout_{model_version}"
    )
    assert basename_pedestals_no_label == expected_basename_no_label


def test_get_file_basename_flasher_dc(runner_service_pedestals, model_version):
    runner_service_pedestals.config.run_mode = "pedestals_flasher_dc"
    assert runner_service_pedestals._get_file_basename(1) == (
        f"flasher_dc_run000001_za20deg_azm000deg_South_test_layout_"
        f"{model_version}_test-pedestals-runner"
    )


def test_get_file_name(runner_service):
    assert isinstance(runner_service.get_file_name("corsika_log", run_number=1), pathlib.Path)
    assert isinstance(runner_service.get_file_name("corsika_input", run_number=1), pathlib.Path)
    assert isinstance(runner_service.get_file_name("corsika_output", run_number=1), pathlib.Path)

    with pytest.raises(ValueError, match=r"Unknown file type: foobar"):
        runner_service.get_file_name("foobar", run_number=1)


def test_get_file_name_warns_for_dirac_filename_limit(runner_service, caplog):
    with caplog.at_level(logging.WARNING):
        runner_service.label = "x" * 120
        runner_service.get_file_name("sim_telarray_event_data", run_number=1)

    assert "Generated sim_telarray_event_data file name exceeds DIRAC filename limit" in caplog.text


def test_get_file_name_does_not_count_run_directory_for_dirac_filename_limit(
    runner_service, caplog
):
    with caplog.at_level(logging.WARNING):
        runner_service.label = "x" * 36
        output_file = runner_service.get_file_name("sim_telarray_event_data", run_number=1)

    assert len(output_file.name) <= 128
    assert len(f"{output_file.parent.name}/{output_file.name}") > 128
    assert "exceeds DIRAC filename limit" not in caplog.text


def test_get_file_name_no_dirac_filename_limit_warning(runner_service, caplog):
    with caplog.at_level(logging.WARNING):
        runner_service.get_file_name("sim_telarray_event_data", run_number=1)

    assert "exceeds DIRAC filename limit" not in caplog.text


def test_warn_if_file_name_exceeds_dirac_limit_no_warning(caplog):
    with caplog.at_level(logging.WARNING):
        runner_services.warn_if_file_name_exceeds_dirac_limit("x" * 128, "sim_telarray_event_data")

    assert "exceeds DIRAC filename limit" not in caplog.text


def test_warn_if_file_name_exceeds_dirac_limit_warning(caplog):
    with caplog.at_level(logging.WARNING):
        runner_services.warn_if_file_name_exceeds_dirac_limit("x" * 129, "sim_telarray_event_data")

    assert "Generated sim_telarray_event_data file name exceeds DIRAC filename limit" in caplog.text


def test_get_run_number_string(runner_service_config_only):
    run_directory = runner_service_config_only._get_run_number_string(1)
    assert run_directory == "run000001"
    run_directory = runner_service_config_only._get_run_number_string(123456)
    assert run_directory == "run123456"
    with pytest.raises(
        ValueError, match=r"Invalid type of run number \(1234567\) - it must be an uint < 1000000."
    ):
        runner_service_config_only._get_run_number_string(1234567)

    assert runner_service_config_only._get_run_number_string(None) == ""


def test_get_resources(runner_service_mock_array_model):
    resources = runner_service_mock_array_model.get_resources(runtime=12.5)
    assert isinstance(resources, dict)
    assert "runtime" in resources
    assert resources["runtime"] == pytest.approx(12.5)
    # NSHOW from corsika_config_data fixture
    assert resources["n_events"] == 100

    runner_service_mock_array_model.config = None
    resources = runner_service_mock_array_model.get_resources(runtime=12.5)
    assert resources["runtime"] == pytest.approx(12.5)


def test_validate_corsika_run_number():
    assert runner_services.validate_corsika_run_number(1)
    assert runner_services.validate_corsika_run_number(123456)
    with pytest.raises(ValueError, match=r"^could not convert string to float"):
        runner_services.validate_corsika_run_number("test")
    invalid_run_number = r"^Invalid type of run number"
    with pytest.raises(ValueError, match=invalid_run_number):
        runner_services.validate_corsika_run_number(1.5)
    with pytest.raises(ValueError, match=invalid_run_number):
        runner_services.validate_corsika_run_number(-1)
    with pytest.raises(ValueError, match=invalid_run_number):
        runner_services.validate_corsika_run_number(123456789)


def test__get_file_basename(runner_service_config_only):
    runner_service_config_only.config = None
    with pytest.raises(ValueError, match=r"Invalid configuration type: <class 'NoneType'>"):
        runner_service_config_only._get_file_basename(run_number=1)


def test_get_file_base_name_from_core_config_full(run_context):
    config = {
        "run_mode": "test_mode",
        "run_number": 5,
        "zenith_angle": 20.3,
        "azimuth_angle": 45.7,
        "site": "South",
        "layout": "test_layout",
        "model_version": "1.0.0",
    }
    runner_service = runner_services.RunnerServices(
        config=config,
        label="test-label",
        run_type=CORSIKA,
        context=run_context,
    )
    basename = runner_service._get_file_base_name_from_core_config()
    assert basename == "test_mode_run000005_za20deg_azm046deg_South_test_layout_1.0.0_test-label"


def test_get_file_base_name_from_core_config_minimal(run_context):
    config = {
        "run_mode": "test_mode",
        "model_version": "1.0.0",
    }
    runner_service = runner_services.RunnerServices(
        config=config,
        label=None,
        run_type=CORSIKA,
        context=run_context,
    )
    basename = runner_service._get_file_base_name_from_core_config()
    assert basename == "test_mode_1.0.0"


def test_get_file_base_name_from_core_config_illuminator_with_light_source(run_context):
    config = {
        "run_mode": "illuminator",
        "light_source": "ILLN-01",
        "site": "North",
        "model_version": "7.0.0",
    }
    runner_service = runner_services.RunnerServices(
        config=config,
        label="simulate_illuminator_MSTN-04",
        run_type=SIM_TELARRAY,
        context=run_context,
    )

    basename = runner_service._get_file_base_name_from_core_config()
    assert basename == "illuminator_North_ILLN-01_7.0.0_simulate_illuminator_MSTN-04"


def test_get_file_basename_direct_injection_telescopes(
    corsika_config_mock_array_model, model_version
):
    config = copy.deepcopy(corsika_config_mock_array_model)
    config.run_mode = "direct_injection"
    array_model = mock.MagicMock()
    array_model.site = "South"
    array_model.layout_name = None
    array_model.model_version = model_version
    array_model.telescope_models = {"LSTS-01": object(), "MSTS-05": object()}
    runner_service = runner_services.RunnerServices(
        config=config,
        label="flasher",
        run_type=SIM_TELARRAY,
        array_model=array_model,
        context=corsika_config_mock_array_model.context,
    )
    basename = runner_service._get_file_basename(1)

    assert "South_LSTS-01_MSTS-05_" + model_version in basename


def test_get_file_basename_direct_injection_layout_has_no_telescope_names(
    corsika_config_mock_array_model, model_version
):
    config = copy.deepcopy(corsika_config_mock_array_model)
    config.run_mode = "direct_injection"
    array_model = mock.MagicMock()
    array_model.site = "South"
    array_model.layout_name = "test_layout"
    array_model.model_version = model_version
    array_model.telescope_models = {"LSTS-01": object()}
    runner_service = runner_services.RunnerServices(
        config=config,
        label="flasher",
        run_type=SIM_TELARRAY,
        array_model=array_model,
        context=corsika_config_mock_array_model.context,
    )
    basename = runner_service._get_file_basename(1)

    assert "LSTS-01" not in basename


@pytest.mark.parametrize("prefix", [CORSIKA, SIM_TELARRAY, "light_emission"])
def test_stderr_file_matches_stdout_name(runner_service, prefix):
    stdout_file = runner_service.get_file_name(f"{prefix}_log", run_number=1)
    stderr_file = runner_service.get_file_name(f"{prefix}_err", run_number=1)
    assert stderr_file == stdout_file.with_name(
        stdout_file.name.removesuffix(".log.gz") + ".err.gz"
    )


def test_get_stage_file_name(runner_service):
    log = runner_service.get_file_name("stage_log", run_number=1)

    stage_log = runner_service.get_stage_file_name("obdeect_optics", "stage_log", run_number=1)

    assert stage_log.parent == log.parent
    assert stage_log.name == log.name.removesuffix(".log") + ".obdeect_optics.log"
    stream = runner_service.get_stage_file_name("obdeect_atmosphere", "photon_stream", run_number=2)
    assert stream.name.endswith(".obdeect_atmosphere.pst")
