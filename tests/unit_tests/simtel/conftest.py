"""Shared physical setup (real models) for calibration simulation and format-writer tests."""

import logging

import pytest

from simtools.job_execution import runner_services
from simtools.model.calibration_model import CalibrationModel
from simtools.model.telescope_model import TelescopeModel
from simtools.simtel.light_emission_config_writer import LightEmissionConfigWriter
from simtools.simtel.simulator_light_emission import SimulatorLightEmission


@pytest.fixture
def light_emission_config():
    """Return a flasher configuration of the illuminator ILLN-01 observed by LSTN-01."""
    return {
        "site": "North",
        "model_version": "8.0.0",
        "telescope": "MSTS-01",
        "light_source": "ILLN-01",
        "light_source_type": "illuminator",
        "flasher_photons": 1000000,
        "number_of_events": 1,
    }


@pytest.fixture
def simulator_instance(run_context, model_repository, model_version, site_model_south):
    """Return a light-emission simulator with real calibration, telescope and site models."""
    config = {
        "site": "North",
        "model_version": model_version,
        "telescope": "MSTS-01",
        "light_source": "ILLN-01",
        "light_source_type": "illuminator",
        "flasher_photons": 1000000,
        "number_of_events": 1,
    }
    inst = SimulatorLightEmission.__new__(SimulatorLightEmission)
    inst.context = run_context
    inst.model_reader = model_repository
    inst.io_handler = run_context.paths
    inst.label = "test"
    inst._logger = logging.getLogger(__name__)
    inst._seed_pair = (11, 13)
    inst.output_directory = run_context.paths.get_output_directory("light_emission")
    inst.telescope = "MSTS-01"
    inst.telescope_model = TelescopeModel(
        site="South",
        telescope_name="MSTS-01",
        model_version=model_version,
        label="test-light-emission-telescope",
        model_reader=model_repository,
        context=run_context,
    )
    inst.site_model = site_model_south
    inst.calibration_metadata = {}
    inst.calibration_model = CalibrationModel(
        site="North",
        calibration_device_model_name="ILLN-01",
        model_version=model_version,
        label="test-light-emission",
        model_reader=model_repository,
        context=run_context,
    )
    inst.light_emission_config = config
    inst.runner_service = runner_services.RunnerServices(
        config, run_type="sub", label="test", context=run_context
    )
    inst.submission_files = inst.runner_service
    inst.configuration_writers = {}
    writer = LightEmissionConfigWriter(inst)
    writer._logger = inst._logger
    inst.configuration_writers = {"light_emission": writer}
    return inst
