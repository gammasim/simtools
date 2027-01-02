"""Shared physical setup for calibration simulation and format-writer tests."""

from unittest.mock import Mock

import pytest

from simtools.simtel.light_emission_config_writer import LightEmissionConfigWriter
from simtools.simtel.simulator_light_emission import SimulatorLightEmission


@pytest.fixture
def simulator_instance(run_context):
    """Create a fresh mock SimulatorLightEmission instance for each test."""
    inst = SimulatorLightEmission.__new__(SimulatorLightEmission)
    # Create fresh mocks for each test to avoid cross-test contamination
    inst.calibration_model = Mock()
    inst.calibration_model.parameters = {}
    inst.context = run_context
    inst.model_reader = inst.context.model_reader
    inst.telescope_model = Mock()
    inst.site_model = Mock()
    inst.light_emission_config = {}
    inst.submission_files = Mock()
    inst.output_directory = "/test/output"
    inst._logger = Mock()
    inst.runner_service = Mock()
    inst.io_handler = inst.context.paths
    inst.label = "test"
    inst._seed_pair = (11, 13)
    return inst


@pytest.fixture
def light_emission_writer(simulator_instance):
    """LightEmission configuration writer of the simulation."""
    writer = LightEmissionConfigWriter(simulator_instance)
    writer._logger = simulator_instance._logger
    return writer
