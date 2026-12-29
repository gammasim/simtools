"""Fixtures of the runner tests."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import astropy.units as u
import pytest
from astropy.table import QTable

from simtools.model.array_model import ArrayModel
from simtools.simtel.light_emission_config_writer import LightEmissionConfigWriter
from simtools.simtel.simulator_light_emission import SimulatorLightEmission


@pytest.fixture
def light_simulation(run_context, tmp_test_directory, monkeypatch):
    """Light-emission simulation of a flasher at one telescope, with mocked models."""
    simulation = SimulatorLightEmission.__new__(SimulatorLightEmission)
    simulation.context = run_context
    simulation.telescope = "MSTN-04"
    simulation.label = "test"
    simulation._logger = Mock()
    simulation._seed_pair = (11, 13)
    simulation.telescope_model = Mock(
        config_file_directory="/mock/config",
        config_file_path="/mock/config/telescope.cfg",
        model_version="6.0.2",
    )
    simulation.telescope_model.get_parameter_value.return_value = 0  # single mirror
    simulation.telescope_model.configuration_writers = {"sim_telarray": Mock()}
    simulation.site_model = Mock(site="North", parameters={})
    simulation.site_model.get_simulation_software_parameters.return_value = {}
    simulation.site_model.get_parameter_value_with_unit.return_value = 2156 * u.m
    simulation.site_model.get_parameter_value.return_value = "atm_trans.dat"
    simulation.calibration_model = Mock()
    simulation.calibration_model.name = "MSFx-FlashCam"
    simulation.light_emission_config = {
        "light_source_type": "flat_fielding",
        "run_number": 3,
        "max_photoelectrons": 1000,
    }
    simulation.runner_service = Mock()
    simulation.runner_service.get_file_name.side_effect = lambda file_type, run_number=None: (
        Path(tmp_test_directory) / f"{file_type}.dat"
    )
    simulation.runner_service.get_stage_file_name.side_effect = (
        lambda stage, file_type, run_number=None: (
            Path(tmp_test_directory) / f"run.{stage}.{file_type}"
        )
    )
    simulation.submission_files = Mock()
    simulation.submission_files.get_file_name.side_effect = lambda file_type: (
        Path(tmp_test_directory) / "sub_script.sh"
    )
    writer = LightEmissionConfigWriter(simulation)
    simulation.configuration_writers = {"light_emission": writer}
    monkeypatch.setattr(writer, "make_command", lambda iact_output: f"ff-1m -o {iact_output}")
    return simulation


@pytest.fixture
def ecsv_atmosphere_models(run_context, mock_model_reader):
    """
    Array models of two sites and two model versions with their own ECSV atmosphere tables.

    Each case has the array model and the wavelength [nm] and altitude [km] that identify its
    transmission and profile tables.
    """
    tables = {}
    cases = []
    for index, (site, version) in enumerate(
        [("North", "6.0.2"), ("South", "6.0.2"), ("North", "5.0.0")]
    ):
        wavelength = 300 + 100 * index
        altitude = 10 + index
        array_model = ArrayModel(
            label="test",
            site=site,
            layout_name="test_layout",
            model_version=version,
            context=run_context,
        )
        tables[f"transmission-{site}-{version}.ecsv"] = QTable(
            {
                "wavelength": [wavelength, 1000.0] * u.nm,
                "altitude": [altitude, altitude] * u.km,
                "extinction": [0.1, 0.2],
            }
        )
        tables[f"profile-{site}-{version}.ecsv"] = QTable(
            {
                "altitude": [0, altitude] * u.km,
                "density": [1e-3, 1e-4] * u.g / u.cm**3,
                "thickness": [1000.0, 500.0] * u.g / u.cm**2,
                "refractive_index": [3e-4, 1e-4],
            }
        )
        for name in ("transmission", "profile"):
            parameter = f"atmospheric_{name}"
            array_model.site_model.parameters[parameter] = {
                **array_model.site_model.parameters[parameter],
                "value": f"{name}-{site}-{version}.ecsv",
                "model_parameter_schema_version": "0.3.0",
            }
        cases.append(
            SimpleNamespace(array_model=array_model, wavelength=wavelength, altitude=altitude)
        )
    mock_model_reader.get_parameter_table.side_effect = lambda parameter: tables[parameter["value"]]
    return cases
