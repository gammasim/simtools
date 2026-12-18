"""Test common simulation settings without CORSIKA configuration writing."""

import math
from types import SimpleNamespace

import astropy.units as u
import pytest

from simtools.sim_events.simulation_parameters import CALIBRATION_RUN_MODES, SimulationParameters
from simtools.utils.primary_particle import PrimaryParticle

SHOWERS_PER_RUN = "showers_per_run"
CORE_SCATTER = "core_scatter"
VIEW_CONE = "view_cone"
ZENITH_ANGLE = "zenith_angle"
AZIMUTH_ANGLE = "azimuth_angle"
COMMON_NAME = "common_name"
CURVED_ATMOSPHERE_MIN_ZENITH_ANGLE = "curved_atmosphere_min_zenith_angle"


def test_physical_settings_from_arguments(site_model_north):
    parameters = SimulationParameters.from_args(
        {
            "primary": "proton",
            "primary_id_type": COMMON_NAME,
            ZENITH_ANGLE: 30 * u.deg,
            AZIMUTH_ANGLE: 120 * u.deg,
            SHOWERS_PER_RUN: 7,
            CORE_SCATTER: [3, 200 * u.m],
            VIEW_CONE: [0 * u.deg, 5 * u.deg],
            CURVED_ATMOSPHERE_MIN_ZENITH_ANGLE: 25 * u.deg,
        },
        42,
        site_model_north,
    )
    assert parameters.primary_particle.name == "proton"
    assert parameters.run_number == 42
    assert parameters.shower_events == 7
    assert parameters.mc_events == 21
    assert parameters.zenith_angle == pytest.approx(30)
    assert parameters.azimuth_angle == pytest.approx(120)
    assert parameters.viewcone_max == pytest.approx(5)
    assert parameters.use_curved_atmosphere
    assert not parameters.is_calibration_run()


@pytest.mark.parametrize("run_mode", sorted(CALIBRATION_RUN_MODES))
def test_calibration_requires_no_shower_writer(run_mode, site_model_north):
    parameters = SimulationParameters.from_args({"run_mode": run_mode}, 1, site_model_north)
    assert parameters.is_calibration_run()
    assert parameters.shower_events == parameters.mc_events == 1
    assert parameters.viewcone_max == 0


def test_defaults(site_model_north):
    parameters = SimulationParameters.from_args({}, 1, site_model_north)
    assert parameters.zenith_angle == 20
    assert parameters.azimuth_angle == 0
    assert parameters.shower_events == parameters.mc_events == 0
    assert not parameters.use_curved_atmosphere


def test_curved_atmosphere_is_disabled_without_threshold(site_model_north):
    parameters = SimulationParameters.from_args({ZENITH_ANGLE: 90 * u.deg}, 1, site_model_north)

    assert not parameters.use_curved_atmosphere


@pytest.mark.parametrize("height_offset", [None, 0.0, 400.0])
@pytest.mark.parametrize("cli_defaults", [False, True])
def test_input_file_uses_selected_reader(height_offset, cli_defaults, mocker):
    site_height = 2200.0
    site_model = mocker.MagicMock(name="site_model")
    site_model.quantity.return_value = site_height * u.m
    metadata = {
        "primary_particle": PrimaryParticle(COMMON_NAME, "gamma"),
        ZENITH_ANGLE: 42,
        AZIMUTH_ANGLE: 180,
        "zenith_min": 40,
        "shower_events": 3,
        "mc_events": 6,
        "viewcone_max": 5,
        "observation_levels": [] if height_offset is None else [site_height + height_offset],
    }
    reader = SimpleNamespace(read_simulation_parameters=lambda: metadata.copy())
    factory = mocker.patch(
        "simtools.sim_events.simulation_parameters.get_reader", return_value=reader
    )
    args = {
        "corsika_file": "showers.new",
        "simulation_file_format": "example",
        CURVED_ATMOSPHERE_MIN_ZENITH_ANGLE: 30 * u.deg,
    }
    if cli_defaults:
        args.update({SHOWERS_PER_RUN: None, CORE_SCATTER: None, VIEW_CONE: None})
    if height_offset is not None and math.isclose(height_offset, 400.0):
        with pytest.raises(ValueError, match="altitude does not match"):
            SimulationParameters.from_args(args, 1, site_model)
    else:
        parameters = SimulationParameters.from_args(args, 1, site_model)
        assert parameters.zenith_angle == 42
        assert parameters.mc_events == 6
        assert parameters.primary_particle.name == "gamma"
        assert parameters.use_curved_atmosphere
    factory.assert_called_once_with("showers.new", "example")
