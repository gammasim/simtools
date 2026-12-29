"""Test common simulation settings without CORSIKA configuration writing."""

from types import SimpleNamespace

import astropy.units as u
import pytest

from simtools.sim_events.simulation_parameters import (
    CALIBRATION_RUN_MODES,
    SimulationParameters,
    reject_source_offset_with_input_file,
)
from simtools.utils.primary_particle import PrimaryParticle

SHOWERS_PER_RUN = "showers_per_run"
CORE_SCATTER = "core_scatter"
VIEW_CONE = "view_cone"
ZENITH_ANGLE = "zenith_angle"
AZIMUTH_ANGLE = "azimuth_angle"
COMMON_NAME = "common_name"
CURVED_ATMOSPHERE_MIN_ZENITH_ANGLE = "curved_atmosphere_min_zenith_angle"


def test_physical_settings_from_arguments(mocker):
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
        mocker.Mock(),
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
def test_calibration_requires_no_shower_writer(run_mode, mocker):
    parameters = SimulationParameters.from_args({"run_mode": run_mode}, 1, mocker.Mock())
    assert parameters.is_calibration_run()
    assert parameters.shower_events == parameters.mc_events == 1
    assert parameters.viewcone_max == 0


def test_defaults(mocker):
    parameters = SimulationParameters.from_args({}, 1, mocker.Mock())
    assert parameters.zenith_angle == 20
    assert parameters.azimuth_angle == 0
    assert parameters.shower_events == parameters.mc_events == 0
    assert not parameters.use_curved_atmosphere


def test_curved_atmosphere_is_disabled_without_threshold(mocker):
    parameters = SimulationParameters.from_args({ZENITH_ANGLE: 90 * u.deg}, 1, mocker.Mock())

    assert not parameters.use_curved_atmosphere


@pytest.mark.parametrize("height", [None, 2200, 1800])
@pytest.mark.parametrize("cli_defaults", [False, True])
def test_input_file_uses_selected_reader(height, cli_defaults, mocker):
    metadata = {
        "primary_particle": PrimaryParticle(COMMON_NAME, "gamma"),
        ZENITH_ANGLE: 42,
        AZIMUTH_ANGLE: 180,
        "zenith_min": 40,
        "shower_events": 3,
        "mc_events": 6,
        "viewcone_max": 5,
        "observation_levels": [] if height is None else [height],
    }
    reader = SimpleNamespace(read_simulation_parameters=lambda: metadata.copy())
    factory = mocker.patch(
        "simtools.sim_events.simulation_parameters.get_reader", return_value=reader
    )
    site = mocker.Mock()
    site.get_parameter_value_with_unit.return_value = 2200 * u.m
    args = {
        "corsika_file": "showers.new",
        "simulation_file_format": "example",
        CURVED_ATMOSPHERE_MIN_ZENITH_ANGLE: 30 * u.deg,
    }
    if cli_defaults:
        args.update({SHOWERS_PER_RUN: None, CORE_SCATTER: None, VIEW_CONE: None})
    if height == 1800:
        with pytest.raises(ValueError, match="altitude does not match"):
            SimulationParameters.from_args(args, 1, site)
    else:
        parameters = SimulationParameters.from_args(args, 1, site)
        assert parameters.zenith_angle == 42
        assert parameters.mc_events == 6
        assert parameters.primary_particle.name == "gamma"
        assert parameters.use_curved_atmosphere
    factory.assert_called_once_with("showers.new", "example")


def test_curved_atmosphere_follows_displaced_primary_zenith(mocker):
    args = {
        ZENITH_ANGLE: 64 * u.deg,
        "source_offset": 2 * u.deg,
        "source_position_angle": 180 * u.deg,
        CURVED_ATMOSPHERE_MIN_ZENITH_ANGLE: 65 * u.deg,
    }

    parameters = SimulationParameters.from_args(args, 1, mocker.Mock())

    assert parameters.zenith_angle == pytest.approx(64)
    assert parameters.use_curved_atmosphere


def test_input_file_rejects_source_offset(mocker):
    reader = mocker.patch("simtools.sim_events.simulation_parameters.get_reader")

    with pytest.raises(ValueError, match="not supported with --corsika_file"):
        SimulationParameters.from_args(
            {"corsika_file": "showers.corsika.zst", "source_offset": 2 * u.deg}, 1, mocker.Mock()
        )
    reader.assert_not_called()


def test_reject_source_offset_with_input_file_accepts_zero_offset():
    reject_source_offset_with_input_file({"corsika_file": "f", "source_offset": 0 * u.deg})
    reject_source_offset_with_input_file({"source_offset": 2 * u.deg})
