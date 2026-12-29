"""Tests for flasher application argument validation."""

import argparse
import importlib

import pytest

from simtools.applications import simulate_flasher
from simtools.applications.simulate_flasher import (
    _validate,
    _validate_max_photoelectrons,
    _validate_simulation_software,
)


@pytest.mark.parametrize("value", [None, 1000, 499999999])
def test_max_photoelectrons_accepts_limits(value):
    _validate_max_photoelectrons({"max_photoelectrons": value}, {}, argparse.ArgumentParser())


@pytest.mark.parametrize("value", [999, 500000000])
def test_max_photoelectrons_rejects_outside_limits(value, capsys):
    with pytest.raises(SystemExit, match="2"):
        _validate_max_photoelectrons({"max_photoelectrons": value}, {}, argparse.ArgumentParser())
    assert "must be at least 1000 and less than 500000000" in capsys.readouterr().err


@pytest.mark.parametrize(
    "option", ["light_source", "light_source_type", "flasher_photons", "max_photoelectrons"]
)
def test_dc_rejects_pulsed_options(option, capsys):
    args = {"run_mode": "dc", "number_of_events": [10], option: 1000}
    with pytest.raises(SystemExit, match="2"):
        _validate_max_photoelectrons(args, {}, argparse.ArgumentParser())
    assert f"--{option}" in capsys.readouterr().err


def _argument(application, name):
    return next(argument for argument in application.arguments if argument.name == name)


def test_main_runs_the_flasher_simulation(mocker, run_context):
    mocker.patch.object(type(simulate_flasher.APPLICATION), "start", return_value=run_context)
    simulation = mocker.patch.object(simulate_flasher, "simulate_flasher")
    simulate_flasher.main()
    simulation.assert_called_once_with(run_context)


def test_nsb_scaling_defaults_to_site_value():
    argument = _argument(simulate_flasher.APPLICATION, "nsb_scaling_factor")
    assert argument.kwargs.get("default") is None


@pytest.mark.parametrize("module", ["simulate_flasher", "simulate_illuminator"])
def test_simulation_software_default_is_light_emission_chain(module):
    application = importlib.import_module(f"simtools.applications.{module}").APPLICATION
    argument = _argument(application, "simulation_software")
    assert argument.kwargs["default"] == ["light_emission", "sim_telarray"]


@pytest.mark.parametrize("chain", [None, [], ["light_emission", "sim_telarray"]])
def test_default_chain_is_allowed_in_direct_injection(chain):
    _validate_simulation_software(
        {"run_mode": "direct_injection", "simulation_software": chain},
        {},
        argparse.ArgumentParser(),
    )


def test_other_chain_is_allowed_in_full_simulation():
    _validate_simulation_software(
        {"run_mode": "full_simulation", "simulation_software": ["obdeect_flasher", "sim_telarray"]},
        {},
        argparse.ArgumentParser(),
    )


def test_other_chain_is_rejected_in_direct_injection(capsys):
    args = {"run_mode": "direct_injection", "simulation_software": ["obdeect_flasher"]}
    with pytest.raises(SystemExit, match="2"):
        _validate_simulation_software(args, {}, argparse.ArgumentParser())
    assert "available in run mode full_simulation only" in capsys.readouterr().err


def test_validate_checks_photoelectrons_and_chain(capsys):
    args = {
        "run_mode": "direct_injection",
        "light_source": "LSFN-design",
        "max_photoelectrons": None,
        "simulation_software": ["obdeect_flasher"],
    }
    with pytest.raises(SystemExit, match="2"):
        _validate(args, {}, argparse.ArgumentParser())
    assert "available in run mode full_simulation only" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [(["3", "GHz"], 3.0), (["3000", "MHz"], 3.0), (["3"], 3.0), (["3 GHz"], 3.0)],
)
def test_dc_rate_accepts_frequency_units(tokens, expected):
    parser = simulate_flasher.APPLICATION.build_parser()
    args = parser.parse_explicit_args(["--flasher_dc_pixel_rate", *tokens])
    args.update(run_mode="dc", number_of_events=[1])
    _validate(args, {}, parser)
    assert args["flasher_dc_pixel_rate"] == pytest.approx(expected)


@pytest.mark.parametrize("tokens", [["-1", "GHz"], ["3", "m"], ["3", "GHz", "MHz"]])
def test_dc_rate_rejects_invalid_quantity(tokens):
    parser = simulate_flasher.APPLICATION.build_parser()
    args = parser.parse_explicit_args(["--flasher_dc_pixel_rate", *tokens])
    args.update(run_mode="dc", number_of_events=[1])
    with pytest.raises(SystemExit, match="2"):
        _validate(args, {}, parser)
