"""Tests for the simulation of calibration light sources (flashers and illuminators)."""

from threading import Barrier
from unittest.mock import Mock

import astropy.units as u
import pytest

from simtools.chain import light_source_simulation
from simtools.chain.light_source_simulation import (
    _full_simulation_runs,
    simulate_flasher,
    simulate_illuminators,
)
from simtools.runtime import software_catalog
from simtools.runtime.context import RunContext

_ILLUMINATOR = "ILLN-01"
_TELESCOPE = "MSTN-04"
_CUSTOM_CHAIN = [
    "obdeect_flasher",
    "obdeect_optics",
    "stream_to_simtel",
    "sim_telarray:bypass_optics=camera_entrance",
]


def _full_simulation_args(simulation_software):
    return {
        "run_mode": "full_simulation",
        "light_source": "LSFN-design",
        "telescopes": ["LSTN-01"],
        "array_layout_name": None,
        "number_of_events": 1,
        "label": None,
        "simulation_software": simulation_software,
    }


def test_dc_dispatches_to_pedestal_simulator(mocker, run_context):
    context = run_context.replace(args={"run_mode": "dc", "number_of_events": [10]})
    simulator = mocker.patch.object(light_source_simulation, "Simulator")
    simulate_flasher(context)
    args = simulator.call_args.kwargs["context"].args
    assert args["run_mode"] == "pedestals_flasher_dc"
    assert args["simulation_software"] == list(
        software_catalog.default_chain(software_catalog.AIR_SHOWER_SOURCE)
    )
    assert args["number_of_events"] == 10
    simulator.return_value.simulate.assert_called_once()
    simulator.return_value.validate_simulations.assert_called_once()


@pytest.mark.parametrize(
    "chain", [list(software_catalog.default_chain(software_catalog.LIGHT_SOURCE)), _CUSTOM_CHAIN]
)
def test_full_simulation_runs_the_chain(mocker, chain):
    simulation_class = mocker.patch.object(light_source_simulation, "SimulatorLightEmission")
    runner = mocker.patch.object(light_source_simulation, "light_emission_runner")
    runner.reuse_or_clear_output.return_value = False
    context = Mock(args=_full_simulation_args(chain))

    simulate_flasher(context)

    runner.simulate.assert_called_once_with(simulation_class.return_value)
    runner.validate_simulations.assert_called_once_with(simulation_class.return_value)


def test_full_simulation_reuses_complete_output(mocker):
    simulation_class = mocker.patch.object(light_source_simulation, "SimulatorLightEmission")
    runner = mocker.patch.object(light_source_simulation, "light_emission_runner")
    runner.reuse_or_clear_output.return_value = True
    context = Mock(args=_full_simulation_args(None))

    simulate_flasher(context)

    runner.reuse_or_clear_output.assert_called_once_with(simulation_class.return_value)
    runner.simulate.assert_not_called()
    runner.validate_simulations.assert_not_called()


def test_direct_injection_runs_injection_sequence(mocker):
    simulator = mocker.patch.object(light_source_simulation, "Simulator")
    context = Mock(
        args={
            "run_mode": "direct_injection",
            "light_source": "LSFN-design",
            "telescopes": ["LSTN-01"],
            "number_of_events": 1,
            "label": "injection",
        }
    )

    simulate_flasher(context)

    simulator.simulate_direct_injection_sequence.assert_called_once_with(
        label="injection", context=context
    )


def test_unsupported_run_mode_is_rejected():
    args = {
        "run_mode": "unknown",
        "light_source": "LSFN-design",
        "telescopes": ["LSTN-01"],
        "number_of_events": 1,
    }
    with pytest.raises(ValueError, match="Unsupported run_mode: unknown"):
        simulate_flasher(Mock(args=args))


def test_parallel_full_simulation_prepares_isolated_levels(tmp_test_directory):
    from simtools.io.output_paths import OutputPaths

    context = RunContext.from_arguments(
        {
            "output_path": str(tmp_test_directory),
            "model_path": str(tmp_test_directory / "input-models"),
            "run_number": 100,
            "max_workers": 2,
            "flasher_photons": [30000, 100000],
            "number_of_events": [2, 3],
            "simulation_seed": [101, 102],
        },
        paths=OutputPaths(tmp_test_directory, model_path=str(tmp_test_directory / "input-models")),
    )
    runs = _full_simulation_runs(context)
    assert [run.args["run_number"] for run in runs] == [100, 101]
    assert [run.args["flasher_photons"] for run in runs] == [30000, 100000]
    assert [run.args["number_of_events"] for run in runs] == [2, 3]
    assert all(run.args["simulation_seed"][0] == 101 for run in runs)
    assert runs[0].args["simulation_seed"][1] != runs[1].args["simulation_seed"][1]
    assert [run.args["simulation_seed"] for run in runs] == [
        run.args["simulation_seed"] for run in _full_simulation_runs(context)
    ]
    assert [run.paths.get_output_directory() for run in runs] == [
        tmp_test_directory / "run000100",
        tmp_test_directory / "run000101",
    ]
    assert [run.paths.get_model_configuration_directory("8.0.0") for run in runs] == [
        tmp_test_directory / "run000100/model/8.0.0",
        tmp_test_directory / "run000101/model/8.0.0",
    ]
    assert all(run.paths.model_path == str(tmp_test_directory / "input-models") for run in runs)


def test_full_simulation_runs_levels_concurrently(monkeypatch, tmp_test_directory):
    barrier = Barrier(2, timeout=5)
    completed = []

    class FakeSimulation:
        def __init__(self, light_emission_config, **_kwargs):
            self.run = light_emission_config["run_number"]

    class FakeRunner:
        @staticmethod
        def reuse_or_clear_output(simulation):
            return False

        @staticmethod
        def simulate(simulation):
            barrier.wait()

        @staticmethod
        def validate_simulations(simulation):
            completed.append(simulation.run)

    args = _full_simulation_args(None) | {
        "max_workers": 2,
        "run_number": 100,
        "output_path": str(tmp_test_directory),
        "flasher_photons": [30000, 100000],
        "number_of_events": [1],
    }
    context = RunContext.from_arguments(args).replace(logger=Mock())
    monkeypatch.setattr(light_source_simulation, "SimulatorLightEmission", FakeSimulation)
    monkeypatch.setattr(light_source_simulation, "light_emission_runner", FakeRunner)
    simulate_flasher(context)
    assert sorted(completed) == [100, 101]


def _single_pair_args(**kwargs):
    return {
        "light_source": _ILLUMINATOR,
        "telescope": _TELESCOPE,
        "simulate_all": False,
        "wavelength": [355 * u.nm],
        "label": "test_label",
        "max_workers": None,
        "site": "North",
        "model_version": "7.0.0",
    } | kwargs


def test_illuminator_single_pair_mode(mocker):
    simulator_class = mocker.patch.object(light_source_simulation, "MultiIlluminatorSimulator")
    simulator = simulator_class.return_value
    simulator.simulate.return_value = [{"success": True}]
    context = Mock(args=_single_pair_args())

    simulate_illuminators(context)

    assert simulator_class.call_args.kwargs["config"] == context.args
    assert simulator_class.call_args.kwargs["label"] == "test_label"
    assert simulator.simulate.call_args.kwargs == {
        "wavelengths": [355 * u.nm],
        "illuminators": [_ILLUMINATOR],
        "telescopes": [_TELESCOPE],
    }


def test_illuminator_reports_failed_simulations(mocker):
    simulator_class = mocker.patch.object(light_source_simulation, "MultiIlluminatorSimulator")
    simulator_class.return_value.simulate.return_value = [
        {
            "illuminator": _ILLUMINATOR,
            "telescope": _TELESCOPE,
            "success": False,
            "error": "Parameter illuminator_tower_height was not found",
        }
    ]
    with pytest.raises(SystemExit, match="illuminator_tower_height was not found"):
        simulate_illuminators(Mock(args=_single_pair_args()))


def test_illuminator_reports_empty_multi_pair_batch(mocker):
    simulator_class = mocker.patch.object(light_source_simulation, "MultiIlluminatorSimulator")
    simulator = simulator_class.return_value
    simulator.simulate.return_value = []
    simulator.visibility.n_valid_pairs = 0
    args = {"light_source": None, "telescope": None, "simulate_all": True, "wavelength": None}

    with pytest.raises(SystemExit, match=r"light_source=all, telescope=all.*0 valid pairs"):
        simulate_illuminators(Mock(args=args))
