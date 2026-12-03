"""Tests for the commands of the obdeect light sources."""

import numpy as np
import pytest

from simtools.simulation_software import light_sources
from simtools.simulation_software.light_sources import (
    AngularDistribution,
    FlasherRequest,
    IlluminatorRequest,
    PulseShape,
)
from simtools.simulation_software.obdeect import sources


def _flasher_request(**options):
    return FlasherRequest(
        **{
            "position_m": (0.02, 0.0, -0.5),
            "camera_radius_m": 1.2,
            "events": (2, 1),
            "photons": (1000, 2000),
            "wavelength_nm": 355.0,
            "angular": AngularDistribution("FilledCone", 2.5),
            "pulse": PulseShape("Gauss", 1.5, 0.0),
            "observation_level_m": 2158.0,
            "telescope": "LSTN-01",
            "site": "North",
            "model_version": "6.0.2",
            "run_number": 4,
            "seed": 9,
            "instrument_seed": 3,
        }
        | options
    )


def test_flasher_command(tmp_path):
    tokens = sources.flasher_command(
        _flasher_request(), tmp_path, output=tmp_path / "f.pst", file_token="_x", executable="py"
    )
    assert tokens == [
        "py",
        "-m",
        "simtools.simulation_software.flasher_stream",
        *("--request", str(tmp_path / "light_source_request_x.json")),
        *("--output-path", str(tmp_path)),
        *("--output", str(tmp_path / "f.pst")),
    ]
    assert light_sources.flasher_request_from_json(tokens[4]) == _flasher_request()
    assert "--output" not in sources.flasher_command(_flasher_request(), tmp_path)


def _illuminator_request(**options):
    return IlluminatorRequest(
        **{
            "position_m": (110.0, 0.0, 5.0),
            "pointing": (-1.0, 0.0, 0.0),
            "telescope_position_m": (10.0, 0.0, 5.0),
            "telescope_radius_m": 12.0,
            "telescope_pointing_deg": (90.0, 0.0),
            "events": 2,
            "photons": (1_000_000,),
            "bunch_size": 1.0,
            "wavelength_nm": 355.0,
            "angular": AngularDistribution("Lambertian", 20.0),
            "pulse": PulseShape("Gauss-Exponential", 0.4, 1.59),
            "observation_level_m": 2158.0,
            "run_number": 3,
            "seed": 8,
        }
        | options
    )


def test_illuminator_command_and_tables(tmp_path, mocker):
    program = mocker.patch.object(sources, "program_command", return_value=["point-source"])
    tokens = sources.illuminator_command(
        _illuminator_request(), tmp_path, output=tmp_path / "i.pst", file_token="_x"
    )
    angular = tmp_path / "light_source_angular_distribution_x.dat"
    pulse = tmp_path / "light_source_pulse_shape_x.dat"
    assert tokens == [
        "point-source",
        "sources",
        "run",
        "point-source",
        "--run-number",
        "3",
        "--events",
        "2",
        "--position",
        "110,0,5",
        "--direction=-1,0,0",
        "--photons",
        "1000000",
        "--bunch-size",
        "1",
        "--spectrum",
        "fixed:wavelength_nm=355",
        "--pulse",
        f"table:{pulse}",
        "--angular",
        f"table:{angular}",
        "--observation-level",
        "2158",
        "--telescope",
        "10,0,5,12",
        "--seed",
        "8",
        "--set",
        'events[0].emissions[0].target={"kind":"disc","centre_m":[10.0,0.0,5.0],"normal":[1.0,0.0,0.0],"radius_m":12.0}',
        "-o",
        str(tmp_path / "i.pst"),
    ]
    program.assert_called_once_with("obdeect", "obdeect")
    angles, intensity = np.loadtxt(angular, unpack=True)
    assert angles[0] == pytest.approx(0.0)
    assert angles[-1] == pytest.approx(20.0)
    assert intensity[0] == pytest.approx(1.0)
    assert np.all(np.diff(intensity) < 0.0)
    times, rates = np.loadtxt(pulse, unpack=True)
    assert np.all(np.diff(times) > 0.0)
    assert rates.max() > 0.0
    assert np.all(rates >= 0.0)


def test_illuminator_horizontal_target_per_intensity(tmp_path):
    request = _illuminator_request(photons=(10, 20))
    tokens = sources.illuminator_command(request, tmp_path)
    overrides = [tokens[i + 1] for i, token in enumerate(tokens) if token == "--set"]
    assert len(overrides) == 2
    assert overrides[0].startswith("events[0].emissions[0].target=")
    assert overrides[1].startswith("events[1].emissions[0].target=")


def test_illuminator_nonhorizontal_uses_automatic_target(tmp_path):
    request = _illuminator_request(position_m=(110.0, 0.0, 20.0))
    assert "--set" not in sources.illuminator_command(request, tmp_path)


def test_illuminator_command_with_program_tokens(tmp_path):
    request = _illuminator_request(
        angular=AngularDistribution("FilledCone", 2.0), pulse=PulseShape("Exponential", 0.0, 3.0)
    )
    tokens = sources.illuminator_command(request, tmp_path)
    assert tokens[tokens.index("--angular") + 1] == "filled_cone:angle_deg=2"
    assert tokens[tokens.index("--pulse") + 1] == "exponential:decay_ns=3"
    assert "-o" not in tokens
    assert not (tmp_path / "light_source_angular_distribution.dat").exists()


def test_illuminator_tokens_without_tables(tmp_path):
    assert (
        sources.illuminator_angular_token(AngularDistribution("isotropic", 0.0), tmp_path)
        == "isotropic"
    )
    assert (
        sources.illuminator_angular_token(AngularDistribution("Gauss", 3.0), tmp_path)
        == "gauss:sigma_deg=3"
    )
    assert sources.illuminator_pulse_token(PulseShape("TopHat", 2.0, 0.0), tmp_path) == (
        "tophat:width_ns=2"
    )
    assert sources.illuminator_pulse_token(PulseShape("Gauss", 0.0, 0.0), tmp_path) == (
        "fixed:time_ns=0"
    )
    # An instantaneous pulse needs no table; an unknown shape with a width has none.
    assert (
        sources.illuminator_pulse_token(PulseShape("Triangle", 0.0, 0.0), tmp_path)
        == "fixed:time_ns=0"
    )
    with pytest.raises(ValueError, match="has no tabulated profile"):
        sources.illuminator_pulse_token(PulseShape("Triangle", 1.0, 0.0), tmp_path)


def test_illuminator_command_executable_override(tmp_path):
    tokens = sources.illuminator_command(_illuminator_request(), tmp_path, executable="my-source")
    assert tokens[0] == "my-source"
    assert tokens[1:4] == ["sources", "run", "point-source"]


def test_flasher_command_passes_simulation_models_path(tmp_path):
    """The flasher subprocess reads the telescope model from the models path of the run."""
    command = sources.flasher_command(
        _flasher_request(),
        tmp_path,
        output=tmp_path / "out.stream",
        executable="python",
        simulation_models_path="/models",
    )

    index = command.index("--simulation-models-path")
    assert command[index + 1] == "/models"
    assert command.index("--output-path") < index


def test_flasher_command_without_models_path_has_no_option(tmp_path):
    command = sources.flasher_command(_flasher_request(), tmp_path, executable="python")

    assert "--simulation-models-path" not in command


def test_source_command_passes_models_path_to_flasher_only(tmp_path):
    flasher = light_sources.source_command(
        "flasher",
        _flasher_request(),
        tmp_path,
        executable="python",
        simulation_models_path="/models",
    )

    assert flasher[flasher.index("--simulation-models-path") + 1] == "/models"
