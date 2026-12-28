"""Tests for the commands of the obdeect light sources."""

import numpy as np
import pytest

from simtools.simulation_software import light_sources, programs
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
            "camera_z_m": 15.5,
            "events": (2, 2),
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
            "emission_altitude_m": 2174.0,
        }
        | options
    )


def test_flasher_command(tmp_test_directory):
    output = tmp_test_directory / "f.pst"
    tokens = sources.flasher_command(
        _flasher_request(), tmp_test_directory, output=output, file_token="_x", executable="obdeect"
    )
    angular = tmp_test_directory / "light_source_angular_distribution_x.dat"
    pulse = tmp_test_directory / "light_source_pulse_shape_x.dat"
    assert tokens == [
        "obdeect",
        *("sources", "run", "flasher", "--type", "dish", "--frame", "telescope"),
        *("--run-number", "4", "--events", "2", "--photons", "1000", "2000"),
        *("--position=0.02,0,-0.5", "--camera-z=15.5", "--camera-radius=1.2"),
        *("--spectrum", "fixed:wavelength_nm=355"),
        *("--pulse", f"table:{pulse}", "--angular", f"table:{angular}"),
        *("--observation-level", "2158", "--emission-altitude=2174"),
        *("--seed", "9", "-o", str(output)),
    ]
    angles, intensity = np.loadtxt(angular, unpack=True)
    assert angles[-1] == pytest.approx(2.5)
    assert intensity[0] == pytest.approx(1.0)
    times, rates = np.loadtxt(pulse, unpack=True)
    assert np.all(np.diff(times) > 0.0)
    assert rates.max() == pytest.approx(1.0)


def test_flasher_command_writes_to_stdout_without_output(tmp_test_directory):
    tokens = sources.flasher_command(_flasher_request(), tmp_test_directory, executable="obdeect")
    assert tokens[:4] == ["obdeect", "sources", "run", "flasher"]
    assert "-o" not in tokens


def test_flasher_command_events_per_photon_level(tmp_test_directory):
    request = _flasher_request(events=(300000, 1))
    tokens = sources.flasher_command(request, tmp_test_directory, executable="obdeect")
    start = tokens.index("--events")
    end = tokens.index(next(token for token in tokens if token.startswith("--position")))
    assert tokens[start:end] == ["--events", "300000", "1", "--photons", "1000", "2000"]


def test_flasher_command_default_program(tmp_test_directory):
    tokens = sources.flasher_command(_flasher_request(), tmp_test_directory)
    program = programs.program_command(sources.SOFTWARE, sources.SOFTWARE)
    assert tokens[: len(program)] == program
    assert tokens[len(program) : len(program) + 3] == ["sources", "run", "flasher"]


def test_flasher_command_without_emission_altitude(tmp_test_directory):
    request = _flasher_request(emission_altitude_m=None)
    tokens = sources.flasher_command(request, tmp_test_directory, executable="obdeect")
    assert not any(token.startswith("--emission-altitude") for token in tokens)


def test_flasher_command_gaussian_spectrum_table(tmp_test_directory):
    request = _flasher_request(wavelength_fwhm_nm=10.0, angular=AngularDistribution("Isotropic", 0))
    tokens = sources.flasher_command(request, tmp_test_directory, executable="obdeect")
    spectrum = tmp_test_directory / "light_source_spectrum.dat"
    assert tokens[tokens.index("--spectrum") + 1] == f"table:{spectrum}"
    assert tokens[tokens.index("--angular") + 1] == "isotropic"
    wavelengths, intensity = np.loadtxt(spectrum, unpack=True)
    assert wavelengths[np.argmax(intensity)] == pytest.approx(355.0)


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


def test_illuminator_command_point_source(tmp_path):
    tokens = sources.illuminator_command(
        _illuminator_request(),
        tmp_path,
        output=tmp_path / "i.pst",
        file_token="_x",
        executable="obdeect",
    )
    angular = tmp_path / "light_source_angular_distribution_x.dat"
    pulse = tmp_path / "light_source_pulse_shape_x.dat"
    assert tokens == [
        "obdeect",
        "sources",
        "run",
        "point-source",
        *("--run-number", "3", "--events", "2"),
        *("--position=110,0,5", "--direction=-1,0,0"),
        *("--photons", "1000000", "--bunch-size", "1"),
        *("--spectrum", "fixed:wavelength_nm=355"),
        *("--pulse", f"table:{pulse}", "--angular", f"table:{angular}"),
        *("--observation-level", "2158", "--telescope=10,0,5,12"),
        *("--seed", "8"),
        "--set",
        'events[0].emissions[0].target={"kind":"disc","centre_m":[10.0,0.0,5.0],"normal":[1.0,0.0,0.0],"radius_m":12.0}',
        "-o",
        str(tmp_path / "i.pst"),
    ]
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
    assert tokens[tokens.index("--angular") + 1].startswith("table:")
    assert "-o" not in tokens
    assert (tmp_path / "light_source_angular_distribution.dat").exists()


def test_illuminator_command_instantaneous_pulse_has_no_table(tmp_path):
    request = _illuminator_request(pulse=PulseShape("Triangle", 0.0, 0.0))
    tokens = sources.illuminator_command(request, tmp_path)
    assert tokens[tokens.index("--pulse") + 1] == "fixed:time_ns=0"
    assert "-o" not in tokens


def test_illuminator_command_executable_override(tmp_path):
    tokens = sources.illuminator_command(_illuminator_request(), tmp_path, executable="my-source")
    assert tokens[:4] == ["my-source", "sources", "run", "point-source"]


def test_source_command_dispatches_to_the_source_type(tmp_test_directory):
    flasher = light_sources.source_command(
        "flasher",
        _flasher_request(),
        tmp_test_directory,
        executable="obdeect",
    )
    assert flasher == sources.flasher_command(
        _flasher_request(), tmp_test_directory, None, "", "obdeect"
    )


def test_illuminator_command_isotropic_angular_is_native(tmp_test_directory):
    request = _illuminator_request(angular=AngularDistribution("Isotropic", 0.0))
    tokens = sources.illuminator_command(request, tmp_test_directory)
    assert tokens[tokens.index("--angular") + 1] == "isotropic"
    assert not (tmp_test_directory / "light_source_angular_distribution.dat").exists()
