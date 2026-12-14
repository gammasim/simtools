"""Tests for the sim_telarray light-emission configuration writer."""

import logging
import shlex
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pytest

from simtools.simtel.light_emission_config_writer import LightEmissionConfigWriter
from simtools.simtel.simulator_light_emission import SimulatorLightEmission
from simtools.simulation.configuration import get_light_source_writer

SPECTRUM_PATH = "light_source.emission.spectrum"


class _LightSource:
    """Light-source model stand-in with an emission spectrum record."""

    def __init__(self, spectrum):
        self.spectrum = spectrum

    def value(self, path):
        assert path == SPECTRUM_PATH
        return self.spectrum

    def quantity(self, path, field):
        assert path == SPECTRUM_PATH
        node = self.spectrum[field]
        return node["value"] * u.Unit(node["unit"])


def _writer(spectrum, source_type):
    simulation = SimpleNamespace(
        calibration_model=_LightSource(spectrum),
        light_emission_config={"light_source_type": source_type},
    )
    writer = LightEmissionConfigWriter(simulation)
    writer.add_flasher_command_options = lambda: ["--flasher"]
    writer.add_illuminator_command_options = lambda: ["--illuminator"]
    return writer


def _gaussian(fwhm_nm):
    return {
        "type": "gaussian",
        "wavelength": {"value": 365.0, "unit": "nm"},
        "fwhm": {"value": fwhm_nm, "unit": "nm"},
    }


@pytest.mark.parametrize(
    ("source_type", "expected"),
    [("flat_fielding", ["--flasher"]), ("illuminator", ["--illuminator"])],
)
def test_light_source_command_warns_when_spectral_width_is_ignored(source_type, expected, caplog):
    with caplog.at_level(logging.WARNING):
        assert _writer(_gaussian(10.0), source_type).get_light_source_command() == expected
    assert "fwhm" in caplog.text
    assert "ignored" in caplog.text


@pytest.mark.parametrize(
    "spectrum",
    [_gaussian(0.0), {"type": "monochromatic", "wavelength": {"value": 400.0, "unit": "nm"}}],
)
def test_light_source_command_without_spectral_width_does_not_warn(spectrum, caplog):
    with caplog.at_level(logging.WARNING):
        _writer(spectrum, "flat_fielding").get_light_source_command()
    assert caplog.text == ""


def test_light_source_command_rejects_unknown_source_type():
    with pytest.raises(ValueError, match="Unknown light_source_type 'laser'"):
        _writer(_gaussian(0.0), "laser").get_light_source_command()


# --- configuration written from in-memory model records of real simulation models ---

TELESCOPE = "MSTS-01"
ANGULAR_DISTRIBUTION = "light_source.emission.angular_distribution"
PULSE_SHAPE = "light_source.emission.pulse_shape"
ENCODING = "utf-8"
LIGHT_EMISSION_LOG = "light_emission_log"


def _q(value, unit):
    return {"value": value, "unit": unit}


def _telescope_records():
    focus = {
        "axial_offset": _q(0.0, "m"),
        "cosine_scale": _q(0.0, "m"),
        "sine_scale": _q(0.0, "m"),
        "reference_zenith_angle": _q(0.0, "deg"),
    }
    return {
        "telescope.position": {"ground": {"x": _q(1.0, "m"), "y": _q(2.0, "m"), "z": _q(3.0, "m")}},
        "telescope.positioner.axes_offsets": {
            "azimuth_to_elevation": _q(0.0, "m"),
            "elevation_to_optical": _q(0.0, "m"),
        },
        "telescope.optics.bounding_sphere": _q(15.0, "m"),
        "telescope.optics.type": {"selected": "single_mirror"},
        "telescope.optics.focal_surface": {"focal_length": _q(16.0, "m"), "focus_offset": focus},
        "telescope.camera.body": {
            "diameter": _q(2.0, "m"),
            "depth": _q(0.0, "m"),
            "shape": {"type": "circle"},
        },
        "telescope.camera.readout.window": {"bins": {"value": 40}, "offset": {"value": 0}},
    }


def _light_source_records(selected, position):
    return {
        "light_source.type": {"selected": selected},
        "light_source.position": position,
        "light_source.positioner.emission_point": {"z": _q(2.0, "m")},
        "light_source.emission.photons_per_pulse": {"emitted": 1000},
        "light_source.emission.spectrum": {"type": "monochromatic", "wavelength": _q(450.0, "nm")},
        ANGULAR_DISTRIBUTION: {"type": "Gauss", "width": _q(5.0, "deg")},
        PULSE_SHAPE: {"type": "gaussian", "width": _q(2.0, "ns")},
        "software.simtools.photon_bunch_size": {"value": 7},
    }


@pytest.fixture
def make_simulator(model_repository, run_context):
    """Return a factory of light-emission simulators of in-memory model records."""

    def _make(source_type, **config):
        for path, value in _telescope_records().items():
            model_repository.set_record(TELESCOPE, path, value)
        if source_type == "flat_fielding":
            name = "MSFx-FlashCam"
            position = {
                "frame": "primary_mirror_frame",
                "x": _q(0.05, "m"),
                "y": _q(-0.03, "m"),
                "z": _q(3.0, "m"),
            }
        else:
            name = "ILLN-01"
            position = {"ground": {"x": _q(10.0, "m"), "y": _q(20.0, "m"), "z": _q(30.0, "m")}}
        for path, value in _light_source_records(source_type, position).items():
            model_repository.set_record(name, path, value)
        configuration = {
            "site": "South",
            "telescope": TELESCOPE,
            "light_source": name,
            "model_version": "8.0.0",
            **config,
        }
        return SimulatorLightEmission(configuration, label="test", context=run_context)

    return _make


@pytest.fixture
def flasher(make_simulator):
    return make_simulator("flat_fielding", flasher_photons=500000, number_of_events=1000)


@pytest.fixture
def illuminator(make_simulator):
    return make_simulator("illuminator", flasher_photons=2000000, number_of_events=20)


def _light_writer(simulator):
    return get_light_source_writer(simulator)


def _option(options, name):
    return next(option.split(maxsplit=1)[1] for option in options if option.startswith(name))


def test_application_name(flasher, illuminator):
    assert _light_writer(flasher).get_light_emission_application_name() == "ff-1m"
    assert _light_writer(illuminator).get_light_emission_application_name() == "xyzls"


def test_angular_distribution_string_with_width(flasher):
    assert _light_writer(flasher).get_angular_distribution_string_for_sim_telarray() == "gauss:5.0"


def test_angular_distribution_string_without_width(flasher):
    flasher.calibration_model.override(ANGULAR_DISTRIBUTION, {"type": "isotropic"})
    assert _light_writer(flasher).get_angular_distribution_string_for_sim_telarray() == "isotropic"


def test_angular_distribution_string_lambertian_table(flasher):
    flasher.calibration_model.override(
        ANGULAR_DISTRIBUTION, {"type": "Lambertian", "width": _q(45.0, "deg")}
    )
    table = Path(_light_writer(flasher).get_angular_distribution_string_for_sim_telarray())
    assert table.name == "flasher_angular_distribution_MSTS-01_MSFx-FlashCam.dat"
    lines = table.read_text(encoding=ENCODING).splitlines()
    assert lines[0].startswith("# angle[deg] relative_intensity")
    assert len(lines) == 101  # header and 100 samples


def test_angular_distribution_string_lambertian_falls_back_to_token(flasher, caplog):
    flasher.calibration_model.override(
        ANGULAR_DISTRIBUTION, {"type": "Lambertian", "width": _q(45.0, "deg")}
    )
    output = flasher.io_handler.get_output_directory("light_emission")
    output.rmdir()
    output.write_text("not a directory", encoding=ENCODING)
    with caplog.at_level(logging.WARNING):
        result = _light_writer(flasher).get_angular_distribution_string_for_sim_telarray()
    assert result == "lambertian"
    assert "Failed to write Lambertian angular distribution table" in caplog.text


@pytest.mark.parametrize(
    ("pulse_shape", "expected"),
    [
        ({"type": "gaussian", "width": _q(5.0, "ns")}, "gauss:5.0"),
        ({"type": "top_hat", "width": _q(3.0, "ns")}, "simple:3.0"),
        ({"type": "exponential", "exponential_decay": _q(6.0, "ns")}, "exponential:6.0"),
        ({"type": "gaussian", "width": _q(0.0, "ns")}, "gauss:0.0"),
    ],
)
def test_pulse_shape_argument_tokens(flasher, pulse_shape, expected):
    flasher.calibration_model.override(PULSE_SHAPE, pulse_shape)
    assert _light_writer(flasher).get_pulse_shape_argument_for_sim_telarray() == expected


def test_pulse_shape_string_token_maps_names():
    writer = LightEmissionConfigWriter(SimpleNamespace())
    assert writer.get_pulse_shape_string_token("Tophat", 2.0, 0.0) == "simple:2.0"
    assert writer.get_pulse_shape_string_token("Gauss", 2.0, 0.0) == "gauss:2.0"
    assert writer.get_pulse_shape_string_token("Exponential", 0.0, 4.0) == "exponential:4.0"
    assert writer.get_pulse_shape_string_token("Other", 1.0, 1.0) == "other"


GAUSS_EXPONENTIAL = {
    "type": "gaussian_exponential",
    "width": _q(2.0, "ns"),
    "exponential_decay": _q(6.0, "ns"),
}


def test_pulse_shape_argument_gauss_exponential_writes_table(flasher):
    flasher.calibration_model.override(PULSE_SHAPE, GAUSS_EXPONENTIAL)
    result = _light_writer(flasher).get_pulse_shape_argument_for_sim_telarray()
    assert Path(result).name == "flasher_pulse_shape_MSTS-01_MSFx-FlashCam.dat"
    assert Path(result).read_text(encoding=ENCODING).strip()


@pytest.mark.parametrize("width", [0.0, -1.0])
def test_pulse_shape_argument_gauss_exponential_requires_positive_width(flasher, width):
    flasher.calibration_model.override(PULSE_SHAPE, {**GAUSS_EXPONENTIAL, "width": _q(width, "ns")})
    with pytest.raises(ValueError, match="requires positive width and exponential decay"):
        _light_writer(flasher).get_pulse_shape_argument_for_sim_telarray()


def test_pulse_shape_argument_gauss_exponential_falls_back_to_token(flasher, caplog):
    flasher.calibration_model.override(PULSE_SHAPE, GAUSS_EXPONENTIAL)
    output = flasher.io_handler.get_output_directory("light_emission")
    output.rmdir()
    output.write_text("not a directory", encoding=ENCODING)
    with caplog.at_level(logging.WARNING):
        result = _light_writer(flasher).get_pulse_shape_argument_for_sim_telarray()
    assert result == "gauss-exponential"
    assert "Failed to write pulse shape table" in caplog.text


def test_flasher_command_options(flasher):
    options = _light_writer(flasher).add_flasher_command_options()
    assert options == [
        "--events 1000",
        "--photons 500000",
        "--bunchsize 7",
        "--xy 5.0,-3.0",
        "--distance 1300.0",
        "--camera-radius 100.0",
        "--spectrum 450",
        "--lightpulse gauss:2.0",
        "--angular-distribution gauss:5.0",
    ]


@pytest.mark.parametrize(
    ("events", "expected_events"),
    [(1000, "1000,1000,1000"), ([100], "100,100,100"), ("1,2,3", "1,2,3")],
)
def test_flasher_command_options_multi_intensity(make_simulator, events, expected_events):
    flasher = make_simulator(
        "flat_fielding", flasher_photons="1000000,2000000,3000000", number_of_events=events
    )
    options = _light_writer(flasher).add_flasher_command_options()
    assert f"--events {expected_events}" in options
    assert "--photons 1000000,2000000,3000000" in options


def test_illuminator_command_options(illuminator):
    options = _light_writer(illuminator).add_illuminator_command_options()
    assert options == [
        "-x 1000.0",
        "-y 2000.0",
        "-z 3200.0",  # emission point 2 m above the ground position
        f"-d {_option(options, '-d')}",
        "-n 2000000",
        "-N 20",
        "-s 450",
        "-p gauss:2.0",
        "-a gauss:5.0",
    ]
    pointing = [float(value) for value in _option(options, "-d").split(",")]
    assert np.linalg.norm(pointing) == pytest.approx(1.0, abs=1e-5)


def test_illuminator_command_options_with_custom_position_and_pointing(illuminator):
    illuminator.light_emission_config.update(
        {
            "light_source_position": [5.0 * u.m, 6.0 * u.m, 7.0 * u.m],
            "light_source_pointing": [0.5, 0.6, 0.7],
            "number_of_events": None,
        }
    )
    options = _light_writer(illuminator).add_illuminator_command_options()
    assert options[:4] == ["-x 500.0", "-y 600.0", "-z 700.0", "-d 0.5,0.6,0.7"]
    assert "-N 1" in options


def test_site_command_of_flasher_prepares_atmosphere_files(flasher):
    directory = flasher.telescope_model.config_file_directory
    command = _light_writer(flasher).get_site_command("ff-1m", directory, 2200.0 * u.m)
    assert command[0] == "-I."
    assert command[-2:] == ["--altitude 2200.0", "--atmosphere 1"]
    assert f"-I{directory}" in command
    assert (directory / "atmprof1.dat").is_symlink()
    assert (directory / "atm_profile_model_1.dat").is_symlink()


def test_site_command_of_illuminator_writes_telescope_position_file(illuminator):
    directory = illuminator.telescope_model.config_file_directory
    command = _light_writer(illuminator).get_site_command("xyzls", directory, 2200.0 * u.m)
    assert command[0] == "-h  2200.0 "
    position_file = Path(command[1].removeprefix("--telpos-file "))
    assert position_file.name == "telescope_position_MSTS-01_ILLN-01.dat"
    assert position_file.exists()


def test_site_command_of_other_source_has_no_telescope_position_file(flasher):
    flasher.light_emission_config["light_source_type"] = "led"
    command = _light_writer(flasher).get_site_command("xyzls", Path(), 2200.0 * u.m)
    assert len(command) == 1


def test_prepare_flasher_atmosphere_files_replaces_existing_aliases(flasher):
    directory = flasher.telescope_model.config_file_directory
    (directory / "atmprof5.dat").write_text("old", encoding=ENCODING)
    assert _light_writer(flasher).prepare_flasher_atmosphere_files(directory, model_id=5) == 5
    assert (directory / "atmprof5.dat").is_symlink()
    assert (directory / "atm_profile_model_5.dat").is_symlink()
    assert _light_writer(flasher).prepare_flasher_atmosphere_files(directory, model_id=5) == 5


def test_prepare_flasher_atmosphere_files_copies_if_symlink_fails(flasher, monkeypatch):
    directory = flasher.telescope_model.config_file_directory
    profile = next(directory.glob("atmosphere_profile*"))
    flasher.site_model.override("conditions.atmosphere.profile", {"table": str(profile)})

    def no_symlink(self, target, target_is_directory=False):
        raise OSError("no symlinks")

    monkeypatch.setattr(Path, "symlink_to", no_symlink)
    _light_writer(flasher).prepare_flasher_atmosphere_files(directory)
    assert not (directory / "atmprof1.dat").is_symlink()


def test_prepare_flasher_atmosphere_files_warns_if_alias_cannot_be_created(
    flasher, monkeypatch, caplog
):
    directory = flasher.telescope_model.config_file_directory

    def no_symlink(self, target, target_is_directory=False):
        raise OSError("no symlinks")

    def no_copy(*args, **kwargs):
        raise OSError("read-only")

    monkeypatch.setattr(Path, "symlink_to", no_symlink)
    monkeypatch.setattr("shutil.copy2", no_copy)
    with caplog.at_level(logging.WARNING):
        _light_writer(flasher).prepare_flasher_atmosphere_files(directory)
    assert "Failed to create atmosphere alias atmprof1.dat" in caplog.text


def test_make_command_of_flasher(flasher):
    command = _light_writer(flasher).make_command("/out/iact.dat")
    arguments = shlex.split(command)
    assert "--role" in arguments
    assert "--log-file" in arguments
    program = arguments[arguments.index("--") + 1 :]
    assert program[0].endswith("LightEmission/ff-1m")
    assert program[program.index("--altitude") + 1] == "2200.0"
    assert program[program.index("--atmosphere") + 1] == "1"
    assert program[-2:] == ["-o", "/out/iact.dat"]
    assert "-A" not in program


def test_make_command_of_illuminator_adds_atmosphere_profile(illuminator):
    arguments = shlex.split(_light_writer(illuminator).make_command("/out/iact.dat"))
    program = arguments[arguments.index("--") + 1 :]
    assert program[0].endswith("LightEmission/xyzls")
    assert program[program.index("-A") + 1].startswith(
        str(illuminator.telescope_model.config_file_directory)
    )
    assert program[-2:] == ["-o", "/out/iact.dat"]


def test_light_source_command_of_model_with_unknown_type(flasher):
    flasher.light_emission_config["light_source_type"] = "led"
    with pytest.raises(ValueError, match="Unknown light_source_type 'led'"):
        _light_writer(flasher).get_light_source_command()
