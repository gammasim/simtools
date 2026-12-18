"""Tests for the light-emission simulation (in-memory model repository, no model files)."""

import dataclasses
import gzip
import subprocess
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.tests.helper import assert_quantity_allclose

from simtools.job_execution.runner_services import RunnerBase
from simtools.model.calibration_model import emission_wavelength
from simtools.model.mirrors import DUAL_MIRROR_SELECTION
from simtools.simtel.simtel_runner import SimtelRunner
from simtools.simtel.simulator_light_emission import (
    LIGHT_SOURCE_POSITION,
    SimulatorLightEmission,
)

ILLUMINATOR = "illuminator"
FLAT_FIELDING = "flat_fielding"
LIGHT_SOURCE_TYPE = "light_source_type"
OBDEECT_CHAIN = ["obdeect_flasher", "obdeect_camera"]
ENCODING = "utf-8"
TELESCOPE = "MSTS-01"
ILLUMINATOR_NAME = "ILLN-01"
FLASHER_NAME = "MSFx-FlashCam"
FOCAL_LENGTH = "telescope.optics.focal_length"
FOCUS_OFFSET = "telescope.optics.focus_offset"
FOCAL_SURFACE = "telescope.camera.focal_surface"
AXES_OFFSETS = "telescope.positioner.axes_offsets"
PHOTONS = "light_source.emission.photons_per_pulse"
SPECTRUM = "light_source.emission.spectrum"
LIGHT_SOURCE_POSITION_PATH = "light_source.position"


def _q(value, unit):
    return {"value": value, "unit": unit}


def _ground(x, y, z):
    return {"ground": {"x": _q(x, "m"), "y": _q(y, "m"), "z": _q(z, "m")}}


def _telescope_records(position=(10.0, 0.0, 10.0), offsets=(0.0, 0.0), dual_mirror=False):
    focus = {
        "axial_offset": _q(0.0, "m"),
        "cosine_scale": _q(0.0, "m"),
        "sine_scale": _q(0.0, "m"),
        "reference_zenith_angle": _q(0.0, "deg"),
    }
    if dual_mirror:
        coefficients = {f"p{index}": _q(0.0, None) for index in range(20)}
        coefficients["p0"] = _q(250.0, None)
        geometry = {
            FOCAL_SURFACE: {
                "shape": {"coefficients": coefficients, "reference_radius": _q(0.01, "m")}
            }
        }
    else:
        geometry = {FOCAL_LENGTH: _q(16.0, "m")}
    return {
        **geometry,
        FOCUS_OFFSET: focus,
        "telescope.position": _ground(*position),
        AXES_OFFSETS: {
            "azimuth_to_elevation": _q(offsets[0], "m"),
            "elevation_to_optical": _q(offsets[1], "m"),
        },
        "telescope.optics.bounding_sphere": _q(15.0, "m"),
        "telescope.optics.design": {
            "selected": DUAL_MIRROR_SELECTION if dual_mirror else "single_mirror"
        },
        "telescope.camera.body": {
            "diameter": _q(2.0, "m"),
            "depth": _q(0.0, "m"),
            "shape": {"type": "circle"},
        },
        "telescope.camera.readout.window": {"bins": {"value": 40}, "offset": {"value": 0}},
    }


def _common_light_source_records(selected, **extra):
    return {
        "light_source.type": {"selected": selected},
        PHOTONS: {"emitted": 1000},
        SPECTRUM: {"type": "monochromatic", "wavelength": _q(300.0, "nm")},
        "light_source.emission.angular_distribution": {"type": "isotropic"},
        "light_source.emission.pulse_shape": {"type": "gaussian", "sigma": _q(2.0, "ns")},
        "light_source.emission.photon_bunch_size": {"value": 7},
        **extra,
    }


def _illuminator_records():
    return _common_light_source_records(
        ILLUMINATOR,
        **{
            LIGHT_SOURCE_POSITION_PATH: _ground(0.0, 0.0, -2.0),
            "light_source.tower_height": _q(2.0, "m"),
        },
    )


def _flasher_records(z=3.0):
    return _common_light_source_records(
        FLAT_FIELDING,
        **{
            LIGHT_SOURCE_POSITION_PATH: {
                "frame": "primary_mirror_frame",
                "x": _q(0.2, "m"),
                "y": _q(0.2, "m"),
                "z": _q(z, "m"),
            }
        },
    )


@pytest.fixture
def make_simulator(model_repository, run_context):
    """Return a factory of simulators using records of the in-memory model repository."""

    def _make(
        telescope_records=None,
        light_source_records=None,
        light_source=ILLUMINATOR_NAME,
        context=None,
        **config,
    ):
        for path, value in (telescope_records or _telescope_records()).items():
            model_repository.set_record(TELESCOPE, path, value)
        records = light_source_records
        if records is None:
            records = _flasher_records() if light_source == FLASHER_NAME else _illuminator_records()
        for path, value in records.items():
            model_repository.set_record(light_source, path, value)
        configuration = {
            "site": "South",
            "telescope": TELESCOPE,
            "light_source": light_source,
            "model_version": "8.0.0",
            **config,
        }
        return SimulatorLightEmission(configuration, label="test", context=context or run_context)

    return _make


@pytest.fixture
def simulator(make_simulator):
    """Illuminator simulator: telescope at (10, 0, 10) m, emission point at the origin."""
    return make_simulator()


@pytest.fixture
def flasher(make_simulator):
    """Flat-fielding simulator of a single-mirror telescope."""
    return make_simulator(light_source=FLASHER_NAME)


def test_simulator_light_emission_is_not_a_simtel_runner():
    assert not issubclass(SimulatorLightEmission, SimtelRunner)
    assert issubclass(SimulatorLightEmission, RunnerBase)


def test_init_derives_configuration_from_the_models(simulator):
    config = simulator.light_emission_config
    assert config[LIGHT_SOURCE_TYPE] == ILLUMINATOR
    assert config["run_mode"] == ILLUMINATOR
    assert config["flasher_photons"] == 1000
    assert simulator.telescope_model.config_file_path.exists()
    assert simulator.calibration_metadata["DATATYPE"] == "CalibrationSim"


def test_init_with_obdeect_chain_writes_no_telescope_configuration(make_simulator):
    simulator = make_simulator(simulation_software=OBDEECT_CHAIN)
    assert simulator.calibration_metadata is None
    assert not simulator.telescope_model.config_file_path.exists()


def test_init_with_sim_telarray_stage_writes_telescope_configuration(make_simulator):
    simulator = make_simulator(simulation_software="sim_telarray:bypass_optics=camera_entrance")
    assert simulator.telescope_model.config_file_path.exists()


def test_init_label_contains_telescope_and_wavelength(make_simulator):
    simulator = make_simulator(wavelength=300.0 * u.nm)
    assert simulator.telescope_model.label == "test_MSTS-01_300nm"
    assert_quantity_allclose(simulator.light_emission_config["wavelength"], 300.0 * u.nm)


def test_init_uses_the_model_directory(make_simulator, tmp_test_directory):
    model_directory = Path(tmp_test_directory) / "model" / "isolated"
    simulator = make_simulator(model_directory=model_directory)
    assert simulator.telescope_model.config_file_directory == model_directory
    assert simulator.site_model.config_file_directory == model_directory


def test_init_writes_table_files_of_the_models(simulator):
    directory = simulator.telescope_model.config_file_directory
    assert any(
        path.name.startswith("atmosphere_atmosphere_profile") for path in directory.iterdir()
    )


def test_get_available_wavelengths_from_config(make_simulator, run_context, model_repository):
    make_simulator()
    wavelengths = SimulatorLightEmission.get_available_wavelengths_from_config(
        {"site": "South", "light_source": ILLUMINATOR_NAME, "model_version": "8.0.0"},
        model_reader=model_repository,
        context=run_context,
    )
    assert len(wavelengths) == 1
    assert_quantity_allclose(wavelengths[0], 300.0 * u.nm)


@pytest.mark.parametrize("missing", ["site", "light_source", "model_version"])
def test_get_available_wavelengths_from_config_missing_keys(missing):
    config = {"site": "South", "light_source": ILLUMINATOR_NAME, "model_version": "8.0.0"}
    del config[missing]
    with pytest.raises(ValueError, match="Missing required configuration keys"):
        SimulatorLightEmission.get_available_wavelengths_from_config(config)


def test_initialize_configuration_overrides_single_photon_value(simulator):
    config = simulator._initialize_light_emission_configuration({"flasher_photons": "1234567"})
    assert config["flasher_photons"] == 1234567
    assert simulator.calibration_model.value(PHOTONS)["emitted"] == 1234567


def test_initialize_configuration_keeps_photon_list(simulator):
    config = simulator._initialize_light_emission_configuration({"flasher_photons": "10,20,30"})
    assert config["flasher_photons"] == [10, 20, 30]
    assert simulator.calibration_model.value(PHOTONS)["emitted"] == 1000


def test_initialize_configuration_preserves_run_mode(simulator):
    config = simulator._initialize_light_emission_configuration({"run_mode": "full_simulation"})
    assert config["run_mode"] == "full_simulation"
    assert config[LIGHT_SOURCE_TYPE] == ILLUMINATOR


def test_initialize_configuration_converts_position_to_metres(simulator):
    config = simulator._initialize_light_emission_configuration(
        {LIGHT_SOURCE_POSITION: [1.5, 2.0, 3.5]}
    )
    assert config[LIGHT_SOURCE_POSITION].unit == u.m
    np.testing.assert_array_equal(config[LIGHT_SOURCE_POSITION].value, [1.5, 2.0, 3.5])


def test_initialize_configuration_requires_photons_in_model(simulator):
    simulator.calibration_model.override(PHOTONS, {"at_pixel": 4})
    with pytest.raises(ValueError, match="no emitted photons per pulse"):
        simulator._initialize_light_emission_configuration({})


def test_initialize_configuration_selects_the_closest_wavelength(simulator):
    config = simulator._initialize_light_emission_configuration({"wavelength": 300.3 * u.nm})
    assert_quantity_allclose(config["wavelength"], 300.0 * u.nm)
    assert_quantity_allclose(emission_wavelength(simulator.calibration_model), 300.0 * u.nm)


def test_initialize_configuration_rejects_unsupported_wavelength(simulator):
    with pytest.raises(ValueError, match=r"Wavelength 400\.0 nm is not supported.*Allowed"):
        simulator._initialize_light_emission_configuration({"wavelength": 400.0 * u.nm})


def test_missing_light_source_model_reports_telescope_and_model_version():
    simulator = SimulatorLightEmission.__new__(SimulatorLightEmission)
    simulator.telescope = "SSTS-01"
    simulator.calibration_model = None
    with pytest.raises(ValueError, match=r"SSTS-01.*flat_fielding.*8\.0\.0.*flat-fielding device"):
        simulator._initialize_light_emission_configuration(
            {"light_source_type": "flat_fielding", "model_version": "8.0.0"}
        )


@pytest.mark.parametrize(
    ("events", "photons", "expected_events", "expected_photons"),
    [
        (5, 100, [5], [100]),
        ([5], "10,20,30", [5, 5, 5], [10, 20, 30]),
        ("1,2,3", "10,20,30", [1, 2, 3], [10, 20, 30]),
    ],
)
def test_build_flasher_event_and_photon_sequences(
    simulator, events, photons, expected_events, expected_photons
):
    simulator.light_emission_config = {"number_of_events": events, "flasher_photons": photons}
    assert simulator.build_flasher_event_and_photon_sequences() == (
        expected_events,
        expected_photons,
    )


def test_build_flasher_event_and_photon_sequences_length_mismatch_raises(simulator):
    simulator.light_emission_config = {"number_of_events": [100, 50], "flasher_photons": [1, 2, 3]}
    with pytest.raises(ValueError, match=r"Invalid number_of_events list length"):
        simulator.build_flasher_event_and_photon_sequences()


@pytest.mark.parametrize(
    ("vector", "expected"),
    [
        ([0.0, 0.0, -1.0], False),
        ([0.0, 0.0, -0.9], True),
        ([1.0, 0.0, 0.0], True),
        (None, True),
        (["a", "b", "c"], True),
        ([0.0, 0.0], True),
        ([0.0, 0.0, np.nan], True),
    ],
)
def test_uses_telescope_position_file_rule(vector, expected):
    assert SimulatorLightEmission.uses_telescope_position_file(vector) is expected


def test_get_file_name_token():
    assert SimulatorLightEmission.get_file_name_token("ILLN-01 a/b") == "ILLN-01_a_b"


def test_get_illuminator_position_adds_emission_point_height(simulator):
    assert simulator.get_illuminator_position() == (0.0 * u.m, 0.0 * u.m, 0.0 * u.m)


def test_get_illuminator_position_keeps_configured_position(simulator):
    configured = [10.0 * u.m, 20.0 * u.m, 39.0 * u.m]
    simulator.light_emission_config[LIGHT_SOURCE_POSITION] = configured
    assert simulator.get_illuminator_position() == configured


def test_get_illuminator_pointing_vector(simulator):
    vector = simulator.get_illuminator_pointing_vector()
    assert vector == pytest.approx([0.707107, 0.0, 0.707107])
    simulator.light_emission_config["light_source_pointing"] = [0.0, 0.0, -1.0]
    assert simulator.get_illuminator_pointing_vector() == [0.0, 0.0, -1.0]


@pytest.mark.parametrize(
    ("position", "pointing", "at_origin"),
    [
        ([0, 0, 1000], [0, 0, -1], True),
        (None, [0, 0, -1], False),
        ([0, 0, 1000], None, False),
        ([0, 0, 1000], [1, 0, 0], False),
    ],
)
def test_illuminator_telescope_geometry(simulator, position, pointing, at_origin):
    simulator.light_emission_config = {
        LIGHT_SOURCE_POSITION: position,
        "light_source_pointing": pointing,
    }
    result = simulator._get_telescope_position_ground_with_axis_offset()
    expected = [0, 0, 0] * u.m if at_origin else [10.0, 0.0, 10.0] * u.m
    assert_quantity_allclose(result, expected)


def test_telescope_position_with_axis_offset_rotates_with_azimuth(make_simulator):
    simulator = make_simulator(telescope_records=_telescope_records((0, 0, 0), (1.0, 0.0)))
    x_tel, y_tel, _ = simulator._get_telescope_position_ground_with_axis_offset(
        x_cal=100.0 * u.m, y_cal=0.0 * u.m, z_cal=100.0 * u.m
    )
    assert x_tel.to_value(u.m) == pytest.approx(1.0, abs=1e-6)
    assert y_tel.to_value(u.m) == pytest.approx(0.0, abs=1e-6)
    x_tel, y_tel, _ = simulator._get_telescope_position_ground_with_axis_offset(
        x_cal=0.0 * u.m, y_cal=100.0 * u.m, z_cal=100.0 * u.m
    )
    assert x_tel.to_value(u.m) == pytest.approx(0.0, abs=1e-6)
    assert y_tel.to_value(u.m) == pytest.approx(1.0, abs=1e-6)


def test_telescope_position_with_second_axis_offset_component(make_simulator):
    simulator = make_simulator(telescope_records=_telescope_records((0, 0, 0), (0.0, 1.0)))
    x_tel, y_tel, z_tel = simulator._get_telescope_position_ground_with_axis_offset(
        x_cal=100.0 * u.m, y_cal=0.0 * u.m, z_cal=0.0 * u.m
    )
    assert x_tel.to_value(u.m) == pytest.approx(0.0, abs=1e-6)
    assert y_tel.to_value(u.m) == pytest.approx(0.0, abs=1e-6)
    assert z_tel.to_value(u.m) == pytest.approx(1.0, abs=1e-6)


def test_telescope_position_with_axis_offset_uses_model_position_of_light_source(make_simulator):
    simulator = make_simulator(telescope_records=_telescope_records((0, 0, 0), (1.0, 0.0)))
    x_tel, y_tel, _ = simulator._get_telescope_position_ground_with_axis_offset()
    # the light source of the model is at (0, 0, -2) m: azimuth direction is undefined, offset
    # lies along (sin(phi), cos(phi)) of arctan2(0, 0) = 0, i.e. along y
    assert x_tel.to_value(u.m) == pytest.approx(0.0, abs=1e-6)
    assert y_tel.to_value(u.m) == pytest.approx(1.0, abs=1e-6)


def test_calibration_pointing_direction(simulator):
    # without a position, the position of the model (0, 0, -2) m is used (no emission-point height)
    pointing_vector, angles = simulator._calibration_pointing_direction()
    assert pointing_vector == pytest.approx(np.array([10.0, 0.0, 12.0]) / np.hypot(10.0, 12.0))
    pointing_vector, angles = simulator._calibration_pointing_direction(
        0.0 * u.m, 0.0 * u.m, 0.0 * u.m
    )
    assert pointing_vector == pytest.approx([0.707107, 0.0, 0.707107])
    tel_theta, tel_phi, source_theta, source_phi = angles
    assert tel_theta == pytest.approx(135.0, abs=0.1)
    assert tel_phi == pytest.approx(180.0, abs=0.1)
    assert source_theta == pytest.approx(135.0, abs=0.1)
    assert source_phi == pytest.approx(-180.0, abs=0.1)


def test_get_telescope_pointing_flat_fielding_is_vertical(simulator):
    simulator.light_emission_config = {LIGHT_SOURCE_TYPE: FLAT_FIELDING}
    assert simulator._get_telescope_pointing() == (0.0, 0.0)
    assert simulator.telescope_pointing() == (0.0, 0.0)


def test_get_telescope_pointing_with_fixed_position_is_vertical(simulator, caplog):
    simulator.light_emission_config = {
        LIGHT_SOURCE_TYPE: ILLUMINATOR,
        LIGHT_SOURCE_POSITION: [1.0 * u.m, 2.0 * u.m, 3.0 * u.m],
    }
    with caplog.at_level("INFO"):
        assert simulator._get_telescope_pointing() == (0.0, 0.0)
    assert "fixed (vertical up) telescope pointing" in caplog.text


def test_get_telescope_pointing_points_towards_the_illuminator(simulator):
    simulator.light_emission_config = {LIGHT_SOURCE_TYPE: ILLUMINATOR}
    theta, phi = simulator._get_telescope_pointing()
    assert theta == pytest.approx(135.0, abs=0.1)
    assert phi == pytest.approx(180.0, abs=0.1)


def test_write_telescope_position_file(make_simulator):
    simulator = make_simulator(telescope_records=_telescope_records((1.0, 2.0, 3.0)))
    result = simulator.write_telescope_position_file(
        illuminator_position=[0.0 * u.m, 0.0 * u.m, 1000.0 * u.m]
    )
    assert result.name == "telescope_position_MSTS-01_ILLN-01.dat"
    assert result.parent.name == "light_emission"
    assert result.read_text(encoding=ENCODING) == "100.0 200.0 300.0 1500.0\n"


def test_write_telescope_position_file_default_position(simulator):
    result = simulator.write_telescope_position_file()
    assert result.read_text(encoding=ENCODING) == "1000.0 0.0 1000.0 1500.0\n"


@pytest.mark.parametrize(
    ("dual_mirror", "light_source_type", "expected"),
    [(False, FLAT_FIELDING, 1), (True, FLAT_FIELDING, 2), (False, ILLUMINATOR, 0)],
)
def test_bypass_optics_follows_light_source_type(
    make_simulator, dual_mirror, light_source_type, expected
):
    simulator = make_simulator(telescope_records=_telescope_records(dual_mirror=dual_mirror))
    simulator.light_emission_config = {LIGHT_SOURCE_TYPE: light_source_type}
    assert simulator._bypass_optics() == expected


def test_calculate_distance_focal_plane_calibration_device(flasher):
    # focal length 16 m, flasher at 3 m: signed distance of a single-mirror telescope
    assert flasher.calculate_distance_focal_plane_calibration_device().to_value(u.m) == (
        pytest.approx(13.0)
    )


@pytest.mark.parametrize(
    ("dual_mirror", "flasher_z", "expected"),
    [
        (True, 3.0, True),  # vertex at 2.5 m (p0 = 250 / 0.01 m)
        (True, 2.0, False),
        (False, 3.0, False),  # single mirror: side check does not apply
    ],
)
def test_flasher_above_focal_surface(make_simulator, dual_mirror, flasher_z, expected):
    simulator = make_simulator(
        telescope_records=_telescope_records(dual_mirror=dual_mirror),
        light_source_records=_flasher_records(z=flasher_z),
        light_source=FLASHER_NAME,
    )
    assert simulator.flasher_above_focal_surface() is expected


def _set_output_names(simulator, directory):
    """Return the output file names of the run and make sure their directory exists."""
    Path(directory).mkdir(parents=True, exist_ok=True)
    return {
        file_type: Path(simulator.runner_service.get_file_name(file_type=file_type))
        for file_type in ("iact_output", "sim_telarray_output", "sim_telarray_log")
    }


def test_make_sim_telarray_command_options(simulator):
    command = simulator.make_sim_telarray_command()
    assert "-DNUM_TELESCOPES=1" in command
    assert "-C altitude=2200.0" in command
    assert "-C atmospheric_transmission=atmosphere_atmosphere_transmission-OBS-South.dat" in command
    assert "-C telescope_theta=135.0 -C telescope_phi=180.0" in command
    assert "Bypass_Optics" not in command
    assert "-C random_seed=" in command
    assert "-C histogram_file=/dev/null" in command
    assert command.endswith("\n")
    assert command == simulator._make_simtel_script()


def test_make_sim_telarray_command_transmission_override(simulator):
    command = simulator.make_sim_telarray_command(atmospheric_transmission="/zero/zero.dat")
    assert "-C atmospheric_transmission=/zero/zero.dat" in command


def test_make_sim_telarray_command_camera_transmission_unity(simulator):
    assert "-C camera_transmission=1" in simulator.make_sim_telarray_command(
        camera_transmission_unity=True
    )
    assert "-C camera_transmission=1" not in simulator.make_sim_telarray_command()


def test_make_sim_telarray_command_input_and_bypass(simulator):
    command = simulator.make_sim_telarray_command(input_file="/in/photons.iact", bypass_optics=0)
    assert "-C input_file=/in/photons.iact" in command
    assert "Bypass_Optics" not in command
    assert "-C telescope_theta=135.0" in command
    command = simulator.make_sim_telarray_command(bypass_optics=2)
    assert "-C Bypass_Optics=2" in command
    assert "-C telescope_theta=0.0" in command


def test_make_sim_telarray_command_max_photoelectrons_and_histogram(simulator, run_context):
    simulator.light_emission_config["max_photoelectrons"] = 5000
    simulator.context = run_context.replace(args={"write_hdata": True})
    command = simulator.make_sim_telarray_command()
    assert "MAX_PHOTOELECTRONS=5000 " in command
    assert "histogram_file=/dev/null" not in command
    assert "sim_telarray_histogram" in command or ".hdata" in command


def test_make_sim_telarray_command_scales_nsb_with_zenith_angle(simulator):
    simulator.light_emission_config["disable_nsb_autoscaling"] = True
    simulator.light_emission_config["nsb_scaling_factor"] = 2.0
    simulator.make_sim_telarray_command()
    assert simulator.telescope_model.config_file_path.exists()
    configuration = simulator.telescope_model.config_file_path.read_text(encoding=ENCODING)
    assert "CALNSB" in configuration


def test_default_chain_script(flasher):
    lines = flasher.make_run_command()
    iact = flasher.runner_service.get_file_name(file_type="iact_output")
    assert lines[:2] == ["#!/usr/bin/env bash\n", "set -e -o pipefail\n"]
    assert "ff-1m" in lines[2]
    assert f"-o {iact}" in lines[2]
    assert lines[3] == (
        f"[ -s '{iact}' ] || {{ echo 'LightEmission did not produce IACT file' >&2; exit 1; }}\n\n"
    )
    assert "-C Bypass_Optics=1" in lines[4]
    assert lines[5:] == [f"rm -f '{iact}'\n\n"]
    assert SimulatorLightEmission.iact_file_check(iact) == lines[3].strip()
    assert flasher.light_emission_command(iact) + "\n\n" == lines[2]


def test_get_illuminator_pointing_vector_for_given_position(simulator):
    vector = simulator.get_illuminator_pointing_vector([0.0 * u.m, 0.0 * u.m, 10.0 * u.m])
    assert vector == pytest.approx([1.0, 0.0, 0.0])


def test_prepare_run_writes_default_chain_script(flasher):
    script = flasher.prepare_run()
    assert script == flasher.submission_files.get_file_name(file_type="sub_script")
    content = script.read_text(encoding=ENCODING)
    assert content.startswith("#!/usr/bin/env bash\n")
    assert "ff-1m" in content
    assert "-C Bypass_Optics=1" in content


def test_prepare_run_uses_script_writer(simulator):
    calls = []

    def script_writer(simulation, path):
        calls.append((simulation, path))
        Path(path).write_text("#!/usr/bin/env bash\nstage-lines\n", encoding=ENCODING)

    script = simulator.prepare_run(script_writer=script_writer)
    assert calls == [(simulator, script)]
    assert script.read_text(encoding=ENCODING) == "#!/usr/bin/env bash\nstage-lines\n"


def test_prepare_run_output_file_exists(simulator):
    output = Path(simulator.runner_service.get_file_name(file_type="sim_telarray_output"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.touch()
    with pytest.raises(FileExistsError, match="sim_telarray output file exists"):
        simulator.prepare_run()


def test_run_script_file_checks_the_output_of_the_chain(simulator):
    simulator.light_emission_config["simulation_software"] = OBDEECT_CHAIN
    simulator.run_script_file()
    output = Path(simulator.runner_service.get_file_name(file_type="obdeect_camera_events"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.touch()
    with pytest.raises(FileExistsError, match="obdeect_camera output file exists"):
        simulator.run_script_file()


def test_simulate_executes_the_run_script(simulator, mocker):
    run_command = mocker.patch("simtools.job_execution.execution.run_command")
    simulator.simulate()
    script = simulator.submission_files.get_file_name(file_type="sub_script")
    assert script.exists()
    run_command.assert_called_once_with(
        script,
        stdout=simulator.submission_files.get_file_name(file_type="sub_out"),
        stderr=simulator.submission_files.get_file_name(file_type="sub_err"),
    )


def test_simulate_executes_script_of_script_writer(simulator, mocker):
    run_command = mocker.patch("simtools.job_execution.execution.run_command")

    def script_writer(simulation, path):
        Path(path).write_text("#!/usr/bin/env bash\n", encoding=ENCODING)

    simulator.simulate(script_writer=script_writer)
    run_command.assert_called_once()
    assert run_command.call_args.args[0].read_text(encoding=ENCODING) == "#!/usr/bin/env bash\n"


def test_simulation_seeds_are_fixed_per_run(simulator):
    assert simulator.simulation_seeds() == simulator.simulation_seeds()
    assert len(simulator.simulation_seeds()) == 2


def _fake_programs(root, failing_stage):
    """Write fake LightEmission and sim_telarray programs that report on stdout and stderr."""
    emission = root / "LightEmission" / "ff-1m"
    simtel = root / "bin" / "sim_telarray"
    for executable in (emission, simtel):
        executable.parent.mkdir(parents=True, exist_ok=True)
    for stage, executable in (("emission", emission), ("simtel", simtel)):
        exit_code = 7 if stage == failing_stage else 0
        executable.write_text(
            f"#!/usr/bin/env bash\necho '{stage} stdout'\necho '{stage} stderr' >&2\n"
            f"exit {exit_code}\n",
            encoding=ENCODING,
        )
        executable.chmod(0o755)


@pytest.mark.parametrize("write_hdata", [False, True])
@pytest.mark.parametrize("failing_stage", [None, "emission", "simtel"])
def test_run_script_separates_diagnostics(
    make_simulator, run_context, tmp_test_directory, failing_stage, write_hdata
):
    root = Path(tmp_test_directory) / "simulation with spaces"
    _fake_programs(root, failing_stage)
    context = run_context.replace(
        software=dataclasses.replace(run_context.software, sim_telarray_root=root),
        args={"write_hdata": write_hdata},
    )
    simulator = make_simulator(light_source=FLASHER_NAME, context=context)
    names = _set_output_names(simulator, root)
    names["iact_output"].parent.mkdir(parents=True, exist_ok=True)
    names["iact_output"].write_bytes(b"photon stream")

    command = "".join(simulator.make_run_command())
    histogram = simulator.runner_service.get_file_name(file_type="sim_telarray_histogram")
    assert f"histogram_file={histogram if write_hdata else '/dev/null'}" in command
    result = subprocess.run(
        ["bash", "-c", command], capture_output=True, check=False, timeout=60, cwd=root
    )

    assert result.returncode == (7 if failing_stage else 0), result.stderr.decode()
    assert names["iact_output"].exists() is (failing_stage is not None)
    for stage, log_type in (
        ("emission", "light_emission_log"),
        ("simtel", "sim_telarray_log"),
    ):
        log_file = Path(simulator.runner_service.get_file_name(file_type=log_type))
        if failing_stage == "emission" and stage == "simtel":
            assert not log_file.exists()
            continue
        error_file = log_file.with_name(log_file.name.replace(".log.gz", ".err.gz"))
        with gzip.open(log_file, "rt", encoding=ENCODING) as handle:
            assert handle.read() == f"{stage} stdout\n"
        with gzip.open(error_file, "rt", encoding=ENCODING) as handle:
            assert handle.read() == f"{stage} stderr\n"


def test_validate_simulations_of_default_chain_checks_logs(simulator):
    names = _set_output_names(
        simulator, simulator.runner_service.get_file_name("sim_telarray_log").parent
    )
    with gzip.open(names["sim_telarray_log"], "wt", encoding=ENCODING) as handle:
        handle.write("Synchronization error.\n")
    with pytest.raises(ValueError, match="log files validation failed"):
        simulator.validate_simulations()
    with gzip.open(names["sim_telarray_log"], "wt", encoding=ENCODING) as handle:
        handle.write("Finished.\nSim_telarray finished at 2026\n")
    simulator.validate_simulations()
    simulator.validate_simulations(["light_emission", "sim_telarray"])


def test_validate_simulations_of_other_chain_requires_output(simulator):
    output = Path(simulator.runner_service.get_file_name(file_type="obdeect_camera_events"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="produced no output file"):
        simulator.validate_simulations(OBDEECT_CHAIN)
    output.touch()
    with pytest.raises(ValueError, match="produced no output file"):
        simulator.validate_simulations(OBDEECT_CHAIN)


def test_validate_simulations_of_camera_chain_checks_the_event_file(simulator):
    output = Path(simulator.runner_service.get_file_name(file_type="obdeect_camera_events"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"events")
    with pytest.raises(ValueError, match="Invalid obdeect camera output"):
        simulator.validate_simulations(["obdeect_flasher", "obdeect_camera:analog_step_ns=0.5"])


def test_validate_simulations_rejects_wrong_telescope_mapping(simulator):
    from obdeect.camera import _core

    from tests.unit_tests.builders.obdeect_camera import synthetic_camera_model

    output = Path(simulator.runner_service.get_file_name(file_type="obdeect_camera_events"))
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = _core.EventioWriter(str(output))
    try:
        writer.write_run(
            11,
            0,
            "",
            "",
            {
                "telescopes": [{"telescope": 2, "x": 0.0, "y": 0.0, "z": 0.0}],
                "groups": [],
                "pointing_azimuth": 0.0,
                "pointing_zenith": 0.0,
            },
        )
        writer.write_telescope(synthetic_camera_model(), 2)
    finally:
        writer.close()

    with pytest.raises(ValueError, match=r"telescope IDs \[2\].*configured IDs \[1\]"):
        simulator.validate_simulations(["obdeect_flasher", "obdeect_camera:analog_step_ns=0.5"])
