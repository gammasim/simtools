#!/usr/bin/python3

import logging
import math
from collections import namedtuple

import astropy.units as u
import pytest

from simtools.ray_tracing import parameter_changes
from simtools.ray_tracing.ray_tracing import RayTracing
from simtools.simtel.simulator_ray_tracing import SimulatorRayTracing, telescope_pointing

logger = logging.getLogger()

LABEL = "test_simulator_ray_tracing"


@pytest.fixture
def ray_tracing_sst(telescope_model_sst, site_model_south, run_context):
    return RayTracing(
        telescope_model=telescope_model_sst,
        site_model=site_model_south,
        label=LABEL,
        source_distance=10 * u.km,
        zenith_angle=20 * u.deg,
        off_axis_angle=[0, 2] * u.deg,
        single_mirror_mode=False,
        context=run_context,
    )


@pytest.fixture
def ray_tracing_mst(telescope_model_mst, site_model_south, run_context):
    return RayTracing(
        telescope_model=telescope_model_mst,
        site_model=site_model_south,
        label=LABEL,
        source_distance=10 * u.km,
        zenith_angle=20 * u.deg,
        off_axis_angle=[0, 2] * u.deg,
        single_mirror_mode=False,
        context=run_context,
    )


@pytest.mark.parametrize("config_data", [None, "config", [], ("zenith",), object()])
def test_config_data_rejects_invalid_types(
    telescope_model_sst, site_model_south, run_context, config_data
):
    """The simulator requires a dict or named tuple for the simulation parameters."""
    with pytest.raises(ValueError, match="config_data must be a dict or a named tuple"):
        SimulatorRayTracing(
            telescope_model=telescope_model_sst,
            site_model=site_model_south,
            context=run_context,
            config_data=config_data,
        )


def test_config_data_accepts_named_tuple(telescope_model_sst, site_model_south, run_context):
    """A named tuple with the simulation parameters is used without conversion."""
    Config = namedtuple(
        "Config",
        [
            "zenith_angle",
            "azimuth_angle",
            "off_axis_x",
            "off_axis_y",
            "source_distance",
            "single_mirror_mode",
            "mirror_numbers",
            "photons_per_run",
            "parameter_changes",
        ],
    )
    config_data = Config(
        zenith_angle=20.0,
        azimuth_angle=0.0,
        off_axis_x=0.0,
        off_axis_y=0.0,
        source_distance=10,
        single_mirror_mode=False,
        mirror_numbers=None,
        photons_per_run=1000,
        parameter_changes={},
    )

    simulator = SimulatorRayTracing(
        telescope_model=telescope_model_sst,
        site_model=site_model_south,
        context=run_context,
        config_data=config_data,
        label=LABEL,
    )

    assert simulator.config is config_data
    assert simulator.photons_per_run == 1000


@pytest.fixture
def simulator_ray_tracing_sst(ray_tracing_sst, telescope_model_sst, site_model_south):
    return SimulatorRayTracing(
        telescope_model=telescope_model_sst,
        site_model=site_model_south,
        config_data={
            "zenith_angle": ray_tracing_sst.zenith_angle,
            "off_axis_x": 0.0,
            "off_axis_y": 0.0,
            "source_distance": 10,
            "single_mirror_mode": ray_tracing_sst.single_mirror_mode,
            "mirror_numbers": 0,
        },
        label=LABEL,
        context=ray_tracing_sst.context,
    )


@pytest.fixture
def simulator_ray_tracing_single_mirror(ray_tracing_mst, telescope_model_mst, site_model_south):
    return SimulatorRayTracing(
        telescope_model=telescope_model_mst,
        site_model=site_model_south,
        config_data={
            "zenith_angle": ray_tracing_mst.zenith_angle,
            "off_axis_x": 0.0,
            "off_axis_y": 0.0,
            "source_distance": 10.0 * u.km,
            "single_mirror_mode": True,
            "mirror_numbers": 0,
            "parameter_changes": parameter_changes.single_mirror("mirror.dat", 1600.0, 3200.0),
        },
        label=LABEL,
        context=ray_tracing_mst.context,
    )


@pytest.fixture
def single_pixel_camera_file_content():
    return [
        "# Single pixel camera",
        'PixType 1   0  0 300   1 300 0.00   "funnel_perfect.dat"',
        "Pixel 0 1 0. 0.  0  0  0 0x00 1",
        "Trigger 1 of 0",
    ]


@pytest.fixture
def funnel_perfect_file_content():
    return [
        "# Perfect light collection where the angular efficiency of funnels is needed",
        "0    1.0",
        "30   1.0",
        "60   1.0",
        "90   1.0",
    ]


def test_load_required_files(simulator_ray_tracing_sst):
    simulator_ray_tracing_sst._load_required_files(force_simulate=False)

    assert simulator_ray_tracing_sst._photons_file.exists()
    assert simulator_ray_tracing_sst._stars_file.exists()
    assert not simulator_ray_tracing_sst.telescope_model.config_file_directory.joinpath(
        "single_pixel_camera.dat"
    ).exists()


def test_load_required_files_rerun(simulator_ray_tracing_sst):
    """A second run writes the star list again and starts a new photon list."""
    simulator = simulator_ray_tracing_sst
    simulator._log_file.write_text("earlier run", encoding="utf-8")
    simulator._photons_file.write_text("earlier photons", encoding="utf-8")
    simulator._stars_file.unlink(missing_ok=True)

    simulator._load_required_files(force_simulate=False)

    assert simulator._stars_file.exists()
    assert "earlier photons" not in simulator._photons_file.read_text(encoding="utf-8")


def assert_single_pixel_and_perfect_funnel_files(
    simulator_ray_tracing_to_test, single_pixel_camera_file_content, funnel_perfect_file_content
):
    # SimulatorRayTracing writes per-label camera/funnel files into the output directory
    # to avoid clobbering in parallel runs.
    single_pixel_camera_file = simulator_ray_tracing_to_test._single_pixel_camera_file
    funnel_perfect_file = simulator_ray_tracing_to_test._funnel_file

    expected_single_pixel_camera = list(single_pixel_camera_file_content)
    expected_single_pixel_camera[1] = f'PixType 1   0  0 300   1 300 0.00   "{funnel_perfect_file}"'

    for created_file, content in zip(
        [single_pixel_camera_file, funnel_perfect_file],
        [expected_single_pixel_camera, funnel_perfect_file_content],
    ):
        assert created_file.exists()
        with created_file.open("r") as file:
            lines = file.readlines()
            for i_line, line in enumerate(lines):
                assert line.strip() == content[i_line]


def test_load_required_files_single_mirror(
    simulator_ray_tracing_single_mirror,
    single_pixel_camera_file_content,
    funnel_perfect_file_content,
):
    simulator_ray_tracing_single_mirror._load_required_files(force_simulate=False)

    assert simulator_ray_tracing_single_mirror._photons_file.exists()
    assert simulator_ray_tracing_single_mirror._stars_file.exists()

    # Legacy fixed filenames should not be created in the telescope model config directory.
    assert not simulator_ray_tracing_single_mirror.telescope_model.config_file_directory.joinpath(
        "single_pixel_camera.dat"
    ).exists()
    assert not simulator_ray_tracing_single_mirror.telescope_model.config_file_directory.joinpath(
        "funnel_perfect.dat"
    ).exists()

    assert_single_pixel_and_perfect_funnel_files(
        simulator_ray_tracing_single_mirror,
        single_pixel_camera_file_content,
        funnel_perfect_file_content,
    )


def test_make_run_command(simulator_ray_tracing_sst, model_version):
    command, stdout_file, stderr_file = simulator_ray_tracing_sst.make_run_command()

    assert any("bin/sim_telarray" in str(cmd) for cmd in command)
    assert any(f"model/{model_version}/CTAO-SSTS-design.cfg" in str(cmd) for cmd in command)
    # Check that the relevant options are present as substrings in the command
    assert any("altitude=2147.0" in str(cmd) for cmd in command)
    assert any("telescope_theta=20.0" in str(cmd) for cmd in command)
    assert any("star_photons=100000" in str(cmd) for cmd in command)
    log_file = (
        f"ray_tracing_log_South_SSTS-design_d10.0km_za20.0deg_off_x+0.000_y+0.000deg_{LABEL}.log"
    )
    assert stdout_file.name == log_file
    assert stderr_file == stdout_file.with_suffix(".err")


def test_make_run_command_single_mirror(simulator_ray_tracing_single_mirror):
    command, _, _ = simulator_ray_tracing_single_mirror.make_run_command()

    assert any("bin/sim_telarray" in str(cmd) for cmd in command)
    # The parameter changes of the single-mirror mode, and the one-pixel camera.
    assert "focus_offset=0.0,0.0,0.0,0.0" in command
    assert "mirror_list=mirror.dat" in command
    assert "camera_pixels=1" in command


def test_check_run_result(simulator_ray_tracing_sst):
    with pytest.raises(RuntimeError):
        simulator_ray_tracing_sst._check_run_result()

    # Add manually entries to the photons file to test the function works as expected
    simulator_ray_tracing_sst._load_required_files(force_simulate=False)
    with simulator_ray_tracing_sst._photons_file.open("a") as file:
        file.writelines(150 * [f"{1}\n"])
    assert simulator_ray_tracing_sst._check_run_result()


@pytest.mark.parametrize("count", [None, 123456])
def test_explicit_total_photons(count, telescope_model_sst, site_model_south, mocker, run_context):
    """The photons per run; one run per random instrument instance."""
    mocker.patch.object(SimulatorRayTracing, "_load_required_files")
    simulator = SimulatorRayTracing(
        telescope_model_sst,
        site_model_south,
        config_data={
            "single_mirror_mode": False,
            "photons_per_run": count,
            "zenith_angle": 20,
            "off_axis_x": 0,
            "off_axis_y": 0,
            "source_distance": 10,
            "mirror_numbers": 0,
            "seeds": [(1, 2), (3, 4)],
        },
        context=run_context,
    )
    assert simulator.photons_per_run == (100000 if count is None else count)
    assert simulator.runs_per_set == 2
    command = ["sim_telarray", "-c", "telescope.cfg", "dummy.corsika.gz"]
    assert simulator._command_for_run(command, 1) == [
        *command[:-1],
        "-C",
        "random_seed=3,4",
        command[-1],
    ]


def test_telescope_pointing():
    assert telescope_pointing(20.0, 1.0, 0.0) == (19.0, 0.0)
    theta, phi = telescope_pointing(20.0, 0.0, 1.0)
    assert theta == pytest.approx(20.0)
    assert phi == pytest.approx(1.0 / math.sin(math.radians(20.0)))
    assert telescope_pointing(0.0, 0.0, 1.0) == (0.0, 0.0)
