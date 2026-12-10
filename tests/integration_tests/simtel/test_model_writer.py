"""Test sim_telarray configuration writing with the configured simulation model.

Moved from the unit tests: the assertions need real model values (camera, mirror and
site parameters) and therefore run against the configured simulation-model repository.
"""

import astropy.units as u
import pytest

from simtools.model.array_model import ArrayModel
from simtools.model.site_model import SiteModel
from simtools.simtel.model_writer import (
    get_model_writer,
    instrument_and_global_parameters,
)
from simtools.simulation.nsb import NsbSettings

pytest_plugins = ["integration_tests.model_fixtures"]


@pytest.fixture
def site_model_south(model_version, run_context):
    """Site model for South site."""
    return SiteModel(
        site="South", label="site-south", model_version=model_version, context=run_context
    )


@pytest.fixture
def array_model_south(run_context, model_version):
    """Array model for South site."""
    return ArrayModel(
        label="test-lst-array",
        site="South",
        layout_name="test_layout",
        model_version=model_version,
        context=run_context,
    )


def _config_lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_instrument_and_global_parameters_exclude_site_entries(telescope_model_mst):
    parameters, tables = instrument_and_global_parameters(telescope_model_mst)

    assert parameters["camera_pixels"]["value"] == 1764
    assert "iobuf_maximum" in parameters
    assert "altitude" not in parameters
    assert "atmospheric_transmission" not in parameters
    assert tables
    assert all(name.endswith(".ecsv") for name in tables)


def test_instrument_and_global_parameters_of_site_model(site_model_south):
    parameters, tables = instrument_and_global_parameters(site_model_south)

    assert "atmospheric_profile" in parameters
    assert "iobuf_maximum" in parameters
    assert "camera_pixels" not in parameters
    assert tables
    assert all(name.endswith(".ecsv") for name in tables)


def test_write_telescope_configuration(telescope_model_mst):
    path = get_model_writer(telescope_model_mst).write_sim_telarray_config_file()
    lines = _config_lines(path)

    assert lines[1] == "% TELESCOPE CONFIGURATION FILE"
    assert "camera_pixels = 1764" in lines
    assert "camera_config_file = camera-MSTx-FlashCam.dat" in lines
    assert "mirror_list = mirror_list-1.0.0-MSTx-FlashCam.dat" in lines
    assert "metaparam telescope add mirror_list" in lines
    assert "iobuf_maximum = 1000000000" in lines
    assert not any(line.startswith("altitude = ") for line in lines)
    assert any(line.startswith("config_release = 8.0.0") for line in lines)


def test_write_telescope_configuration_writes_table_files(telescope_model_mst):
    path = get_model_writer(telescope_model_mst).write_sim_telarray_config_file()

    assert (path.parent / "mirror_list-1.0.0-MSTx-FlashCam.ecsv").is_file()
    assert (path.parent / "mirror_list-1.0.0-MSTx-FlashCam.dat").is_file()
    assert (path.parent / "camera-MSTx-FlashCam.dat").is_file()


def test_write_telescope_configuration_with_nsb_settings(telescope_model_mst):
    writer = get_model_writer(telescope_model_mst)
    writer.nsb_settings = NsbSettings(zenith_angle=20.0, manual_factor=1.0, autoscale=True)
    writer.nsb_site_manual = 1.0

    path = writer.write_sim_telarray_config_file()

    lines = _config_lines(path)
    assert any(
        line.startswith("metaparam telescope set nsb_applied_scaling_factor=") for line in lines
    )
    assert writer.written_nsb_parameters is not None


def test_write_telescope_configuration_with_site_additional_models(
    telescope_model_mst, site_model_south
):
    path = get_model_writer(telescope_model_mst).write_sim_telarray_config_file(
        additional_models=site_model_south
    )

    lines = _config_lines(path)
    assert any(line.startswith("nsb_scaling_factor = ") for line in lines)
    assert "iobuf_maximum = 1000000000" in lines


def _array_writer(array_model, run_context, args):
    array_model.context = run_context.replace(args={"site": "South", **args})
    return get_model_writer(array_model)


def test_additional_simtel_metadata_from_run_arguments(array_model_south, run_context):
    writer = _array_writer(
        array_model_south,
        run_context,
        {
            "primary": "gamma",
            "azimuth_angle": 180.0 * u.deg,
            "zenith_angle": 20.0 * u.deg,
            "ha": 0.0 * u.deg,
            "dec": 30.0 * u.deg,
        },
    )

    metadata = writer._get_additional_simtel_metadata()

    assert metadata["nsb_integrated_flux"] == pytest.approx(
        array_model_south.site_model.get_nsb_integrated_flux()
    )
    assert metadata["primary"] == "gamma"
    assert metadata["azimuth_angle"] == pytest.approx(180.0)
    assert metadata["zenith_angle"] == pytest.approx(20.0)
    assert metadata["ha_angle"] == pytest.approx(0.0)
    assert metadata["dec_angle"] == pytest.approx(30.0)
    assert "nsb_autoscaling" not in metadata
    assert metadata["PDGID"] == 22


def test_additional_simtel_metadata_records_nsb_autoscaling(array_model_south, run_context):
    writer = _array_writer(array_model_south, run_context, {})
    writer.nsb_settings = NsbSettings(zenith_angle=20.0, manual_factor=None, autoscale=False)

    assert writer._get_additional_simtel_metadata()["nsb_autoscaling"] == 0


@pytest.mark.parametrize(
    ("run_args", "expected"),
    [
        (
            {"primary": "gamma", "zenith_angle": 20.0 * u.deg, "azimuth_angle": 0.0 * u.deg},
            {"DATATYPE": "AirShowerSim"},
        ),
        (
            {"run_mode": "direct_injection", "application_label": "simulate_flasher"},
            {
                "DATATYPE": "CalibrationSim",
                "ACTIVITY": "simulate_flasher",
                "INSTRUME": "CTAO-South",
            },
        ),
    ],
)
def test_additional_simtel_metadata_ctao_block(array_model_south, run_context, run_args, expected):
    """Air-shower and calibration runs carry CTAO metadata of the run type."""
    writer = _array_writer(array_model_south, run_context, run_args)

    metadata = writer._get_additional_simtel_metadata()

    assert {key: metadata[key] for key in expected} == expected
    assert ("PDGID" in metadata) == ("primary" in run_args)
