"""sim_telarray array configuration written from the configured simulation model.

Moved from the unit tests: the assertions need real site and telescope values (atmospheric
profile, night-sky background scaling, telescope tables) of the simulation-model repository.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from simtools.model.site_model import SiteModel
from simtools.simtel.model_writer import instrument_and_global_parameters, write_table_files
from simtools.simtel.simtel_config_writer import (
    SimtelConfigWriter,
    get_simtel_site_parameters,
)

pytest_plugins = ["integration_tests.model_fixtures"]


@pytest.fixture
def site_model_south(model_version, run_context):
    """Site model for South site."""
    return SiteModel(
        site="South", label="site-south", model_version=model_version, context=run_context
    )


@pytest.fixture
def simtel_config_writer_south(model_version, run_context):
    return SimtelConfigWriter(
        site="South",
        model_version=model_version,
        layout_name="4mst",
        label="test-simtel-config-writer-south",
        context=run_context.replace(
            software=SimpleNamespace(
                corsika_exe=Path("/mock/corsika_flat"),
                corsika_path=Path("/mock/corsika"),
                sim_telarray_path=Path("/mock/simtel"),
            )
        ),
    )


def test_get_simtel_site_parameters_contains_site_and_global_entries(site_model_south):
    parameters = get_simtel_site_parameters(site_model_south)

    assert "atmospheric_profile" in parameters
    assert "iobuf_maximum" in parameters
    assert "camera_pixels" not in parameters


@pytest.mark.parametrize("neutral_nsb_scaling", [False, True])
def test_write_array_config_file(
    simtel_config_writer_south,
    telescope_model_mst,
    tmp_test_directory,
    site_model_south,
    neutral_nsb_scaling,
):
    _file = Path(tmp_test_directory) / "output" / "simtel-config-writer_array.txt"
    simtel_config_writer_south.neutral_nsb_scaling = neutral_nsb_scaling
    write_table_files(instrument_and_global_parameters(telescope_model_mst)[1], _file.parent)
    write_table_files(site_model_south.sim_telarray_parameters()[1], _file.parent)
    simtel_config_writer_south.write_array_config_file(
        config_file_path=_file,
        telescope_model={"MSTS-01": telescope_model_mst},
        site_model=site_model_south,
    )
    assert "TELESCOPE == 1" in _file.read_text(encoding="utf-8")
    array_config = _file.read_text(encoding="utf-8")
    # global parameters are written with the telescope configurations only
    assert "iobuf_maximum = " not in array_config
    assert "random_generator = " not in array_config
    nsb_lines = [
        line.strip()
        for line in array_config.splitlines()
        if line.strip().startswith("nsb_scaling_factor =")
    ]
    assert len(nsb_lines) == 1
    if neutral_nsb_scaling:
        assert nsb_lines == ["nsb_scaling_factor = 1.0"]
    else:
        site_factor = site_model_south.value("conditions.night_sky.scaling")["value"]
        assert float(nsb_lines[0].split("=")[1]) == pytest.approx(site_factor)

    # sim_telarray configuration files need to end with two new lines
    lines = _file.read_text(encoding="utf-8").splitlines(keepends=True)
    assert lines[-2].endswith("\n")
    assert lines[-1] == "\n"


@pytest.mark.parametrize("neutral_nsb_scaling", [False, True])
def test_write_dummy_telescope_nsb_parameters(
    simtel_config_writer_south,
    telescope_model_mst,
    site_model_south,
    tmp_test_directory,
    neutral_nsb_scaling,
):
    simtel_config_writer_south.neutral_nsb_scaling = neutral_nsb_scaling
    write_table_files(instrument_and_global_parameters(telescope_model_mst)[1], tmp_test_directory)
    write_table_files(site_model_south.sim_telarray_parameters()[1], tmp_test_directory)
    simtel_config_writer_south.write_array_config_file(
        config_file_path=Path(tmp_test_directory) / "array-nsb-dummy.cfg",
        telescope_model={"MSTS-01": telescope_model_mst},
        site_model=site_model_south,
    )
    dummy_text = (Path(tmp_test_directory) / "InvalidTelescope.cfg").read_text(encoding="utf-8")
    dummy_lines = [line.strip() for line in dummy_text.splitlines()]
    # the telescope-scope airmass scaling is written to the dummy telescope; the site
    # NSB scaling factor is not
    airmass = [line for line in dummy_lines if line.startswith("nsb_autoscale_airmass =")]
    assert len(airmass) == 1
    assert airmass[0].startswith("nsb_autoscale_airmass = 0.0 ") == neutral_nsb_scaling
    assert not any(line.startswith("nsb_scaling_factor =") for line in dummy_lines)
    assert "iobuf_maximum = 1000000000" in dummy_lines


def test_write_array_config_file_excludes_site_file_tables(
    simtel_config_writer_south, telescope_model_mst, tmp_test_directory, site_model_south
):
    config_file = Path(tmp_test_directory) / "output" / "simtel-config-writer_array.cfg"
    write_table_files(instrument_and_global_parameters(telescope_model_mst)[1], config_file.parent)
    write_table_files(site_model_south.sim_telarray_parameters()[1], config_file.parent)

    simtel_config_writer_south.write_array_config_file(
        config_file_path=config_file,
        telescope_model={"MSTS-01": telescope_model_mst},
        site_model=site_model_south,
    )

    array_config = config_file.read_text(encoding="utf-8")
    assert "atmospheric_profile =" not in array_config
    assert "atmospheric_transmission = " in array_config
