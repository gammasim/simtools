"""Unit tests of model_writer (sim_telarray model configuration writer)."""

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import pytest

from simtools.model.array_model import ArrayModel
from simtools.model.telescope_model import TelescopeModel
from simtools.sim_events.formats import readers
from simtools.simtel import model_writer
from simtools.simulation.nsb import NsbSettings
from tests.unit_tests.builders.model_export import pixel_rate_ecsv


def test_get_model_writer_returns_sim_telarray_writer():
    model = SimpleNamespace(name="LSTN-01", configuration_writers={})
    context = SimpleNamespace(name="context")

    writer = model_writer.get_model_writer(model, context=context)

    assert isinstance(writer, model_writer.SimtelModelWriter)
    assert writer.model is model
    assert writer.context is context
    assert writer.single_mirror_list_file_paths == {}
    assert model_writer.get_model_writer(model) is writer


def test_get_model_writer_rejects_unknown_software():
    with pytest.raises(ValueError, match="Unknown model configuration writer 'unknown'"):
        model_writer.get_model_writer(
            SimpleNamespace(name="LSTN-01", configuration_writers={}), "unknown"
        )


def test_write_table_files_creates_destination_and_writes_texts(tmp_test_directory):
    destination = tmp_test_directory / "nested" / "config"

    model_writer.write_table_files({"camera.ecsv": "a b\n1 2\n"}, destination)

    assert (destination / "camera.ecsv").read_text(encoding="utf-8") == "a b\n1 2\n"


def test_write_table_files_without_tables_writes_nothing(tmp_test_directory):
    destination = Path(tmp_test_directory) / "no_tables"

    model_writer.write_table_files({}, destination)

    assert list(destination.iterdir()) == []


@pytest.fixture
def writer_context(run_context, tmp_test_directory):
    """Return the run context with a CORSIKA executable, the site and a seed file name."""
    executable = Path(tmp_test_directory) / "corsika" / "corsika_flat"
    executable.touch()
    executable.chmod(0o755)
    software = dataclasses.replace(run_context.software, corsika_flat_executable="corsika_flat")
    return run_context.replace(
        software=software, args={"site": "North", "sim_telarray_seed_file": "seeds.txt"}
    )


@pytest.fixture
def array_model_lst(model_version, writer_context, model_repository):
    """Return a North array model with one LST telescope from the test model repository."""
    model_repository.set_record("LSTN-01", "telescope.camera.pixels.count", {"value": 1855})
    model_repository.set_record(
        "LSTN-01",
        "telescope.camera.night_sky.pixel_rate",
        {"table": "nsb_pixel_rate-1.0.0.ecsv"},
        assets={"nsb_pixel_rate-1.0.0.ecsv": pixel_rate_ecsv()},
    )
    model_repository.set_record(
        "OBS-North",
        "conditions.night_sky.airmass_scaling",
        {
            "airglow_fraction": {"value": 0.2},
            "airmass_model": "garstang_1989",
            "extinction_coefficient": {"value": 0.15},
        },
    )
    return ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=writer_context,
    )


def test_write_sim_telarray_config_file_for_telescope(telescope_model_lst):
    writer = model_writer.get_model_writer(telescope_model_lst)

    config_file = writer.write_sim_telarray_config_file()

    assert config_file == telescope_model_lst.config_file_path
    assert config_file.is_file()
    assert writer.config_writer.label == telescope_model_lst.label
    assert writer.written_nsb_parameters is None


def test_write_sim_telarray_config_file_label_override_renews_config_writer(telescope_model_lst):
    writer = model_writer.get_model_writer(telescope_model_lst)
    writer.write_sim_telarray_config_file()
    first = writer.config_writer

    writer.write_sim_telarray_config_file(label="other-label")

    assert writer.config_writer is not first
    assert writer.config_writer.label == "other-label"


def test_config_writer_is_reused_for_same_label(telescope_model_lst):
    writer = model_writer.get_model_writer(telescope_model_lst)
    writer._load_simtel_config_writer()
    first = writer.config_writer
    writer._load_simtel_config_writer(label=telescope_model_lst.label)

    assert writer.config_writer is first


def test_write_config_file_wraps_write_sim_telarray_config_file(telescope_model_lst):
    writer = model_writer.get_model_writer(telescope_model_lst)

    assert writer.write_config_file(label="wrapped") == telescope_model_lst.config_file_path
    assert writer.config_writer.label == "wrapped"


def test_add_additional_models_merges_single_and_nested_models(
    telescope_model_lst, site_model_north, tmp_test_directory
):
    writer = model_writer.get_model_writer(telescope_model_lst)
    parameters = {}

    writer._add_additional_models(None, parameters)
    assert parameters == {}

    writer._add_additional_models({"site": site_model_north}, parameters)
    assert "reference_point_latitude" in parameters
    assert "array_triggers" not in parameters
    assert (
        Path(telescope_model_lst.config_file_directory) / "night_sky_spectrum-OBS-North.ecsv"
    ).is_file()


def test_write_sim_telarray_config_file_scales_nsb(array_model_lst):
    telescope = next(iter(array_model_lst.telescope_models.values()))
    writer = model_writer.get_model_writer(telescope)
    writer.nsb_settings = NsbSettings(zenith_angle=40.0, manual_factor=2.0, autoscale=False)
    writer.nsb_site_manual = 1.0

    writer.write_sim_telarray_config_file()

    assert set(writer.written_nsb_parameters) <= {
        "nsb_pixel_rate",
        "nsb_autoscale_airmass",
        "nsb_scaling_factor",
    }
    assert "nsb_pixel_rate" in writer.written_nsb_parameters
    assert "nsb_applied_scaling_factor" in telescope.config_file_path.read_text(encoding="utf-8")


def test_export_nsb_correction_file_without_parameter_does_nothing(
    telescope_model_lst, tmp_test_directory
):
    writer = model_writer.get_model_writer(telescope_model_lst)

    writer.export_nsb_spectrum_to_telescope_altitude_correction_file(tmp_test_directory)

    assert not any(Path(tmp_test_directory).glob("correct_nsb*"))


def test_export_ecsv_as_simtel_table_ignores_non_ecsv_value(
    telescope_model_lst, tmp_test_directory
):
    writer = model_writer.get_model_writer(telescope_model_lst)

    result = writer._export_ecsv_as_simtel_table(
        "atmospheric_transmission", {"value": "table.dat"}, tmp_test_directory, "plain"
    )

    assert result is None


def test_export_atmospheric_transmission_file_writes_native_table(
    site_model_north, tmp_test_directory
):
    writer = model_writer.get_model_writer(site_model_north)
    directory = Path(tmp_test_directory) / "atmosphere"

    writer.export_atmospheric_transmission_file(directory)

    name = writer.get_atmospheric_profile_file_name()
    assert (directory / name).is_file()
    assert (directory / "atmosphere_profile-OBS-North.ecsv").is_file()


def test_get_atmospheric_profile_file_name_for_plain_and_ecsv_values(site_model_north):
    writer = model_writer.get_model_writer(site_model_north)

    assert writer.get_atmospheric_profile_file_name({"value": "profile.ecsv"}) == "profile.dat"
    assert writer.get_atmospheric_profile_file_name({"value": "profile.dat"}) == "profile.dat"


def test_export_model_parameter_as_simtel_file_caches_serialisation(
    site_model_north, tmp_test_directory
):
    writer = model_writer.get_model_writer(site_model_north)
    directory = Path(tmp_test_directory) / "transmission"

    first = writer.export_model_parameter_as_simtel_file(
        "atmospheric_transmission", directory, "atmospheric_transmission", "transmission.dat"
    )
    second = writer.export_model_parameter_as_simtel_file(
        "atmospheric_transmission", directory, "atmospheric_transmission", "transmission.dat"
    )

    assert first is not None
    assert (directory / "transmission.dat").is_file()
    assert second == "transmission.dat"


def test_export_table_parameter_writes_table_next_to_ecsv(
    telescope_model_lst, make_ecsv, tmp_test_directory
):
    writer = model_writer.get_model_writer(telescope_model_lst)
    ecsv = make_ecsv(
        {
            "wavelength": ("nm", [300.0, 400.0, 600.0]),
            "altitude": ("km", [2.2, 2.2, 2.2]),
            "extinction": (None, [0.2, 0.1, 0.05]),
        }
    )
    (Path(tmp_test_directory) / "transmission.ecsv").write_text(ecsv, encoding="utf-8")

    path = writer.export_table_parameter(
        "atmospheric_transmission", {"value": "transmission.ecsv"}, tmp_test_directory
    )

    assert path.is_file()
    assert path.parent == Path(tmp_test_directory)


def test_export_single_mirror_list_file_rejects_unknown_mirror_by_logging(
    telescope_model_lst, caplog
):
    writer = model_writer.get_model_writer(telescope_model_lst)
    telescope_model_lst._mirrors = SimpleNamespace(number_of_mirrors=2)

    with caplog.at_level("ERROR"):
        writer.export_single_mirror_list_file(5, False)

    assert "mirror_number > number_of_mirrors" in caplog.text
    assert 5 not in writer.single_mirror_list_file_paths


def test_get_single_mirror_list_file_writes_requested_mirror(
    model_version, run_context, model_repository, make_ecsv
):
    model_repository.set_record(
        "LSTN-01",
        "telescope.optics.primary.segmented.facets",
        {"table": "facets.ecsv"},
        assets={
            "facets.ecsv": make_ecsv(
                {
                    "mirror_panel_id": (None, [0, 1]),
                    "mirror_x": ("cm", [-620.8, -558.7]),
                    "mirror_y": ("cm", [0.0, 107.5]),
                    "mirror_diameter": ("cm", [120.0, 120.0]),
                    "focal_length": ("cm", [2800.0, 2800.0]),
                    "shape_type": (None, [1, 1]),
                }
            )
        },
    )
    telescope_model_lst = TelescopeModel(
        site="North",
        telescope_name="LSTN-01",
        model_version=model_version,
        context=run_context,
        model_reader=model_repository,
    )
    writer = model_writer.get_model_writer(telescope_model_lst)

    path = writer.get_single_mirror_list_file(1, set_focal_length_to_zero=True)

    assert path == writer.single_mirror_list_file_paths[1]
    assert path.is_file()
    assert path.parent == telescope_model_lst.config_file_directory


def test_initialize_seeds_sets_seed_on_model(array_model_lst):
    writer = model_writer.get_model_writer(array_model_lst)

    writer.initialize_seeds(zenith_angle=20.0, azimuth_angle=0.0)

    seeds = array_model_lst.sim_telarray_seed
    assert seeds.seed_file == array_model_lst.get_config_directory() / "seeds.txt"


def test_export_all_simtel_config_files_writes_telescope_and_array_files(array_model_lst):
    writer = model_writer.get_model_writer(array_model_lst)

    writer.export_all_simtel_config_files()

    assert writer.telescope_model_files_exported
    assert writer.array_model_file_exported
    assert array_model_lst.config_file_path.is_file()
    for telescope in array_model_lst.telescope_models.values():
        assert telescope.config_file_path.is_file()


def test_export_config_files_does_not_repeat_exports(array_model_lst):
    writer = model_writer.get_model_writer(array_model_lst)
    writer.export_config_files()
    array_model_lst.config_file_path.unlink()

    writer.export_config_files()

    assert not array_model_lst.config_file_path.exists()


def test_export_simtel_telescope_config_files_applies_nsb_settings(array_model_lst):
    writer = model_writer.get_model_writer(array_model_lst)
    writer.nsb_settings = NsbSettings(zenith_angle=20.0, manual_factor=None, autoscale=True)

    writer.export_simtel_telescope_config_files()

    telescope = next(iter(array_model_lst.telescope_models.values()))
    telescope_writer = model_writer.get_model_writer(telescope)
    assert telescope_writer.nsb_settings == writer.nsb_settings
    assert telescope_writer.written_nsb_parameters is not None


def test_export_simtel_telescope_config_files_skips_repeated_names(array_model_lst, caplog):
    name, telescope = next(iter(array_model_lst.telescope_models.items()))
    array_model_lst.telescope_models = {name: telescope, f"{name}-copy": telescope}
    writer = model_writer.get_model_writer(array_model_lst)

    with caplog.at_level("DEBUG"):
        writer.export_simtel_telescope_config_files()

    assert "already exists - skipping" in caplog.text


def test_additional_metadata_without_shower_arguments(array_model_lst):
    writer = model_writer.get_model_writer(array_model_lst)

    metadata = writer._get_additional_simtel_metadata()

    assert "nsb_integrated_flux" in metadata
    assert "nsb_autoscaling" not in metadata
    assert "primary" not in metadata


def test_additional_metadata_with_nsb_and_shower_arguments(array_model_lst, writer_context):
    context = writer_context.replace(
        args={
            **writer_context.args,
            "primary": "gamma",
            "zenith_angle": 20.0 * u.deg,
            "azimuth_angle": 180.0 * u.deg,
            "ha": None,
            "dec": 10.0 * u.deg,
        }
    )
    writer = model_writer.SimtelModelWriter(array_model_lst, context=context)
    writer.nsb_settings = NsbSettings(zenith_angle=20.0, manual_factor=None, autoscale=True)

    metadata = writer._get_additional_simtel_metadata()

    assert metadata["nsb_autoscaling"] == 1
    assert metadata["primary"] == "gamma"
    assert metadata["zenith_angle"] == pytest.approx(20.0)
    assert metadata["azimuth_angle"] == pytest.approx(180.0)
    assert metadata["dec_angle"] == pytest.approx(10.0)
    assert "ha_angle" not in metadata


def test_additional_metadata_reads_shower_from_corsika_file(
    array_model_lst, writer_context, monkeypatch
):
    class StubReader:
        def __init__(self, file_name):
            self.file_name = file_name

        def read_simulation_parameters(self):
            return {
                "primary_particle": SimpleNamespace(name="proton"),
                "zenith_angle": 30.0 * u.deg,
                "azimuth_angle": 90.0 * u.deg,
            }

    monkeypatch.setitem(readers.READERS, "stub", StubReader)
    context = writer_context.replace(
        args={
            **writer_context.args,
            "corsika_file": "shower.corsika",
            "simulation_file_format": "stub",
        }
    )
    writer = model_writer.SimtelModelWriter(array_model_lst, context=context)

    metadata = writer._get_additional_simtel_metadata()

    assert metadata["primary"] == "proton"
    assert metadata["zenith_angle"] == pytest.approx(30.0)
    assert metadata["azimuth_angle"] == pytest.approx(90.0)
