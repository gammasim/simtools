#!/usr/bin/python3

import tarfile
from pathlib import Path

import astropy.units as u
import pytest
from astropy.table import Table

from simtools.model.array_model import ArrayModel


def test_array_model_from_telescope_names(model_version, run_context, model_repository):
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=run_context,
    )
    assert list(array_model.telescope_models) == ["LSTN-01"]
    assert array_model.layout_name is None


def test_array_model_without_elements_raises(model_version, run_context, model_repository):
    with pytest.raises(ValueError, match=r"No array elements found"):
        ArrayModel(
            model_version=model_version,
            site="North",
            model_reader=model_repository,
            context=run_context,
        )


def test_array_model_from_position_file(
    model_version, run_context, model_repository, tmp_test_directory
):
    file_name = Path(tmp_test_directory) / "positions.ecsv"
    Table(
        {
            "telescope_name": ["LSTN-01"],
            "position_x": [-70.91] * u.m,
            "position_y": [-52.35] * u.m,
            "position_z": [45.0] * u.m,
        }
    ).write(file_name, format="ascii.ecsv", overwrite=True)
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=str(file_name),
        model_reader=model_repository,
        context=run_context,
    )
    record = array_model.array_elements["LSTN-01"]
    assert record["frame"] == "ground"
    assert record["x"]["value"] == pytest.approx(-70.91)
    assert list(array_model.telescope_models) == ["LSTN-01"]


def _position_record(model_repository, telescope):
    model_repository.set_record(
        telescope,
        "telescope.position",
        {
            "frame": "ground",
            "ground": {
                "x": {"unit": "m", "value": 1.0},
                "y": {"unit": "m", "value": 2.0},
                "z": {"unit": "m", "value": 3.0},
            },
        },
    )


def test_export_array_elements_requires_bounding_sphere(
    model_version, run_context, model_repository
):
    _position_record(model_repository, "LSTN-01")
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=run_context,
    )

    with pytest.raises(ValueError, match=r"LSTN-01 has no telescope\.optics\.bounding_sphere"):
        array_model.export_array_elements_as_table()


def test_export_array_elements_reads_bounding_sphere(model_version, run_context, model_repository):
    _position_record(model_repository, "LSTN-01")
    model_repository.set_record(
        "LSTN-01", "telescope.optics.bounding_sphere", {"value": 12.5, "unit": "m"}
    )
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=run_context,
    )

    table = array_model.export_array_elements_as_table()

    assert table["sphere_radius"][0].to_value(u.m) == pytest.approx(12.5)


@pytest.fixture
def lst_array(model_version, run_context, model_repository):
    return ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=run_context,
    )


def test_array_model_properties(lst_array, model_version):
    assert lst_array.site == "North"
    assert lst_array.number_of_telescopes == 1
    assert lst_array.run_seeds is None
    assert lst_array.model_version == model_version
    assert lst_array.config_file_path.parent == lst_array.get_config_directory()
    assert lst_array.config_file_path.name.endswith(".cfg")


def test_array_model_config_file_path_can_be_set(lst_array, tmp_test_directory):
    lst_array._config_file_path = Path(tmp_test_directory) / "array.cfg"
    assert lst_array.config_file_path == Path(tmp_test_directory) / "array.cfg"


def test_array_model_model_directory_subdir(model_version, run_context, model_repository):
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_directory_subdir="subdir",
        model_reader=model_repository,
        context=run_context,
    )
    assert array_model.get_config_directory().parent.name == "subdir"
    assert array_model.site_model._config_file_directory == array_model.get_config_directory()
    assert (
        array_model.telescope_models["LSTN-01"]._config_file_directory
        == array_model.get_config_directory()
    )


def test_array_model_print_telescope_list(lst_array, capsys):
    lst_array.print_telescope_list()
    assert "Name: LSTN-01" in capsys.readouterr().out


def test_array_model_from_telescope_type(model_version, run_context, model_repository):
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN"],
        model_reader=model_repository,
        context=run_context,
    )
    assert "LSTN-01" in array_model.telescope_models


def test_pack_model_files(lst_array, caplog):
    directory = lst_array.get_config_directory()
    with caplog.at_level("WARNING"):
        assert lst_array.pack_model_files() is None
    assert "No model files found" in caplog.text

    (directory / "model.dat").write_text("data", encoding="utf-8")
    archive = lst_array.pack_model_files()
    assert archive == directory / f"model_files_{lst_array.model_version}.tar.gz"
    with tarfile.open(archive) as packed:
        assert packed.getnames() == [f"model/{lst_array.model_version}/model.dat"]


def test_pack_model_files_rejects_directories(lst_array):
    directory = lst_array.get_config_directory()
    (directory / "nested").mkdir()
    with pytest.raises(ValueError, match="unsafe path"):
        lst_array.pack_model_files()


def test_to_simulation_metadata_dict(lst_array, model_version):
    _position_record_for_metadata = lst_array.telescope_models["LSTN-01"]
    metadata = lst_array.to_simulation_metadata_dict()
    assert metadata["model_version"] == model_version
    assert metadata["site_name"] == "North"
    assert metadata["array_layout"] is None
    assert set(metadata["telescopes"]) == {"LSTN-01"}
    telescope = metadata["telescopes"]["LSTN-01"]
    assert telescope["site_name"] == "North"
    assert telescope["design_model"] == _position_record_for_metadata.design_model
    assert telescope["calibration_devices"] == {}
    assert "array.location" in metadata["site_model"]["parameters"]
    assert all("parameter_version" in record for record in telescope["parameters"].values())


def test_export_array_elements_utm(model_version, run_context, model_repository):
    model_repository.set_record(
        "LSTN-01",
        "telescope.position",
        {
            "frame": "both",
            "ground": {key: {"unit": "m", "value": 1.0} for key in "xyz"},
            "utm": {key: {"unit": "m", "value": 1000.0} for key in "xyz"},
        },
    )
    model_repository.set_record(
        "LSTN-01", "telescope.optics.bounding_sphere", {"value": 12.5, "unit": "m"}
    )
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        model_reader=model_repository,
        context=run_context,
    )
    ground = array_model.export_array_elements_as_table()
    assert ground.colnames == [
        "telescope_name",
        "position_x",
        "position_y",
        "position_z",
        "sphere_radius",
    ]
    utm = array_model.export_array_elements_as_table(coordinate_system="utm")
    assert utm.colnames == ["telescope_name", "utm_east", "utm_north", "altitude", "sphere_radius"]


def _set_layouts(model_repository, layouts):
    model_repository.set_record("OBS-North", "array.layout", {"value": layouts})


def test_array_model_from_layout_names(model_version, run_context, model_repository):
    _set_layouts(
        model_repository,
        [{"name": "first", "elements": ["LSTN-01"]}, {"name": "second", "elements": ["LSTN-02"]}],
    )
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        layout_name=["first", "second"],
        model_reader=model_repository,
        context=run_context,
    )
    assert array_model.layout_name == "first_second"
    assert list(array_model.array_elements) == ["LSTN-01", "LSTN-02"]


def test_array_model_duplicate_layout_elements_raise(model_version, run_context, model_repository):
    _set_layouts(
        model_repository,
        [{"name": "first", "elements": ["LSTN-01"]}, {"name": "second", "elements": ["LSTN-01"]}],
    )
    with pytest.raises(ValueError, match=r"Duplicate array element 'LSTN-01'"):
        ArrayModel(
            model_version=model_version,
            site="North",
            layout_name=["first", "second"],
            model_reader=model_repository,
            context=run_context,
        )


def test_array_model_with_calibration_device(model_version, run_context, model_repository):
    model_repository.set_record(
        "LSFN-design",
        "light_source.position",
        {
            "frame": "ground",
            "ground": {key: {"unit": "m", "value": 2.0} for key in "xyz"},
        },
    )
    array_model = ArrayModel(
        model_version=model_version,
        site="North",
        array_elements=["LSTN-01"],
        calibration_device_types=["flat_fielding", "unknown_device"],
        model_reader=model_repository,
        context=run_context,
    )
    devices = array_model.calibration_models["LSTN-01"]
    assert list(devices) == ["LSFN-design"]
    assert (
        array_model.to_simulation_metadata_dict()["telescopes"]["LSTN-01"]["calibration_devices"][
            "LSFN-design"
        ]["model_name"]
        == "LSFN-design"
    )
