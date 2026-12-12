"""Unit tests for resolved bundles (in-memory and written to a directory)."""

import json
from pathlib import Path

import pytest
from astropy.table import Table

from simtools.model_repository.bundle import Bundle, field_value
from simtools.model_repository.repository import ModelRepository, ModelRepositoryError

ECSV_TEXT = (
    "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: x, datatype: float64}\n"
    "# schema: astropy-2.0\nx\n1.5\n2.5\n"
)


@pytest.fixture
def model_path(tmp_test_directory):
    """Return a minimal simulation-model checkout: one table with one table-valued record."""
    root = Path(tmp_test_directory) / "models" / "simulation-models"
    table = {
        "production_table_name": "LSTN-01",
        "model_version": "8.0.0",
        "parameters": {"telescope": {"camera": {"pixels": {"layout": "1.0.0"}}}},
    }
    productions = root / "productions" / "8.0.0"
    productions.mkdir(parents=True)
    (productions / "LSTN-01.json").write_text(json.dumps(table), encoding="utf-8")
    record_folder = (
        root / "model_parameters" / "LSTN-01" / "telescope" / "camera" / "pixels" / "layout"
    )
    record_folder.mkdir(parents=True)
    record = {"value": {"table": "layout.ecsv"}, "schema_version": "1.0.0"}
    (record_folder / "layout-1.0.0.json").write_text(json.dumps(record), encoding="utf-8")
    (record_folder / "layout.ecsv").write_text(ECSV_TEXT, encoding="utf-8")
    return root.parent


def _bundle(read_asset=None, parameters=None, design=None, absent=()):
    parameters = parameters or {
        "telescope.camera.digitiser.sampling_rate": {
            "value": {"value": 2.0, "unit": "GHz"},
            "parameter_version": "2.0.0",
            "owner": "LSTN-01",
            "schema_version": "1.0.0",
        },
        "telescope.camera.pixels.layout": {
            "value": {"table": "assets/LSTN-design/layout.ecsv"},
            "parameter_version": "1.0.0",
            "owner": "LSTN-design",
            "schema_version": "1.0.0",
        },
    }
    return Bundle(
        model_version="8.0.0",
        instrument="LSTN-01",
        parameters=parameters,
        read_asset=read_asset or (lambda relative: ECSV_TEXT.encode("utf-8")),
        design=design,
        absent=absent,
    )


def test_has_record_and_parameter_version():
    bundle = _bundle()

    assert bundle.has("telescope.camera.digitiser.sampling_rate")
    assert not bundle.has("telescope.entrance.filter")
    assert bundle.parameter_version("telescope.camera.digitiser.sampling_rate") == "2.0.0"
    assert bundle.record("telescope.camera.digitiser.sampling_rate")["owner"] == "LSTN-01"


def test_record_of_absent_path_raises():
    with pytest.raises(KeyError):
        _bundle().record("telescope.entrance.filter")


def test_value_returns_record_value_or_default():
    bundle = _bundle()

    assert bundle.value("telescope.camera.digitiser.sampling_rate") == {
        "value": 2.0,
        "unit": "GHz",
    }
    assert bundle.value("telescope.entrance.filter") is None
    assert bundle.value("telescope.entrance.filter", default=0.9) == pytest.approx(0.9)


def test_table_text_reads_referenced_asset():
    read = []

    def read_asset(relative):
        read.append(relative)
        return ECSV_TEXT.encode("utf-8")

    bundle = _bundle(read_asset=read_asset)

    assert bundle.table_text("telescope.camera.pixels.layout") == ECSV_TEXT
    assert read == ["assets/LSTN-design/layout.ecsv"]


def test_table_returns_astropy_table():
    table = _bundle().table("telescope.camera.pixels.layout")

    assert isinstance(table, Table)
    assert table["x"].tolist() == [1.5, 2.5]


def test_table_text_rejects_values_without_table_reference():
    bundle = _bundle()

    with pytest.raises(KeyError, match="does not reference a table in field 'table'"):
        bundle.table_text("telescope.camera.digitiser.sampling_rate")


def test_table_text_rejects_unknown_field():
    with pytest.raises(KeyError, match="in field 'other'"):
        _bundle().table_text("telescope.camera.pixels.layout", field="other")


def test_table_reads_nested_table_reference_by_dotted_field():
    parameters = {
        "telescope.camera.trigger.digital_sum": {
            "value": {"threshold": {"value": 62, "unit": "count"}, "shaping": {"table": "a.ecsv"}},
            "parameter_version": "1.0.0",
            "owner": "LSTN-01",
            "schema_version": "1.0.0",
        }
    }
    bundle = _bundle(parameters=parameters, read_asset=lambda relative: ECSV_TEXT.encode("utf-8"))

    table = bundle.table("telescope.camera.trigger.digital_sum", "shaping.table")

    assert table["x"].tolist() == [1.5, 2.5]


def test_field_value_returns_default_for_absent_fields():
    value = {"shaping": {"table": "a.ecsv"}}

    assert field_value(value, "shaping.table") == "a.ecsv"
    assert field_value(value, "shaping.other") is None
    assert field_value(None, "shaping.table", default="none") == "none"


def test_table_bytes_reads_absolute_path(tmp_test_directory):
    path = Path(tmp_test_directory) / "absolute.ecsv"
    path.write_text(ECSV_TEXT, encoding="utf-8")

    assert _bundle().table_bytes(str(path)) == ECSV_TEXT.encode("utf-8")


def test_set_value_replaces_value_and_version_in_memory():
    bundle = _bundle()
    path = "telescope.camera.digitiser.sampling_rate"

    bundle.set_value(path, {"value": 3.0, "unit": "GHz"}, parameter_version="3.0.0")

    assert bundle.value(path) == {"value": 3.0, "unit": "GHz"}
    assert bundle.parameter_version(path) == "3.0.0"


def test_set_value_keeps_version_by_default():
    bundle = _bundle()
    path = "telescope.camera.digitiser.sampling_rate"

    bundle.set_value(path, {"value": 3.0, "unit": "GHz"})

    assert bundle.parameter_version(path) == "2.0.0"


def test_set_value_does_not_change_other_bundles_sharing_parameters():
    parameters = _bundle().parameters
    first = _bundle(parameters=parameters)
    second = _bundle(parameters=parameters)
    path = "telescope.camera.digitiser.sampling_rate"

    first.set_value(path, {"value": 9.0, "unit": "GHz"})

    assert second.value(path) == {"value": 2.0, "unit": "GHz"}


def test_set_value_of_absent_path_raises():
    with pytest.raises(KeyError):
        _bundle().set_value("telescope.entrance.filter", 0.5)


def test_from_directory_reads_model_json_and_assets(tmp_test_directory):
    directory = Path(tmp_test_directory) / "bundle"
    (directory / "assets" / "LSTN-design").mkdir(parents=True)
    (directory / "assets" / "LSTN-design" / "layout.ecsv").write_text(ECSV_TEXT, encoding="utf-8")
    document = {
        "model_version": "8.0.0",
        "instrument": "LSTN-01",
        "design": "LSTN-design",
        "absent": ["telescope.entrance.filter"],
        "parameters": _bundle().parameters,
    }
    (directory / "model.json").write_text(json.dumps(document), encoding="utf-8")

    bundle = Bundle.from_directory(directory)

    assert bundle.model_version == "8.0.0"
    assert bundle.instrument == "LSTN-01"
    assert bundle.design == "LSTN-design"
    assert bundle.absent == ["telescope.entrance.filter"]
    assert bundle.table("telescope.camera.pixels.layout")["x"].tolist() == [1.5, 2.5]


def test_from_directory_defaults_optional_fields(tmp_test_directory):
    directory = Path(tmp_test_directory) / "minimal"
    directory.mkdir()
    (directory / "model.json").write_text(
        json.dumps({"instrument": "global", "parameters": {}}), encoding="utf-8"
    )

    bundle = Bundle.from_directory(directory)

    assert bundle.model_version is None
    assert bundle.design is None
    assert bundle.absent == []


def test_repository_bundle_rejects_unknown_asset(model_path):
    bundle = ModelRepository.from_files(model_path).bundle("8.0.0", "LSTN-01")

    with pytest.raises(ModelRepositoryError, match="unknown asset"):
        bundle.table_bytes("assets/unknown.ecsv")
