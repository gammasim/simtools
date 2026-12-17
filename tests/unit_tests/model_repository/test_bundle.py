"""Unit tests for resolved bundles (in-memory and written to a directory)."""

import json
from pathlib import Path

import pytest
from astropy.table import Table

from simtools.model_repository.bundle import (
    BUNDLE_FORMAT,
    BUNDLE_FORMAT_VERSION,
    Bundle,
    field_value,
)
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
        "parameters": {"telescope": {"camera": {"pixel": {"layout": "1.0.0"}}}},
    }
    productions = root / "productions" / "8.0.0"
    productions.mkdir(parents=True)
    (productions / "LSTN-01.json").write_text(json.dumps(table), encoding="utf-8")
    record_folder = (
        root / "model_parameters" / "LSTN-01" / "telescope" / "camera" / "pixel" / "layout"
    )
    record_folder.mkdir(parents=True)
    record = {
        "parameter": "telescope.camera.pixel.layout",
        "instrument": "LSTN-01",
        "parameter_version": "1.0.0",
        "schema_version": "1.0.0",
        "value": {"table": "layout.ecsv"},
    }
    (record_folder / "layout-1.0.0.json").write_text(json.dumps(record), encoding="utf-8")
    (record_folder / "layout.ecsv").write_text(ECSV_TEXT, encoding="utf-8")
    return root.parent


def _bundle(read_asset=None, parameters=None, design=None, absent=()):
    parameters = parameters or {
        "telescope.camera.signal_chain.sampling_rate": {
            "value": {"value": 2.0, "unit": "GHz"},
            "parameter_version": "2.0.0",
            "owner": "LSTN-01",
            "schema_version": "1.0.0",
        },
        "telescope.camera.pixel.layout": {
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

    assert bundle.has("telescope.camera.signal_chain.sampling_rate")
    assert not bundle.has("telescope.camera.window.global_transmission")
    assert bundle.parameter_version("telescope.camera.signal_chain.sampling_rate") == "2.0.0"
    assert bundle.record("telescope.camera.signal_chain.sampling_rate")["owner"] == "LSTN-01"


def test_record_of_absent_path_raises():
    with pytest.raises(KeyError):
        _bundle().record("telescope.camera.window.global_transmission")


def test_value_returns_record_value_or_default():
    bundle = _bundle()

    assert bundle.value("telescope.camera.signal_chain.sampling_rate") == {
        "value": 2.0,
        "unit": "GHz",
    }
    assert bundle.value("telescope.camera.window.global_transmission") is None
    assert bundle.value(
        "telescope.camera.window.global_transmission", default=0.9
    ) == pytest.approx(0.9)


def test_table_text_reads_referenced_asset():
    read = []

    def read_asset(relative):
        read.append(relative)
        return ECSV_TEXT.encode("utf-8")

    bundle = _bundle(read_asset=read_asset)

    assert bundle.table_text("telescope.camera.pixel.layout") == ECSV_TEXT
    assert read == ["assets/LSTN-design/layout.ecsv"]


def test_table_returns_astropy_table():
    table = _bundle().table("telescope.camera.pixel.layout")

    assert isinstance(table, Table)
    assert table["x"].tolist() == [1.5, 2.5]


def test_table_text_rejects_values_without_table_reference():
    bundle = _bundle()

    with pytest.raises(KeyError, match="does not reference a table in field 'table'"):
        bundle.table_text("telescope.camera.signal_chain.sampling_rate")


def test_table_text_rejects_unknown_field():
    with pytest.raises(KeyError, match="in field 'other'"):
        _bundle().table_text("telescope.camera.pixel.layout", field="other")


def test_table_reads_nested_table_reference_by_dotted_field():
    parameters = {
        "telescope.camera.trigger.logic": {
            "value": {"threshold": {"value": 62, "unit": "count"}, "shaping": {"table": "a.ecsv"}},
            "parameter_version": "1.0.0",
            "owner": "LSTN-01",
            "schema_version": "1.0.0",
        }
    }
    bundle = _bundle(parameters=parameters, read_asset=lambda relative: ECSV_TEXT.encode("utf-8"))

    table = bundle.table("telescope.camera.trigger.logic", "shaping.table")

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
    path = "telescope.camera.signal_chain.sampling_rate"

    bundle.set_value(path, {"value": 3.0, "unit": "GHz"}, parameter_version="3.0.0")

    assert bundle.value(path) == {"value": 3.0, "unit": "GHz"}
    assert bundle.parameter_version(path) == "3.0.0"


def test_set_value_keeps_version_by_default():
    bundle = _bundle()
    path = "telescope.camera.signal_chain.sampling_rate"

    bundle.set_value(path, {"value": 3.0, "unit": "GHz"})

    assert bundle.parameter_version(path) == "2.0.0"


def test_set_value_does_not_change_other_bundles_sharing_parameters():
    parameters = _bundle().parameters
    first = _bundle(parameters=parameters)
    second = _bundle(parameters=parameters)
    path = "telescope.camera.signal_chain.sampling_rate"

    first.set_value(path, {"value": 9.0, "unit": "GHz"})

    assert second.value(path) == {"value": 2.0, "unit": "GHz"}


def test_set_value_of_absent_path_raises():
    with pytest.raises(KeyError):
        _bundle().set_value("telescope.camera.window.global_transmission", 0.5)


def test_from_directory_reads_model_json_and_assets(tmp_test_directory):
    directory = Path(tmp_test_directory) / "bundle"
    (directory / "assets" / "LSTN-design").mkdir(parents=True)
    (directory / "assets" / "LSTN-design" / "layout.ecsv").write_text(ECSV_TEXT, encoding="utf-8")
    document = {
        "format": BUNDLE_FORMAT,
        "format_version": BUNDLE_FORMAT_VERSION,
        "model_version": "8.0.0",
        "instrument": "LSTN-01",
        "design": "LSTN-design",
        "absent": ["telescope.camera.window.global_transmission"],
        "parameters": _bundle().parameters,
    }
    (directory / "model.json").write_text(json.dumps(document), encoding="utf-8")

    bundle = Bundle.from_directory(directory)

    assert bundle.model_version == "8.0.0"
    assert bundle.instrument == "LSTN-01"
    assert bundle.design == "LSTN-design"
    assert bundle.absent == ["telescope.camera.window.global_transmission"]
    assert bundle.table("telescope.camera.pixel.layout")["x"].tolist() == [1.5, 2.5]


def _write_model_json(directory, document):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.json").write_text(json.dumps(document), encoding="utf-8")
    return directory


def test_from_directory_defaults_optional_fields(tmp_test_directory):
    directory = _write_model_json(
        Path(tmp_test_directory) / "minimal",
        {
            "format": BUNDLE_FORMAT,
            "format_version": BUNDLE_FORMAT_VERSION,
            "model_version": "8.0.0",
            "instrument": "global",
            "parameters": {},
        },
    )

    bundle = Bundle.from_directory(directory)

    assert bundle.model_version == "8.0.0"
    assert bundle.design is None
    assert bundle.absent == []


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"format": "other.format"}, "unsupported bundle format 'other.format'"),
        ({"format": None}, "unsupported bundle format None"),
        ({"format_version": "2.0.0"}, "unsupported bundle format version '2.0.0'"),
        ({"format_version": None}, "unsupported bundle format version ''"),
        ({"model_version": None}, "bundle has no model_version"),
    ],
)
def test_from_directory_checks_format_and_model_version(tmp_test_directory, overrides, match):
    document = {
        "format": BUNDLE_FORMAT,
        "format_version": BUNDLE_FORMAT_VERSION,
        "model_version": "8.0.0",
        "instrument": "global",
        "parameters": {},
        **overrides,
    }
    directory = _write_model_json(Path(tmp_test_directory) / "invalid", document)

    with pytest.raises(ValueError, match=match):
        Bundle.from_directory(directory)


def test_from_directory_accepts_minor_format_version(tmp_test_directory):
    directory = _write_model_json(
        Path(tmp_test_directory) / "minor",
        {
            "format": BUNDLE_FORMAT,
            "format_version": "1.7.3",
            "model_version": "8.0.0",
            "instrument": "global",
            "parameters": {},
        },
    )

    assert Bundle.from_directory(directory).instrument == "global"


def test_write_copies_tables_and_round_trips(tmp_test_directory):
    table_file = Path(tmp_test_directory) / "override.ecsv"
    table_file.write_text(ECSV_TEXT, encoding="utf-8")
    path = "telescope.camera.pixel.layout"
    bundle = _bundle(
        read_asset=lambda relative: ECSV_TEXT.encode("utf-8"),
        parameters={
            path: {
                "value": {"table": "assets/LSTN-design/telescope.camera.pixel.layout/a.ecsv"},
                "parameter_version": "1.0.0",
                "owner": "LSTN-design",
                "schema_version": "1.0.0",
            }
        },
    )
    bundle.set_value(path, {"table": str(table_file)}, owner="LSTN-01")

    written = bundle.write(Path(tmp_test_directory) / "written")
    restored = Bundle.from_directory(written)

    assert restored.model_version == bundle.model_version
    assert restored.parameter_version(path) == "1.0.0"
    assert restored.record(path)["owner"] == "LSTN-01"
    assert restored.value(path)["table"] == f"assets/LSTN-01/{path}/override.ecsv"
    assert restored.table(path)["x"].tolist() == [1.5, 2.5]


def test_write_refuses_existing_directory(tmp_test_directory):
    bundle = _bundle()
    with pytest.raises(FileExistsError, match="must be a new directory"):
        bundle.write(Path(tmp_test_directory))


def test_repository_bundle_rejects_unknown_asset(model_path):
    bundle = ModelRepository.from_files(model_path).bundle("8.0.0", "LSTN-01")

    with pytest.raises(ModelRepositoryError, match="unknown asset"):
        bundle.table_bytes("assets/unknown.ecsv")


def test_select_record_replaces_record_and_serves_its_assets():
    bundle = Bundle(
        model_version="8.0.0",
        instrument="LSTN-01",
        parameters={"a.b": {"value": {"table": "assets/old.ecsv"}, "owner": "LSTN-01"}},
        read_asset=lambda relative: ECSV_TEXT.encode(),
    )
    selected = {"value": {"table": "assets/new.ecsv"}, "owner": "LSTN-01"}

    bundle.select_record("a.b", selected, {"assets/new.ecsv": b"new"})

    assert bundle.value("a.b") == {"table": "assets/new.ecsv"}
    assert bundle.table_bytes("assets/new.ecsv") == b"new"
    assert bundle.table_bytes("assets/old.ecsv") == ECSV_TEXT.encode()
