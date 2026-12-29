"""Tests for the storage-neutral simulation-model source."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from astropy.table import Column, Table

from simtools.model_repository.source import ModelSource
from simtools.model_repository.storage import MemoryStorage


def _json(value):
    """Encode one repository document."""
    return json.dumps(value).encode()


def _parameter(instrument, value):
    """Return a normalized model parameter document."""
    return _json(
        {
            "file": False,
            "instrument": instrument,
            "parameter": "camera_body_diameter",
            "parameter_version": "1.0.0",
            "site": "North",
            "type": "float64",
            "unit": None,
            "value": value,
        }
    )


def test_source_combines_patch_history_and_descriptions():
    """Patch versions include earlier production documents and info descriptions."""
    storage = MemoryStorage(
        {
            "simulation-models/productions/1.0.0/LSTN-design.json": _json(
                {"parameters": {"LSTN-design": {"old_parameter": "1.0.0"}}}
            ),
            "simulation-models/productions/1.1.0/info.yml": (
                b"description: Updated\nmodel_update: patch_update\n"
                b"model_version_history:\n  - 1.0.0\n"
            ),
            "simulation-models/productions/1.1.0/LSTN-01.json": _json(
                {"parameters": {"LSTN-01": {"new_parameter": "1.0.0"}}}
            ),
            "simulation-models/productions/2.0.0/info.yml": b"model_update: full_update\n",
            ModelSource._parameter_path("telescopes", "LSTN-design", "old_parameter", "1.0.0"): (
                _parameter("LSTN-design", 1.0)
            ),
            ModelSource._parameter_path("telescopes", "LSTN-01", "new_parameter", "1.0.0"): (
                _parameter("LSTN-01", 2.0)
            ),
        }
    )
    source = ModelSource(storage)

    table = source.read_production_table("telescopes", "1.1.0")

    assert table["parameters"] == {
        "LSTN-design": {"old_parameter": "1.0.0"},
        "LSTN-01": {"new_parameter": "1.0.0"},
    }
    assert source.get_model_versions() == ["1.0.0", "1.1.0", "2.0.0"]
    assert source.get_production_descriptions() == [("1.1.0", "Updated"), ("2.0.0", "")]
    assert source.get_model_update_info("1.1.0") == {
        "model_update": "patch_update",
        "model_version_history": ["1.0.0"],
    }
    assert source.get_model_update_info("1.0.0") == {
        "model_update": None,
        "model_version_history": [],
    }
    assert source.get_model_update_info("2.0.0") == {
        "model_update": "full_update",
        "model_version_history": [],
    }


def test_source_reports_missing_tables_and_parameters():
    """Missing versions and scoped parameter data have actionable errors."""
    source = ModelSource(MemoryStorage({}))

    with pytest.raises(ValueError, match=r"Model version 2\.0\.0 not found"):
        source.read_production_table("telescopes", "2.0.0")
    with pytest.raises(ValueError, match="requires an array element name"):
        source.read_parameters({"x": "1.0.0"}, "telescopes")


@pytest.mark.parametrize(
    ("collection", "scope", "parameter"),
    [
        ("telescopes", "LSTN-01", "mirror_list"),
        ("configuration_corsika", "global", "corsika_iact_io_buffer"),
        ("configuration_sim_telarray", "global", "iobuf_maximum"),
        ("configuration_sim_telarray", "LSTN-01", "min_photons"),
    ],
)
def test_source_raises_for_parameter_documents_missing_from_production_table(
    collection, scope, parameter
):
    """A production table that references a missing parameter document fails with details."""
    table_name = scope if collection == "telescopes" else collection
    storage = MemoryStorage(
        {
            f"simulation-models/productions/1.0.0/{table_name}.json": _json(
                {"parameters": {scope: {parameter: "2.0.0"}}}
            ),
        }
    )
    source = ModelSource(storage)

    with pytest.raises(FileNotFoundError, match=rf"{collection} {scope} {parameter} 2\.0\.0"):
        source.read_production_table(collection, "1.0.0")


def test_source_reports_all_missing_parameter_documents():
    """All missing parameter documents are listed in one error, across production tables."""
    storage = MemoryStorage(
        {
            "simulation-models/productions/1.0.0/LSTN-01.json": _json(
                {"parameters": {"LSTN-01": {"mirror_list": "2.0.0", "camera_config_file": "3.0.0"}}}
            ),
            "simulation-models/productions/1.0.0/configuration_corsika.json": _json(
                {"parameters": {"global": {"corsika_iact_io_buffer": "1.0.0"}}}
            ),
        }
    )
    source = ModelSource(storage)

    with pytest.raises(FileNotFoundError) as exc_info:
        source.read_production_table("telescopes", "1.0.0")

    message = str(exc_info.value)
    assert "telescopes LSTN-01 mirror_list 2.0.0" in message
    assert "telescopes LSTN-01 camera_config_file 3.0.0" in message
    assert "configuration_corsika global corsika_iact_io_buffer 1.0.0" in message


@pytest.mark.parametrize(
    ("query", "collection", "instrument"),
    [
        ({"instrument": "LSTN-01"}, "telescopes", "LSTN-01"),
        ({"site": "North"}, "sites", "OBS-North"),
        ({}, "configuration_corsika", "global"),
    ],
)
def test_source_resolves_parameter_scope(query, collection, instrument):
    """Parameter lookup resolves element, site, and global scopes."""
    assert ModelSource._get_parameter_instrument(query, collection) == instrument


def test_source_filters_parameter_metadata_and_rejects_missing_values():
    """Parameter reads apply instrument and site filters and report no matches."""
    path = (
        "simulation-models/model_parameters/LSTN-01/camera_body_diameter/"
        "camera_body_diameter-1.0.0.json"
    )
    source = ModelSource(
        MemoryStorage(
            {
                path: _parameter("LSTN-01", 350.0),
                "simulation-models/model_parameters/MSTN-01/camera_body_diameter/"
                "camera_body_diameter-1.0.0.json": _parameter("MSTN-01", 370.0),
            }
        )
    )

    assert (
        source.read_parameters({"camera_body_diameter": "1.0.0"}, "telescopes", "LSTN-01", "North")[
            0
        ]["instrument"]
        == "LSTN-01"
    )
    with pytest.raises(ValueError, match="No parameters found"):
        source.read_parameters({"camera_body_diameter": "1.0.0"}, "telescopes", "LSTN-01", "South")
    with pytest.raises(ValueError, match="No parameters found"):
        source.read_parameters({"missing": "1.0.0"}, "telescopes", "LSTN-01", "North")


def test_source_preserves_string_parameter_values():
    """String values and identifying metadata retain their case."""
    path = (
        "simulation-models/model_parameters/ILLN-design/flasher_angular_distribution/"
        "flasher_angular_distribution-1.0.0.json"
    )
    document = {
        "file": False,
        "instrument": "ILLN-design",
        "parameter": "flasher_angular_distribution",
        "parameter_version": "1.0.0",
        "site": "North",
        "type": "string",
        "unit": None,
        "value": "IsOtRoPiC",
    }
    source = ModelSource(MemoryStorage({path: _json(document)}))

    result = source.read_parameters(
        {"flasher_angular_distribution": "1.0.0"}, "calibration", "ILLN-design", "North"
    )

    assert result == [document]


def test_source_reads_ecsv_with_parameter_metadata_and_checks_asset_paths(tmp_test_directory):
    """ECSV reads resolve within parameter metadata and validate the table schema."""
    asset_path = "simulation-models/model_parameters/LSTN-01/camera_trigger_groups/groups.ecsv"
    output = tmp_test_directory / "groups.ecsv"
    table = Table(
        {
            "group_id": Column([1, 2], description="Trigger group identifier"),
            "group_order": Column([0, 1], description="Trigger group order"),
            "kind": Column(["majority", "sum"], description="Trigger kind"),
            "use_default_multiplicity": Column([1, 1], description="Use default multiplicity"),
        }
    )
    table.meta.update(
        {
            "parameter_name": "camera_trigger_groups",
            "parameter_version": "1.0.0",
            "instrument": "LSTN-01",
            "site": "North",
        }
    )
    table.write(output, format="ascii.ecsv")
    parameter_data = {
        "instrument": "LSTN-01",
        "parameter": "camera_trigger_groups",
        "parameter_version": "1.0.0",
        "site": "North",
        "value": "groups.ecsv",
    }
    source = ModelSource(MemoryStorage({asset_path: Path(output).read_bytes()}))

    assert source.get_parameter_table(parameter_data)["group_id"].tolist() == [1, 2]
    with pytest.raises(ValueError, match="does not reference an ECSV table"):
        source.get_parameter_table({**parameter_data, "value": "groups.dat"})
    with pytest.raises(ValueError, match="escapes parameter directory"):
        source.get_parameter_table({**parameter_data, "value": "../groups.ecsv"})
    with pytest.raises(ValueError, match="requires parameter, parameter_version"):
        source.get_parameter_table({"value": "groups.ecsv"})
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        source.get_parameter_table({**parameter_data, "value": "missing.ecsv"})

    table["group_id"].description = None
    table.write(output, format="ascii.ecsv", overwrite=True)
    invalid_source = ModelSource(MemoryStorage({asset_path: Path(output).read_bytes()}))
    with pytest.raises(ValueError, match="Table column 'group_id' has no description") as error:
        invalid_source.get_parameter_table(parameter_data)
    message = str(error.value)
    assert "North" in message
    assert "LSTN-01" in message
    assert "camera_trigger_groups" in message
    assert asset_path in message


def test_source_exports_parameter_assets_without_overwriting(tmp_test_directory):
    """Assets are copied from memory and colliding different contents are qualified."""
    storage = MemoryStorage(
        {
            "simulation-models/model_parameters/LSTN-01/data/model.dat": b"one",
            "simulation-models/model_parameters/MSTN-01/data/model.dat": b"two",
        }
    )
    source = ModelSource(storage)
    destination = tmp_test_directory / "export"
    first = {
        "file": True,
        "instrument": "LSTN-01",
        "parameter": "data",
        "parameter_version": "1.0.0",
        "value": "model.dat",
    }
    second = {**first, "instrument": "MSTN-01"}

    assert source.export_model_files({"data": first}, dest=destination) == {
        "model.dat": "copied from model source"
    }
    assert source.export_model_files({"data": second}, dest=destination) == {
        "model-MSTN-01.dat": "copied from model source"
    }
    assert Path(str(destination / "model.dat")).read_bytes() == b"one"
    assert Path(str(destination / "model-MSTN-01.dat")).read_bytes() == b"two"


def test_source_export_reuses_identical_files_and_rejects_ambiguous_exports(
    tmp_test_directory,
):
    """Identical assets are reused while file-name-only exports require metadata."""
    asset_path = "simulation-models/model_parameters/LSTN-01/data/model.dat"
    source = ModelSource(MemoryStorage({asset_path: b"same"}))
    destination = tmp_test_directory / "export"
    parameter = {
        "file": True,
        "instrument": "LSTN-01",
        "parameter": "data",
        "parameter_version": "1.0.0",
        "value": "model.dat",
    }

    source.export_model_files({"data": parameter}, dest=destination)
    assert source.export_model_files({"data": parameter}, dest=destination) == {
        "model.dat": "file exists"
    }
    with pytest.raises(ValueError, match="requires parameter metadata"):
        source.export_model_files(file_names="model.dat", dest=destination)
    with pytest.raises(ValueError, match="Destination path is required"):
        source.export_model_files(parameters={"data": parameter})


@pytest.mark.parametrize("value", ["none", "None", " NONE "])
def test_source_export_skips_file_parameters_without_file(tmp_test_directory, value):
    """A file parameter with the value "none" references no file."""
    source = ModelSource(MemoryStorage({}))
    destination = tmp_test_directory / "export"
    parameter = {
        "file": True,
        "instrument": "LSTN-01",
        "parameter": "camera_filter",
        "parameter_version": "1.0.0",
        "value": value,
    }

    assert source.export_model_files({"camera_filter": parameter}, dest=destination) == {}


@pytest.mark.parametrize("content", [b"", b"- not a mapping\n"])
def test_source_update_info_treats_non_mapping_metadata_as_empty(content):
    """Metadata that does not parse to a mapping falls back to the empty update info."""
    source = ModelSource(MemoryStorage({"simulation-models/productions/3.0.0/info.yml": content}))

    assert source.get_model_update_info("3.0.0") == {
        "model_update": None,
        "model_version_history": [],
    }


def test_export_rejects_symlinks_and_parent_escape(tmp_test_directory):
    root = Path(tmp_test_directory) / "export-security"
    root.mkdir()
    outside = root / "outside"
    outside.mkdir()
    destination = root / "destination"
    destination.mkdir()
    (destination / "linked").symlink_to(outside, target_is_directory=True)
    (destination / "file").symlink_to(outside / "new-file")
    for target in (destination / "linked" / "asset", destination / "file"):
        with pytest.raises(OSError, match=r"Too many levels|Not a directory|File exists"):
            ModelSource._open_export_file(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with pytest.raises(ValueError, match="Invalid model export path"):
        ModelSource._export_target(destination, "../escape")
    assert not (outside / "new-file").exists()
    assert not (outside / "asset").exists()


def test_export_directory_allows_concurrent_creation(tmp_test_directory):
    directory = Path(tmp_test_directory) / "concurrent" / "nested"

    def create_directory(_):
        descriptor = ModelSource._open_export_directory(directory)
        os.close(descriptor)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(create_directory, range(32)))
    assert directory.is_dir()
